"""Export a looped model as a plain Hugging Face model with the loop unrolled.

The recurrent core (``K`` layers run ``T`` times) is expanded into ``K * T`` ordinary decoder
layers. Copy ``t`` of core layer ``j`` gets the core weights with the LoRA adapter of iteration
``t`` (and the shared adapter, if any) merged in. The result has the original architecture with
``P + K*T + C`` layers, loads with ``AutoModelForCausalLM.from_pretrained`` without loopwise, and
can be converted like any model of that family (e.g. to GGUF).

What a standard decoder stack cannot express is the *input injection*, which feeds the
prelude output ``e`` back into every iteration:

* ``injection="none"``: nothing to express, the export is exact.
* ``"gated"`` with a zero gate / ``"linear"`` still at its identity init: exact as well.
* otherwise (trained ``gated`` / ``linear``, or ``add``) the term has to be dropped
  (``injection_policy="drop"``), which is an approximation. :func:`compare` measures how far
  the unrolled model is from the looped one on real text, so the cost is known before use.

The unrolled model is larger on disk than the looped one: every iteration becomes its own
copy of the core layers (see :func:`size_report`).
"""

from __future__ import annotations

import copy
import json
import math
import os
from contextlib import contextmanager
from typing import Any, Iterator, Literal

import torch
from torch import nn

from .modules import LoopLoRA

InjectionPolicy = Literal["error", "drop"]
INFO_NAME = "loopwise_unroll.json"


# ------------------------------------------------------------------ layer bookkeeping
def layer_plan(looped: Any, num_iters: int) -> list[tuple[str, int, int]]:
    """One entry per layer of the unrolled model: ``(kind, index, iteration)``.

    ``kind`` is ``"prelude"``/``"coda"`` (index = position in the looped ModuleList) or
    ``"core"`` (index = core layer j).
    """
    ctrl = looped.loop
    plan: list[tuple[str, int, int]] = [("prelude", i, 0) for i in range(ctrl.P)]
    for t in range(num_iters):
        plan += [("core", j, t) for j in range(ctrl.K)]
    plan += [("coda", ctrl.P + ctrl.K + i, 0) for i in range(ctrl.C)]
    return plan


def _original_index(looped: Any, plan: list[tuple[str, int, int]]) -> list[int]:
    """For every unrolled layer, the layer of the *original* model it takes its structure from
    (used to remap per-layer config lists such as ``layer_types``)."""
    from .model import _partition, core_source_indices

    cfg = looped.loop_config
    n = cfg.original_num_layers
    prelude, middle, coda, K = _partition(n, cfg)
    src = core_source_indices(middle, K, cfg)
    out = []
    for kind, i, _ in plan:
        if kind == "prelude":
            out.append(prelude[i])
        elif kind == "core":
            out.append(src[i])
        else:
            out.append(coda[i - looped.loop.P - looped.loop.K])
    return out


# ------------------------------------------------------------------ injection
def injection_is_identity(looped: Any, atol: float = 0.0) -> tuple[bool, str]:
    """Whether the input injection is (numerically) the identity on the state, so that the
    unrolled model is exact. Returns ``(exact, explanation)``."""
    cfg = looped.loop_config
    inj = looped.loop.injection
    kind = inj.kind
    if kind == "none":
        return True, "injection 'none'"
    if kind == "add":
        return False, "injection 'add' sums the prelude output into every iteration"
    w = inj.proj.weight.detach().float()
    H = w.shape[0]
    if kind == "linear":
        target = torch.zeros_like(w)
        target[:, :H] = torch.eye(H)
        dev = float((w - target).abs().max())
        return dev <= atol, f"injection 'linear': max |W - [I 0]| = {dev:.3g}"
    gate = torch.tanh(inj.gate.detach().float())
    g = float(gate.abs().max())
    exact = g <= atol
    # relative size of the injected term, |tanh(g)| * ||W||, as a rough indication
    scale = float((gate.abs()[:, None] * w.abs()).sum(1).max())
    return exact, f"injection 'gated': max |tanh(gate)| = {g:.3g}, max row L1 of the injected map = {scale:.3g}"


def _check_exportable(looped: Any, injection_policy: InjectionPolicy) -> list[str]:
    cfg = looped.loop_config
    notes: list[str] = []
    if cfg.state_init != "embed" and not (cfg.injection == "add" and cfg.state_init in ("embed", "zeros")):
        raise ValueError(f"state_init={cfg.state_init!r} cannot be unrolled into standard layers "
                         "(the core would have to start from a state other than the prelude output)")
    if cfg.halting is not None:
        if cfg.halting.criterion == "act":
            if injection_policy != "drop":
                raise ValueError("ACT halting mixes the states of all iterations; the unrolled model can only "
                                 "use the last one. Pass injection_policy='drop' to accept the approximation.")
            notes.append("ACT halting ignored: the unrolled model returns the last iteration's state")
        else:
            notes.append(f"halting '{cfg.halting.criterion}' ignored: the unrolled model always runs every iteration")
    exact, why = injection_is_identity(looped)
    if not exact:
        if injection_policy != "drop":
            raise ValueError(
                f"the input injection cannot be expressed by standard decoder layers ({why}). "
                "Pass injection_policy='drop' (scripts/unroll.py: --injection drop) to export without it (approximate; check the gap with "
                "loopwise.unroll.compare), or train with injection='none' for an exact export.")
        notes.append(f"input injection dropped (approximation): {why}")
    else:
        notes.append(f"exact export: {why}")
    if cfg.cache_strategy == "shared":
        notes.append("the looped model used cache_strategy='shared'; the unrolled model keeps one KV cache "
                     "per layer (like 'per_iteration'), so cached generation can differ slightly")
    return notes


# ------------------------------------------------------------------ weights
@torch.no_grad()
def _merged_lora_weight(mod: LoopLoRA, t: int) -> torch.Tensor:
    w = mod.base.weight
    delta = torch.zeros(mod.out_features, mod.in_features, dtype=torch.float32, device=w.device)
    if len(mod.shared_A):
        delta += mod.shared_B[0].float() @ mod.shared_A[0].float()
    if len(mod.iter_A):
        k = min(t, len(mod.iter_A) - 1)
        delta += mod.iter_B[k].float() @ mod.iter_A[k].float()
    delta *= mod.scaling
    if mod.transposed:
        delta = delta.t()
    return (w.float() + delta).to(w.dtype)


@torch.no_grad()
def _layer_state(layer: nn.Module, t: int) -> dict[str, torch.Tensor]:
    """State dict of one core layer at iteration ``t``, LoRA merged, with the plain module names."""
    loras = {name: m for name, m in layer.named_modules() if isinstance(m, LoopLoRA)}
    out: dict[str, torch.Tensor] = {}
    for key, value in layer.state_dict().items():
        owner = next((p for p in loras if key.startswith(p + ".")), None)
        if owner is None:
            out[key] = value
            continue
        rest = key[len(owner) + 1:]
        if rest == "base.weight":
            out[f"{owner}.weight"] = _merged_lora_weight(loras[owner], t)
        elif rest.startswith("base."):
            out[f"{owner}.{rest[5:]}"] = value
        # iter_A / iter_B / shared_A / shared_B are merged above
    return out


def _unrolled_config(looped: Any, plan: list[tuple[str, int, int]]) -> Any:
    from transformers import AutoConfig

    cfg = looped.loop_config
    orig = copy.deepcopy(cfg.extra.get("original_config") or {})
    if not orig:
        raise ValueError("the loop config has no original_config: cannot rebuild the base config")
    model_type = orig.pop("model_type")
    orig.pop("auto_map", None)  # the exported model must load without custom code
    n_orig = cfg.original_num_layers
    probe_cfg = AutoConfig.for_model(model_type, **copy.deepcopy(orig))
    layers_key = getattr(probe_cfg, "attribute_map", {}).get("num_hidden_layers", "num_hidden_layers")
    src = _original_index(looped, plan)
    # per-layer lists (layer_types, ...) follow the layer each copy takes its structure from
    for k, v in list(orig.items()):
        if isinstance(v, list) and len(v) == n_orig and k not in ("architectures",):
            orig[k] = [v[i] for i in src]
    # sub-configs (e.g. text_config) are not handled: loopwise targets decoder-only LMs
    orig[layers_key] = len(plan)
    if "num_hidden_layers" in orig and layers_key != "num_hidden_layers":
        orig["num_hidden_layers"] = len(plan)
    orig.pop("transformers_version", None)
    new = AutoConfig.for_model(model_type, **orig)
    if getattr(new, "num_hidden_layers", len(plan)) != len(plan):
        raise RuntimeError("could not set the number of layers in the unrolled config")
    return new


@contextmanager
def _no_halting(looped: Any) -> Iterator[None]:
    ctrl = looped.loop
    old = ctrl.halting
    ctrl.halting = None
    try:
        yield
    finally:
        ctrl.halting = old


@contextmanager
def _injection_dropped(looped: Any) -> Iterator[None]:
    """Run the looped model as the unrolled one computes it (injection = identity)."""
    inj, cfg = looped.loop.injection, looped.loop.cfg
    old = (inj.kind, cfg.injection)
    inj.kind = cfg.injection = "none"
    try:
        yield
    finally:
        inj.kind, cfg.injection = old


# ------------------------------------------------------------------ public API
@torch.no_grad()
def unroll(looped: Any, num_iters: int | None = None, injection_policy: InjectionPolicy = "error",
           dtype: torch.dtype | None = None) -> nn.Module:
    """Return a standard HF causal LM equal to ``looped`` run with ``num_iters`` iterations.

    ``num_iters`` defaults to ``loop_config.max_iters`` (the depth the adapters were trained for;
    beyond it the last per-iteration adapter is reused, as in the looped model).
    The returned model carries ``unroll_notes`` (list of strings) describing what was exact and
    what was approximated.
    """
    from transformers import AutoModelForCausalLM

    T = num_iters if num_iters is not None else looped.loop_config.max_iters
    if T < 1:
        raise ValueError(f"num_iters must be >= 1, got {T}")
    notes = _check_exportable(looped, injection_policy)
    base = looped.base_model
    layers_path = looped.spec.layers_path
    looped_layers = base.get_submodule(layers_path)
    plan = layer_plan(looped, T)
    new_cfg = _unrolled_config(looped, plan)
    param = next(base.parameters())
    dtype = dtype or param.dtype
    attn = getattr(base.config, "_attn_implementation", None)

    sd: dict[str, torch.Tensor] = {}
    prefix = layers_path + "."
    for k, v in base.state_dict().items():
        if not k.startswith(prefix):
            sd[k] = v
    for pos, (kind, i, t) in enumerate(plan):
        if kind == "core":
            layer_sd = _layer_state(looped.loop.core_layers[i], t)
        else:
            layer_sd = looped_layers[i].state_dict()
        for k, v in layer_sd.items():
            sd[f"{prefix}{pos}.{k}"] = v

    model = AutoModelForCausalLM.from_config(new_cfg, dtype=dtype, attn_implementation=attn)
    model.to(param.device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    tied = set()
    if getattr(new_cfg, "tie_word_embeddings", False) or getattr(new_cfg.get_text_config(), "tie_word_embeddings", False):
        tied = {k for k in missing if k.endswith("lm_head.weight") or k.endswith("embed_out.weight")}
    missing = [k for k in missing if k not in tied]
    if missing or unexpected:
        raise RuntimeError(f"unrolled state dict mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
    if tied:
        model.tie_weights()
    model.eval()
    model.unroll_notes = notes  # type: ignore[attr-defined]
    model.unroll_num_iters = T  # type: ignore[attr-defined]
    return model


@torch.no_grad()
def compare(looped: Any, unrolled: nn.Module, input_ids: torch.Tensor, num_iters: int | None = None,
            attention_mask: torch.Tensor | None = None) -> dict[str, float]:
    """Compare next-token predictions of the looped and unrolled model on ``input_ids``.

    Returns the KL divergence KL(looped || unrolled) averaged over tokens, the max absolute logit
    difference, the top-1 agreement, and both perplexities on the given tokens.
    Halting is disabled in the looped model so that both run the same number of iterations.
    """
    T = num_iters if num_iters is not None else getattr(unrolled, "unroll_num_iters", looped.loop_config.max_iters)
    dev = next(unrolled.parameters()).device
    ids = input_ids.to(dev)
    mask = attention_mask.to(dev) if attention_mask is not None else None
    with _no_halting(looped):
        a = looped(ids, attention_mask=mask, num_iters=T, use_cache=False).logits.float()
    b = unrolled(ids, attention_mask=mask, use_cache=False).logits.float()
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    keep = mask.bool() if mask is not None else torch.ones(ids.shape, dtype=torch.bool, device=dev)
    kl = (la.exp() * (la - lb)).sum(-1)[keep]
    agree = (a.argmax(-1) == b.argmax(-1))[keep].float()
    tgt = ids[:, 1:]
    km = keep[:, 1:] & keep[:, :-1]

    def ppl(lp: torch.Tensor) -> float:
        nll = -lp[:, :-1].gather(-1, tgt[..., None]).squeeze(-1)[km]
        return math.exp(float(nll.mean())) if nll.numel() else float("nan")

    return {
        "kl_mean": float(kl.mean()),
        "max_abs_logit_diff": float((a - b).abs().max()),
        "top1_agreement": float(agree.mean()),
        "ppl_looped": ppl(la),
        "ppl_unrolled": ppl(lb),
    }


def size_report(looped: Any, unrolled: nn.Module) -> dict[str, int]:
    """Parameter counts (unique tensors) of the looped and the unrolled model."""
    def count(m: nn.Module) -> int:
        seen, n = set(), 0
        for p in m.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                n += p.numel()
        return n

    return {"looped_params": count(looped), "unrolled_params": count(unrolled),
            "unrolled_layers": int(unrolled.config.num_hidden_layers)}


def save_unrolled(looped: Any, output_dir: str | os.PathLike[str], num_iters: int | None = None,
                  injection_policy: InjectionPolicy = "error", tokenizer: Any = None,
                  dtype: torch.dtype | None = None, check_ids: torch.Tensor | None = None) -> dict[str, Any]:
    """Unroll ``looped`` and write a standard HF checkpoint (safetensors + config [+ tokenizer]).

    If ``check_ids`` is given, the unrolled model is compared with the looped one on it and the
    result is stored in ``loopwise_unroll.json`` next to the weights.
    """
    model = unroll(looped, num_iters, injection_policy, dtype)
    info: dict[str, Any] = {
        "source": looped.loop_config.base_model_name_or_path,
        "num_iters": model.unroll_num_iters,
        "layers": [f"{k}:{i}" + (f"@{t}" if k == "core" else "") for k, i, t in layer_plan(looped, model.unroll_num_iters)],
        "notes": list(model.unroll_notes),
        "sizes": size_report(looped, model),
        "loop_config": looped.loop_config.to_dict(),
    }
    info["loop_config"].get("extra", {}).pop("original_config", None)
    if check_ids is not None:
        info["check"] = compare(looped, model, check_ids, model.unroll_num_iters)
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
    with open(os.path.join(output_dir, INFO_NAME), "w") as f:
        json.dump(info, f, indent=2)
    return info

"""``to_looped()`` and the :class:`LoopedModel` wrapper (PEFT-style)."""

from __future__ import annotations

import copy
import json
import os
from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch import nn

from .config import CONFIG_NAME, LoopConfig
from .core import CoreProxy, LoopController, LoopState, make_readout, set_layer_idx
from .halting import build_halting
from .modules import LoopLoRA, is_lora_target
from .registry import ArchitectureSpec, get_by_path, resolve_architecture, set_by_path

WEIGHTS_NAME = "loop_model.safetensors"
ADAPTER_NAME = "loop_adapter.safetensors"
BASE_CONFIG_NAME = "base_config.json"


def _text_config(model: nn.Module) -> Any:
    cfg = model.config
    try:
        return cfg.get_text_config()
    except Exception:  # pragma: no cover
        return cfg


def _hidden_size(cfg: Any) -> int:
    for name in ("hidden_size", "n_embd", "d_model"):
        v = getattr(cfg, name, None)
        if isinstance(v, int):
            return v
    raise ValueError("cannot determine hidden size from config")


@torch.no_grad()
def _average_layers(layers: list[nn.Module]) -> nn.Module:
    out = copy.deepcopy(layers[0])
    sds = [l.state_dict() for l in layers]
    new = {}
    for k, v in sds[0].items():
        if v.is_floating_point():
            new[k] = torch.stack([sd[k].float() for sd in sds]).mean(0).to(v.dtype)
        else:
            new[k] = v
    out.load_state_dict(new)
    return out


def _partition(n: int, cfg: LoopConfig) -> tuple[list[int], list[int], list[int], int]:
    P, C = cfg.prelude, cfg.coda
    M = n - P - C
    if M < 1:
        raise ValueError(f"prelude ({P}) + coda ({C}) leave no layer for the core (model has {n})")
    K = cfg.core_layers if cfg.core_layers is not None else M
    if not 1 <= K <= M:
        raise ValueError(f"core_layers must be in [1, {M}], got {K}")
    prelude = list(range(P))
    middle = list(range(P, P + M))
    coda = list(range(P + M, n))
    return prelude, middle, coda, K


def _build_core(layers: nn.ModuleList, middle: list[int], K: int, cfg: LoopConfig) -> list[nn.Module]:
    M = len(middle)
    mode = cfg.core_init
    if mode == "subset":
        s = cfg.core_start
        if s < 0 or s + K > M:
            raise ValueError(f"core_start={s} with core_layers={K} exceeds the middle span ({M})")
        return [layers[middle[s + j]] for j in range(K)]
    if mode == "lower":
        return [layers[middle[j]] for j in range(K)]
    if mode == "stepwise":
        stride = M // K
        return [layers[middle[j * stride]] for j in range(K)]
    if mode == "average":
        groups = [[middle[i] for i in range(j, M, K)] for j in range(K)]
        return [_average_layers([layers[i] for i in g]) for g in groups]
    raise ValueError(f"unknown core_init {mode!r}")


def core_source_indices(middle: list[int], K: int, cfg: LoopConfig) -> list[int]:
    """Original layer index whose structure (attention type, ...) core layer j inherits."""
    if cfg.core_init == "average":
        return [middle[j] for j in range(K)]
    if cfg.core_init == "stepwise":
        return [middle[j * (len(middle) // K)] for j in range(K)]
    if cfg.core_init == "lower":
        return middle[:K]
    return middle[cfg.core_start:cfg.core_start + K]


class LoopedModel(nn.Module):
    """A causal LM whose middle layers were turned into a weight-shared recurrent core.

    Behaves like the wrapped HF model (``forward``, ``generate``, attribute access) and adds
    ``num_iters=`` to ``forward``/``generate``, ``loop_stats``, and save/load.
    """

    def __init__(self, base_model: nn.Module, loop_config: LoopConfig, spec: ArchitectureSpec,
                 controller: LoopController, reference_layers: dict[int, nn.Module] | None = None) -> None:
        super().__init__()
        self.base_model = base_model
        self.loop_config = loop_config
        self.spec = spec
        self.loop = controller
        object.__setattr__(self, "_reference_layers", reference_layers or {})

    # -------------------------------------------------------------- delegation
    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

    @contextmanager
    def iterations(self, num_iters: int | None) -> Iterator[None]:
        """Temporarily run the loop with ``num_iters`` iterations (test-time compute)."""
        if num_iters is not None and num_iters < 1:
            raise ValueError(f"num_iters must be >= 1, got {num_iters}")
        old = self.loop.override_iters
        self.loop.override_iters = num_iters
        try:
            yield
        finally:
            self.loop.override_iters = old

    def forward(self, *args: Any, num_iters: int | None = None, **kwargs: Any) -> Any:
        with self.iterations(num_iters if num_iters is not None else self.loop.override_iters):
            return self.base_model(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args: Any, num_iters: int | None = None, **kwargs: Any) -> Any:
        with self.iterations(num_iters if num_iters is not None else self.loop.override_iters):
            return self.base_model.generate(*args, **kwargs)

    @property
    def loop_stats(self) -> dict[str, Any]:
        """Statistics of the last forward: iterations per token, executed iterations, ponder cost."""
        return self.loop.last_stats

    # -------------------------------------------------------------- params
    def loop_parameters(self) -> Iterator[nn.Parameter]:
        """Parameters added by loopwise (injection, halting head, LoRA)."""
        seen: set[int] = set()
        for p in self.loop.parameters():
            seen.add(id(p))
            yield p
        for m in self.base_model.modules():
            if isinstance(m, LoopLoRA):
                for name, p in m.named_parameters():
                    if not name.startswith("base.") and id(p) not in seen:
                        seen.add(id(p))
                        yield p

    def loop_state_dict(self) -> dict[str, torch.Tensor]:
        ids = {id(p) for p in self.loop_parameters()}
        return {k: v for k, v in self.named_parameters() if id(v) in ids}

    def freeze_base(self, train_core: bool = False) -> None:
        """Freeze every original weight; keep loop parameters (and optionally the core) trainable."""
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.loop_parameters():
            p.requires_grad_(True)
        if train_core:
            for layer in self.loop.core_layers:
                for n, p in layer.named_parameters():
                    if "iter_A" not in n and "iter_B" not in n and "shared_A" not in n and "shared_B" not in n:
                        p.requires_grad_(True)

    def print_trainable_parameters(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        msg = f"trainable params: {train:,} || all params: {total:,} || trainable%: {100 * train / max(total, 1):.4f}"
        print(msg)
        return msg

    # -------------------------------------------------------------- save / load
    def save_pretrained(self, save_directory: str | os.PathLike[str], adapter_only: bool = False) -> None:
        """Save the looped model.

        ``adapter_only=False`` (default): full state dict + configs, loadable without the base
        checkpoint. ``adapter_only=True``: only loop parameters (injection, LoRA, halting head);
        the base is re-loaded from ``base_model_name_or_path`` and re-loopified deterministically.
        """
        from safetensors.torch import save_file

        os.makedirs(save_directory, exist_ok=True)
        self.loop_config.save(save_directory)
        with open(os.path.join(save_directory, BASE_CONFIG_NAME), "w") as f:
            json.dump(self.loop_config.extra.get("original_config", {}), f, indent=2)
        if adapter_only and any(p.requires_grad for layer in self.loop.core_layers
                                for n, p in layer.named_parameters()
                                if not any(k in n for k in ("iter_A", "iter_B", "shared_A", "shared_B"))):
            import warnings
            warnings.warn("adapter_only=True does not store the (trainable) core weights; "
                          "use adapter_only=False if the core was trained.")
        sd = self.loop_state_dict() if adapter_only else self.state_dict()
        sd = {k: v.detach().contiguous().cpu() for k, v in sd.items()}
        # tied weights would be stored twice; safetensors refuses shared storage
        seen: dict[int, str] = {}
        clean = {}
        for k, v in sd.items():
            ptr = v.untyped_storage().data_ptr()
            if ptr in seen and not adapter_only:
                continue
            seen[ptr] = k
            clean[k] = v.clone()
        save_file(clean, os.path.join(save_directory, ADAPTER_NAME if adapter_only else WEIGHTS_NAME))

    @classmethod
    def from_pretrained(
        cls,
        directory: str | os.PathLike[str],
        base_model: nn.Module | None = None,
        torch_dtype: torch.dtype | None = None,
        **kwargs: Any,
    ) -> "LoopedModel":
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModelForCausalLM

        directory = _resolve_directory(directory, kwargs.pop("revision", None))
        cfg = LoopConfig.load(directory)
        full = os.path.join(directory, WEIGHTS_NAME)
        if os.path.exists(full):
            if base_model is None:
                with open(os.path.join(directory, BASE_CONFIG_NAME)) as f:
                    base_cfg_dict = json.load(f)
                model_type = base_cfg_dict.pop("model_type")
                base_cfg_dict.pop("auto_map", None)  # never follow custom code named by a saved file
                saved_dtype = cfg.extra.get("dtype") or base_cfg_dict.get("dtype")
                if torch_dtype is None and isinstance(saved_dtype, str):
                    torch_dtype = _saved_dtype(saved_dtype)
                attn = kwargs.pop("attn_implementation", None) or _saved_attn(cfg.extra.get("attn_implementation"))
                base_cfg = AutoConfig.for_model(model_type, **base_cfg_dict)
                base_model = AutoModelForCausalLM.from_config(base_cfg, dtype=torch_dtype, attn_implementation=attn)
            # weights are overwritten; skip expensive / data-dependent init
            init_cfg = copy.deepcopy(cfg)
            if init_cfg.lora is not None:
                init_cfg.lora.init = "zeros"
            looped = to_looped(base_model, init_cfg)
            _restore_lora_init(looped, cfg)
            sd = load_file(full)
            missing, unexpected = looped.load_state_dict(sd, strict=False)
            missing = [m for m in missing if not _is_tied(looped, m)]
            if missing or unexpected:
                raise RuntimeError(f"state dict mismatch: missing={missing} unexpected={unexpected}")
            return looped
        if base_model is None:
            if cfg.base_model_name_or_path is None:
                raise ValueError("adapter checkpoint without base_model_name_or_path: pass base_model=")
            base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_name_or_path, dtype=torch_dtype, **kwargs)
        init_cfg = copy.deepcopy(cfg)
        if init_cfg.lora is not None:
            init_cfg.lora.init = "zeros"
        looped = to_looped(base_model, init_cfg)
        _restore_lora_init(looped, cfg)
        sd = load_file(os.path.join(directory, ADAPTER_NAME))
        missing, unexpected = looped.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in adapter: {unexpected}")
        return looped


def _resolve_directory(directory: str | os.PathLike[str], revision: str | None = None) -> str:
    """Return a local directory: ``directory`` itself if it exists, else a Hugging Face Hub repo id
    downloaded with ``huggingface_hub.snapshot_download`` (only the loop files, not the base model)."""
    if os.path.isdir(directory):
        return str(directory)
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=str(directory),
        revision=revision,
        allow_patterns=[CONFIG_NAME, BASE_CONFIG_NAME, ADAPTER_NAME, WEIGHTS_NAME],
    )


# values read from a saved loop_config.json, which may come from someone else: accept only plain names
_SAFE_ATTN = {"eager", "sdpa", "flash_attention_2", "flash_attention_3", "flex_attention"}


def _saved_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"loop_config.json: invalid dtype {name!r}")
    return dtype


def _saved_attn(name: Any) -> str | None:
    """Saved attention implementation, or None (transformers' default) for anything that is not a
    built-in name, e.g. a Hub kernel repository: those must be requested explicitly by the caller."""
    return name if name in _SAFE_ATTN else None


def _restore_lora_init(looped: "LoopedModel", cfg: LoopConfig) -> None:
    if cfg.lora is not None and looped.loop_config.lora is not None:
        looped.loop_config.lora.init = cfg.lora.init


def _is_tied(model: nn.Module, name: str) -> bool:
    return name.endswith("lm_head.weight") or name.endswith("embed_out.weight")


def to_looped(model: nn.Module, config: LoopConfig | None = None, **overrides: Any) -> LoopedModel:
    """Turn a HF decoder-only causal LM into a looped transformer, in place.

    ``model`` is modified (its decoder ``ModuleList`` is replaced and its config updated) and
    wrapped in a :class:`LoopedModel`. Original layers that are not used by the looped model
    are dropped.
    """
    cfg = copy.deepcopy(config) if config is not None else LoopConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.__post_init__()

    spec = resolve_architecture(model)
    layers = get_by_path(model, spec.layers_path)
    assert isinstance(layers, nn.ModuleList)
    text_cfg = _text_config(model)
    n = len(layers)
    hidden = _hidden_size(text_cfg)

    cfg.architecture = spec.name
    cfg.original_num_layers = n
    cfg.base_model_name_or_path = cfg.base_model_name_or_path or getattr(model.config, "_name_or_path", None) or None
    if "original_config" not in cfg.extra:
        cfg.extra["original_config"] = model.config.to_dict()
        cfg.extra["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
        cfg.extra["dtype"] = str(next(model.parameters()).dtype).replace("torch.", "")

    prelude_idx, middle_idx, coda_idx, K = _partition(n, cfg)
    orig_types = getattr(text_cfg, "layer_types", None)

    core = _build_core(layers, middle_idx, K, cfg)
    core_types_src = core_source_indices(middle_idx, K, cfg)

    # reference layers (what iteration t of core layer j replaces), used for LoRA SVD init
    reference: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    if cfg.lora is not None and cfg.lora.init == "svd":
        for t in range(cfg.max_iters):
            for j in range(K):
                i = t * K + j
                if i < len(middle_idx):
                    ref = layers[middle_idx[i]]
                    reference[(t, j)] = {n: m.weight.detach().clone() for n, m in ref.named_modules()
                                         if n and is_lora_target(m)}

    state = LoopState()
    final_norm = get_by_path(model, spec.final_norm_path) if spec.final_norm_path else None
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    halting = build_halting(cfg.halting, hidden, make_readout(final_norm, lm_head))
    controller = LoopController(cfg, hidden, core, len(prelude_idx), len(coda_idx), halting, state)
    param = next(model.parameters())
    controller.to(device=param.device, dtype=param.dtype)

    # LoRA on the core
    if cfg.lora is not None:
        _apply_lora(core, cfg, state, reference)

    proxies = [CoreProxy(layer, j, controller) for j, layer in enumerate(core)]
    new_layers: list[nn.Module] = [layers[i] for i in prelude_idx] + proxies + [layers[i] for i in coda_idx]
    for pos, mod in enumerate(new_layers):
        set_layer_idx(mod.layer if isinstance(mod, CoreProxy) else mod, pos)
    set_by_path(model, spec.layers_path, nn.ModuleList(new_layers))

    # make the HF config describe the new stack (mask creation / cache sizing read it)
    new_n = len(new_layers)
    for c in {id(model.config): model.config, id(text_cfg): text_cfg}.values():
        c.num_hidden_layers = new_n
        if orig_types is not None:
            c.layer_types = [orig_types[i] for i in prelude_idx] + [orig_types[i] for i in core_types_src] + [orig_types[i] for i in coda_idx]
    del reference  # dropped layers become collectable
    return LoopedModel(model, cfg, spec, controller)


def _apply_lora(core: list[nn.Module], cfg: LoopConfig, state: LoopState,
                reference: dict[tuple[int, int], dict[str, torch.Tensor]]) -> None:
    lc = cfg.lora
    assert lc is not None
    per_iter = lc.mode in ("per_iteration", "both")
    shared = lc.mode in ("shared", "both")
    for j, layer in enumerate(core):
        targets = []
        for name, mod in layer.named_modules():
            if not name or not is_lora_target(mod):
                continue
            if lc.target_modules is not None and name.split(".")[-1] not in lc.target_modules:
                continue
            targets.append((name, mod))
        for name, mod in targets:
            wrapped = LoopLoRA(mod, state, lc.r, lc.alpha, cfg.max_iters, per_iter, shared, lc.dropout)
            if lc.init == "svd" and per_iter:
                w_core = wrapped.weight_matrix().detach()
                for t in range(cfg.max_iters):
                    ref_w = reference.get((t, j), {}).get(name)
                    if ref_w is None:
                        continue
                    w_ref = ref_w.t() if wrapped.transposed else ref_w
                    wrapped.init_iteration_from_delta(t, w_ref - w_core)
            set_by_path(layer, name, wrapped)


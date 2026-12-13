"""Uptraining utilities: iteration sampling, distillation loss, one training step."""

from __future__ import annotations

import math
import random
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from .model import LoopedModel


@dataclass
class UptrainConfig:
    """Knobs for :func:`uptrain_step`."""

    min_iters: int = 1
    max_iters: int = 4
    iters_distribution: Literal["uniform", "lognormal_poisson", "fixed"] = "uniform"
    mean_iters: float = 3.0  # for lognormal_poisson (Geiping et al. 2025)
    kd_weight: float = 1.0  # weight of KL(teacher || student)
    lm_weight: float = 1.0  # weight of next-token cross-entropy
    temperature: float = 1.0
    ponder_weight: float = 0.0  # ACT ponder cost weight
    bptt_k: int | None = None  # overrides LoopConfig.bptt_k when set
    # hidden-state distillation (needs a teacher = the original model):
    #   "final": the core output must match the teacher residual stream entering the coda;
    #   "trajectory": the state after iteration t of n must match the teacher state at the
    #   proportional depth P + round((t+1) * M / n) of the replaced span (M original layers).
    hidden_kd: Literal["none", "final", "trajectory"] = "none"
    hidden_weight: float = 1.0
    # memory: compute the LM head + KL/CE loss over this many token positions at a time,
    # recomputing each chunk in backward (0 = materialise the full logits as before). Same
    # loss and gradients (only the summation order of the fp32 sums changes); the
    # (tokens x vocab) fp32 tensors, several GB for 150k-token vocabularies, never exist whole.
    loss_chunk: int = 0


def sample_num_iters(cfg: UptrainConfig, rng: random.Random | None = None) -> int:
    """Number of loop iterations for this batch."""
    rng = rng or random
    if cfg.iters_distribution == "fixed":
        return cfg.max_iters
    if cfg.iters_distribution == "uniform":
        return rng.randint(cfg.min_iters, cfg.max_iters)
    # log-normal Poisson as in Geiping et al.: heavy tail, mean ~ mean_iters
    sigma = 0.5
    mu = math.log(max(cfg.mean_iters, 1e-3)) - sigma**2 / 2
    lam = math.exp(rng.gauss(mu, sigma))
    # Poisson sample (Knuth) - lam is small
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            break
        k += 1
    return int(min(max(k + 1, cfg.min_iters), cfg.max_iters))


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    labels: torch.Tensor | None,
    cfg: UptrainConfig,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """``kd_weight * T^2 * KL(teacher || student) + lm_weight * CE(next token)``."""
    logs: dict[str, float] = {}
    total = student_logits.new_zeros((), dtype=torch.float32)
    s = student_logits[:, :-1].float()
    mask = attention_mask[:, 1:].float() if attention_mask is not None else torch.ones(s.shape[:2], device=s.device)
    denom = mask.sum().clamp_min(1.0)
    lm_mask = mask * (labels[:, 1:] != -100).float() if labels is not None else mask
    if teacher_logits is not None and cfg.kd_weight > 0:
        t = teacher_logits[:, :-1].float()
        tau = cfg.temperature
        logp_s = F.log_softmax(s / tau, -1)
        logp_t = F.log_softmax(t / tau, -1)
        kl = (logp_t.exp() * (logp_t - logp_s)).sum(-1)
        kd = (kl * mask).sum() / denom * tau**2
        total = total + cfg.kd_weight * kd
        logs["kd"] = float(kd.detach())
    if labels is not None and cfg.lm_weight > 0:
        tgt = labels[:, 1:]
        ce = F.cross_entropy(s.reshape(-1, s.shape[-1]), tgt.reshape(-1), reduction="none", ignore_index=-100)
        ce = (ce.view_as(mask) * lm_mask).sum() / lm_mask.sum().clamp_min(1.0)
        total = total + cfg.lm_weight * ce
        logs["ce"] = float(ce.detach())
    return total, logs


def hidden_state_loss(
    states: list[torch.Tensor],
    teacher_hidden: tuple[torch.Tensor, ...],
    prelude: int,
    span: int,
    mode: str,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalised MSE between student loop states and teacher residual-stream states.

    ``teacher_hidden`` is HF's ``output_hidden_states`` tuple (index 0 = embeddings, index i =
    output of layer i-1). ``span`` is the number of original layers replaced by the core.
    """
    n = len(states)
    if mode == "final":
        pairs = [(states[-1], teacher_hidden[prelude + span])]
    elif mode == "trajectory":
        pairs = [(states[t], teacher_hidden[prelude + round((t + 1) * span / n)]) for t in range(n)]
    else:
        raise ValueError(mode)
    mask = attention_mask.float() if attention_mask is not None else None
    total = states[0].new_zeros((), dtype=torch.float32)
    for s, t in pairs:
        s32, t32 = s.float(), t.float().detach()
        err = (s32 - t32).pow(2).sum(-1)
        ref = t32.pow(2).sum(-1).clamp_min(1e-6)
        r = err / ref
        total = total + ((r * mask).sum() / mask.sum().clamp_min(1.0) if mask is not None else r.mean())
    return total / len(pairs)


# ------------------------------------------------------------------ chunked LM head + loss
class _Passthrough(nn.Module):
    """Stands in for the LM head: the model returns its final (normed) hidden states as ``logits``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _head_name(model: nn.Module) -> str | None:
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if head is None:
        return None
    for name, child in model.named_children():
        if child is head:
            return name
    return None


@contextmanager
def _without_head(model: nn.Module) -> Any:
    """Temporarily replace ``model``'s LM head by an identity; yields the real head."""
    name = _head_name(model)
    if name is None:
        raise RuntimeError("cannot locate the LM head")
    head = getattr(model, name)
    model._modules[name] = _Passthrough()
    try:
        yield head
    finally:
        model._modules[name] = head


def _apply_head(head: nn.Module, h: torch.Tensor) -> torch.Tensor:
    w = getattr(head, "weight", None)
    return head(h.to(w.dtype) if w is not None else h)


def _hf(model: nn.Module) -> nn.Module:
    return model.base_model if isinstance(model, LoopedModel) else model


@torch.no_grad()
def _head_is_plain(model: nn.Module, call: Any, input_ids: torch.Tensor, attn: torch.Tensor | None) -> bool:
    """True if ``logits == lm_head(final hidden)`` for this model (no softcapping / logit scaling /
    other post-processing), checked once on a short prefix of the batch."""
    cfg = getattr(_hf(model), "config", None)
    if cfg is not None:
        try:
            cfg = cfg.get_text_config()
        except Exception:  # pragma: no cover
            pass
        for name in ("final_logit_softcapping", "logit_scale", "logits_scaling", "output_multiplier_scale"):
            v = getattr(cfg, name, None)
            if v not in (None, 0, 1, 1.0, 0.0):
                return False
    ids = input_ids[:1, :16]
    am = attn[:1, :16] if attn is not None else None
    ref = call(ids, am).logits.float()
    with _without_head(_hf(model)) as head:
        h = call(ids, am).logits
    got = _apply_head(head, h).float()
    if got.shape != ref.shape:
        return False
    # same op on the same rows: equal up to GEMM rounding; any post-processing shows up above this
    return bool((got - ref).abs().max() <= 1e-4 * ref.abs().max().clamp_min(1.0))


def _chunk_sums(hs, ht, tgt, mask, lm_mask, head_s, head_t, tau, do_kd, do_ce):
    s = _apply_head(head_s, hs).float()
    kd = ce = s.new_zeros(())
    if do_kd:
        with torch.no_grad():
            logp_t = F.log_softmax(_apply_head(head_t, ht).float() / tau, -1)
        logp_s = F.log_softmax(s / tau, -1)
        kd = ((logp_t.exp() * (logp_t - logp_s)).sum(-1) * mask).sum()
    if do_ce:
        ce = (F.cross_entropy(s, tgt, reduction="none", ignore_index=-100) * lm_mask).sum()
    return kd, ce


def chunked_distillation_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor | None,
    student_head: nn.Module,
    teacher_head: nn.Module | None,
    labels: torch.Tensor | None,
    cfg: UptrainConfig,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Same value as :func:`distillation_loss` on ``head(hidden)`` logits, computed ``cfg.loss_chunk``
    positions at a time with activation checkpointing (peak memory ~ one chunk of logits)."""
    from torch.utils.checkpoint import checkpoint

    logs: dict[str, float] = {}
    B, S, H = student_hidden.shape
    hs = student_hidden[:, :-1].reshape(-1, H)
    mask = attention_mask[:, 1:].float() if attention_mask is not None else hs.new_ones((B, S - 1), dtype=torch.float32)
    lm_mask = mask * (labels[:, 1:] != -100).float() if labels is not None else mask
    do_kd = teacher_hidden is not None and teacher_head is not None and cfg.kd_weight > 0
    do_ce = labels is not None and cfg.lm_weight > 0
    ht = teacher_hidden[:, :-1].reshape(-1, teacher_hidden.shape[-1]) if do_kd else None
    tgt = labels[:, 1:].reshape(-1) if labels is not None else torch.zeros(hs.shape[0], dtype=torch.long, device=hs.device)
    m, lm = mask.reshape(-1), lm_mask.reshape(-1)
    tau = cfg.temperature
    kd_sum = ce_sum = hs.new_zeros((), dtype=torch.float32)
    n = max(int(cfg.loss_chunk), 1)
    for i in range(0, hs.shape[0], n):
        sl = slice(i, i + n)
        args = (hs[sl], ht[sl] if ht is not None else None, tgt[sl], m[sl], lm[sl])
        fn = lambda a, b, c, d, e: _chunk_sums(a, b, c, d, e, student_head, teacher_head, tau, do_kd, do_ce)  # noqa: E731
        if torch.is_grad_enabled() and hs.requires_grad:
            k, c = checkpoint(fn, *args, use_reentrant=False)
        else:
            k, c = fn(*args)
        kd_sum, ce_sum = kd_sum + k, ce_sum + c
    total = hs.new_zeros((), dtype=torch.float32)
    if do_kd:
        kd = kd_sum / mask.sum().clamp_min(1.0) * tau**2
        total = total + cfg.kd_weight * kd
        logs["kd"] = float(kd.detach())
    if do_ce:
        ce = ce_sum / lm_mask.sum().clamp_min(1.0)
        total = total + cfg.lm_weight * ce
        logs["ce"] = float(ce.detach())
    return total, logs


@contextmanager
def _nullhead() -> Any:
    yield None


def _chunking_ok(student: LoopedModel, fwd: nn.Module, teacher: nn.Module | None, n: int,
                 input_ids: torch.Tensor, attn: torch.Tensor | None) -> bool:
    """Checks once per model that the LM head can be split off exactly; otherwise warns and
    falls back to full logits (e.g. Gemma-2 logit softcapping)."""
    ok = getattr(student, "_loss_chunk_ok", None)
    if ok is None:
        ok = _head_is_plain(student, lambda i, a: fwd(input_ids=i, attention_mask=a, num_iters=n, use_cache=False),
                            input_ids, attn)
        object.__setattr__(student, "_loss_chunk_ok", ok)
    if ok and teacher is not None:
        t_ok = getattr(teacher, "_loss_chunk_ok", None)
        if t_ok is None:
            t_ok = _head_is_plain(teacher, lambda i, a: teacher(input_ids=i, attention_mask=a), input_ids, attn)
            object.__setattr__(teacher, "_loss_chunk_ok", t_ok)
        ok = t_ok
    if not ok and not getattr(student, "_loss_chunk_warned", False):
        warnings.warn("loss_chunk: this model post-processes its logits (e.g. softcapping or scaling), "
                      "using full logits instead")
        object.__setattr__(student, "_loss_chunk_warned", True)
    return ok


def uptrain_step(
    student: LoopedModel,
    batch: dict[str, torch.Tensor],
    cfg: UptrainConfig,
    teacher: nn.Module | None = None,
    num_iters: int | None = None,
    forward_model: nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Forward + loss for one batch (backward is left to the caller / accelerate).

    ``forward_model``: the object to call for the forward pass when ``student`` is wrapped
    (e.g. the DDP module returned by ``accelerate.prepare``) so gradients are synchronised.
    """
    fwd = forward_model if forward_model is not None else student
    n = num_iters if num_iters is not None else sample_num_iters(cfg)
    input_ids = batch["input_ids"]
    attn = batch.get("attention_mask")
    teacher_logits = None
    teacher_hidden = None
    want_hidden = cfg.hidden_kd != "none" and cfg.hidden_weight > 0
    if want_hidden and teacher is None:
        raise ValueError("hidden-state distillation needs a teacher")
    want_kd = teacher is not None and cfg.kd_weight > 0
    chunked = cfg.loss_chunk > 0 and _chunking_ok(student, fwd, teacher if want_kd else None, n, input_ids, attn)
    t_head = None
    if teacher is not None and (want_kd or want_hidden):
        with torch.no_grad(), (_without_head(teacher) if chunked and want_kd else _nullhead()) as t_head:
            t_out = teacher(input_ids=input_ids, attention_mask=attn, output_hidden_states=want_hidden)
            teacher_logits = t_out.logits if want_kd else None  # final hidden states when chunked
            teacher_hidden = t_out.hidden_states if want_hidden else None
            del t_out
    old_k = student.loop_config.bptt_k
    if cfg.bptt_k is not None:
        student.loop_config.bptt_k = cfg.bptt_k
    student.loop.record_states = want_hidden
    try:
        with (_without_head(student.base_model) if chunked else _nullhead()) as s_head:
            out = fwd(input_ids=input_ids, attention_mask=attn, num_iters=n, use_cache=False)
    finally:
        student.loop_config.bptt_k = old_k
        student.loop.record_states = False
    labels = batch.get("labels", input_ids)
    if chunked:
        loss, logs = chunked_distillation_loss(out.logits, teacher_logits, s_head, t_head, labels, cfg, attn)
    else:
        loss, logs = distillation_loss(out.logits, teacher_logits, labels, cfg, attn)
    ponder = student.loop_stats.get("ponder_cost")
    if ponder is not None and cfg.ponder_weight > 0:
        p = ponder.mean()
        loss = loss + cfg.ponder_weight * p
        logs["ponder"] = float(p.detach())
    if want_hidden:
        lc = student.loop_config
        assert lc.original_num_layers is not None and teacher_hidden is not None
        span = lc.original_num_layers - lc.prelude - lc.coda
        hl = hidden_state_loss(student.loop_stats["iteration_states"], teacher_hidden, lc.prelude, span,
                               cfg.hidden_kd, attn)
        loss = loss + cfg.hidden_weight * hl
        logs["hidden"] = float(hl.detach())
    logs["num_iters"] = n
    logs["loss"] = float(loss.detach())
    return loss, logs

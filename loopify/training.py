"""Uptraining utilities: iteration sampling, distillation loss, one training step."""

from __future__ import annotations

import math
import random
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
    if teacher is not None and (cfg.kd_weight > 0 or want_hidden):
        with torch.no_grad():
            t_out = teacher(input_ids=input_ids, attention_mask=attn, output_hidden_states=want_hidden)
            teacher_logits = t_out.logits if cfg.kd_weight > 0 else None
            teacher_hidden = t_out.hidden_states if want_hidden else None
    old_k = student.loop_config.bptt_k
    if cfg.bptt_k is not None:
        student.loop_config.bptt_k = cfg.bptt_k
    student.loop.record_states = want_hidden
    try:
        out = fwd(input_ids=input_ids, attention_mask=attn, num_iters=n, use_cache=False)
    finally:
        student.loop_config.bptt_k = old_k
        student.loop.record_states = False
    labels = batch.get("labels", input_ids)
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

"""Pluggable per-token halting criteria.

A criterion sees the state before and after one loop iteration and returns which tokens
want to stop. Halted tokens keep their state frozen (masked update) so the batch stays
dense; when *every* token has halted the loop breaks early and compute is saved.

Register your own with :func:`register_halting`.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from .config import HaltingConfig
from .modules import HaltingHead


class Halting(nn.Module):
    """Base class. Subclasses implement :meth:`step`."""

    produces_mixture = False

    def __init__(self, cfg: HaltingConfig, hidden_size: int, readout: Callable[[torch.Tensor], torch.Tensor]):
        super().__init__()
        self.cfg = cfg
        object.__setattr__(self, "_readout", readout)  # logit lens: h -> logits (not a submodule)

    def reset(self, h0: torch.Tensor) -> None:
        self._prev_logp: torch.Tensor | None = None

    def step(self, t: int, h_prev: torch.Tensor, h_new: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def output(self, h_last: torch.Tensor) -> torch.Tensor:
        return h_last

    def stats(self) -> dict[str, torch.Tensor]:
        return {}


class ConvergenceHalting(Halting):
    def step(self, t, h_prev, h_new, active):
        num = (h_new.float() - h_prev.float()).norm(dim=-1)
        den = h_prev.float().norm(dim=-1).clamp_min(1e-6)
        return (num / den) < self.cfg.threshold


class KLHalting(Halting):
    def reset(self, h0):
        self._prev_logp = None

    def step(self, t, h_prev, h_new, active):
        with torch.no_grad():
            logp = F.log_softmax(self._readout(h_new).float(), dim=-1)
            if self._prev_logp is None:
                self._prev_logp = F.log_softmax(self._readout(h_prev).float(), dim=-1)
            kl = (logp.exp() * (logp - self._prev_logp)).sum(-1)
            # only update the reference for tokens still running
            self._prev_logp = torch.where(active[..., None], logp, self._prev_logp)
        return kl < self.cfg.threshold


class ACTHalting(Halting):
    """Adaptive Computation Time with a learned halting head and ponder cost."""

    produces_mixture = True

    def __init__(self, cfg, hidden_size, readout):
        super().__init__(cfg, hidden_size, readout)
        self.head = HaltingHead(hidden_size, cfg.act_init_bias)

    def reset(self, h0):
        shape = h0.shape[:-1]
        self._cum = torch.zeros(shape, device=h0.device, dtype=torch.float32)
        self._ponder = torch.zeros(shape, device=h0.device, dtype=torch.float32)
        self._acc = torch.zeros_like(h0, dtype=torch.float32)
        self._final = False
        self.allow_halt = True

    def step(self, t, h_prev, h_new, active):
        p = self.head(h_new)
        eps = self.cfg.threshold
        if not self.allow_halt and not self._final:
            # before min_iters: never halt, and keep some probability mass for later steps
            p = torch.minimum(p, 0.5 * (1.0 - self._cum))
        would_halt = ((self._cum + p) >= (1.0 - eps)) & self.allow_halt
        halt_now = active & (would_halt | self._final)
        remainder = 1.0 - self._cum
        w = torch.where(halt_now, remainder, p) * active.float()
        self._acc = self._acc + w[..., None] * h_new.float()
        self._ponder = self._ponder + active.float() * torch.where(halt_now, 1.0 + remainder, torch.ones_like(p))
        self._cum = self._cum + torch.where(halt_now, remainder, p) * active.float()
        return halt_now

    def mark_final(self) -> None:
        self._final = True

    def output(self, h_last):
        return self._acc.to(h_last.dtype)

    def stats(self):
        return {"ponder_cost": self._ponder}


_HALTING: dict[str, type[Halting]] = {
    "convergence": ConvergenceHalting,
    "kl": KLHalting,
    "act": ACTHalting,
}


def register_halting(name: str, cls: type[Halting]) -> None:
    _HALTING[name] = cls


def build_halting(cfg: HaltingConfig | None, hidden_size: int, readout) -> Halting | None:
    if cfg is None or cfg.criterion == "none":
        return None
    try:
        return _HALTING[cfg.criterion](cfg, hidden_size, readout)
    except KeyError as exc:
        raise ValueError(f"unknown halting criterion {cfg.criterion!r}; known: {sorted(_HALTING)}") from exc

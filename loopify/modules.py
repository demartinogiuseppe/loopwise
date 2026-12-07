"""Small trainable modules: input injection, LoRA for the core, halting head."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:  # pragma: no cover
    from .core import LoopState


class InputInjection(nn.Module):
    """Combines the recurrent state ``h`` with the prelude output ``e``.

    All variants are the identity on ``h`` at initialisation (given ``h_0 = e`` for the
    concatenation variants and ``h_0 = 0`` for ``add``), so ``max_iters=1`` reproduces
    the original model exactly.
    """

    def __init__(self, kind: str, hidden_size: int) -> None:
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            with torch.no_grad():
                self.proj.weight.zero_()
                self.proj.weight[:, :hidden_size].copy_(torch.eye(hidden_size))
        elif kind == "gated":
            self.proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            nn.init.normal_(self.proj.weight, std=0.02 / math.sqrt(2))
            self.gate = nn.Parameter(torch.zeros(hidden_size))
        elif kind not in ("none", "add"):
            raise ValueError(f"unknown injection {kind!r}")

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if self.kind == "none":
            return h
        if self.kind == "add":
            return h + e
        w = self.proj.weight
        cat = torch.cat([h, e.to(h.dtype)], dim=-1).to(w.dtype)
        if self.kind == "linear":
            return self.proj(cat).to(h.dtype)
        return h + (torch.tanh(self.gate) * self.proj(cat)).to(h.dtype)


class LoopLoRA(nn.Module):
    """Wraps a Linear / HF Conv1D inside the core and adds iteration-dependent LoRA deltas.

    The active iteration is read from the shared :class:`LoopState` at call time, so the
    same module serves every iteration of the loop (no global patching, no adapter swapping).
    """

    def __init__(
        self,
        base: nn.Module,
        state: "LoopState",
        r: int,
        alpha: float,
        n_iters: int,
        per_iteration: bool,
        shared: bool,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base
        object.__setattr__(self, "_state", state)  # not a submodule
        self.in_features, self.out_features, self.transposed = _linear_dims(base)
        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dtype = base.weight.dtype
        device = base.weight.device

        def make(n: int) -> tuple[nn.ParameterList, nn.ParameterList]:
            a = nn.ParameterList()
            b = nn.ParameterList()
            for _ in range(n):
                pa = nn.Parameter(torch.empty(r, self.in_features, dtype=dtype, device=device))
                nn.init.kaiming_uniform_(pa, a=math.sqrt(5))
                a.append(pa)
                b.append(nn.Parameter(torch.zeros(self.out_features, r, dtype=dtype, device=device)))
            return a, b

        self.iter_A, self.iter_B = make(n_iters if per_iteration else 0)
        self.shared_A, self.shared_B = make(1 if shared else 0)

    def weight_matrix(self) -> torch.Tensor:
        """Base weight as (out, in)."""
        w = self.base.weight
        return w.t() if self.transposed else w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = None
        xd = self.dropout(x)
        if len(self.shared_A):
            delta = (xd @ self.shared_A[0].t()) @ self.shared_B[0].t()
        if len(self.iter_A):
            t = min(self._state.iteration, len(self.iter_A) - 1)
            d = (xd @ self.iter_A[t].t()) @ self.iter_B[t].t()
            delta = d if delta is None else delta + d
        if delta is None:
            return out
        return out + delta * self.scaling

    @torch.no_grad()
    def init_iteration_from_delta(self, t: int, delta_w: torch.Tensor) -> None:
        """Set adapter ``t`` to the rank-r truncated SVD of ``delta_w`` (out, in)."""
        u, s, vh = torch.linalg.svd(delta_w.float(), full_matrices=False)
        r = min(self.r, s.numel())
        sq = s[:r].sqrt()
        b = (u[:, :r] * sq) / self.scaling
        a = sq[:, None] * vh[:r]
        self.iter_A[t].zero_()
        self.iter_B[t].zero_()
        self.iter_A[t][:r].copy_(a.to(self.iter_A[t].dtype))
        self.iter_B[t][:, :r].copy_(b.to(self.iter_B[t].dtype))


def _linear_dims(m: nn.Module) -> tuple[int, int, bool]:
    if isinstance(m, nn.Linear):
        return m.in_features, m.out_features, False
    if type(m).__name__ == "Conv1D":  # transformers.pytorch_utils.Conv1D, weight (in, out)
        return m.weight.shape[0], m.weight.shape[1], True
    raise TypeError(f"LoRA unsupported for {type(m).__name__}")


def is_lora_target(m: nn.Module) -> bool:
    return isinstance(m, nn.Linear) or type(m).__name__ == "Conv1D"


class HaltingHead(nn.Module):
    """ACT halting unit: p_t = sigmoid(w . h_t + b)."""

    def __init__(self, hidden_size: int, init_bias: float) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(h.to(self.proj.weight.dtype)).squeeze(-1)).to(torch.float32)

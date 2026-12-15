"""Configuration objects for loopwise."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

CoreInit = Literal["subset", "average", "stepwise", "lower"]
Injection = Literal["none", "add", "linear", "gated"]
StateInit = Literal["embed", "zeros", "noise"]
CacheStrategy = Literal["per_iteration", "shared"]
HaltingCriterion = Literal["none", "convergence", "kl", "act"]
LoraMode = Literal["per_iteration", "shared", "both"]

CONFIG_NAME = "loop_config.json"


@dataclass
class HaltingConfig:
    """Per-token adaptive halting.

    criterion:
        ``"convergence"``: halt when ``||h_t - h_{t-1}|| / ||h_{t-1}|| < threshold``.
        ``"kl"``: halt when ``KL(p_t || p_{t-1}) < threshold`` where ``p_t`` is the
        logit-lens distribution ``softmax(lm_head(final_norm(h_t)))``.
        ``"act"``: learned halting head (Graves 2016 / Universal Transformers):
        halt when the cumulative halting probability exceeds ``1 - threshold``.
        During training the output is the ACT-weighted mixture of the states and a
        ponder cost is exposed in ``model.loop_stats``.
    """

    criterion: HaltingCriterion = "convergence"
    threshold: float = 1e-2
    min_iters: int = 1
    act_init_bias: float = -2.0

    def __post_init__(self) -> None:
        if self.min_iters < 1:
            raise ValueError("min_iters must be >= 1")


@dataclass
class LoopLoraConfig:
    """LoRA adapters on the recurrent core.

    mode:
        ``"per_iteration"``: one independent adapter per loop iteration
        (Relaxed Recursive Transformers). Iterations beyond ``max_iters`` reuse the last.
        ``"shared"``: one adapter shared by every iteration.
        ``"both"``: shared + per-iteration.
    init:
        ``"zeros"``: standard LoRA init (B = 0), the looped model is unchanged.
        ``"svd"``: per-iteration adapters are initialised from the truncated SVD of the
        difference between the original layer that iteration *t* replaces and the shared
        core weight (needs ``mode`` in {per_iteration, both}).
    """

    r: int = 8
    alpha: float = 16.0
    mode: LoraMode = "per_iteration"
    target_modules: list[str] | None = None  # None -> every Linear/Conv1D in the core
    init: Literal["zeros", "svd"] = "zeros"
    dropout: float = 0.0


@dataclass
class LoopConfig:
    """How to turn a decoder-only LM into a looped (recurrent-depth) transformer.

    The ``N`` original decoder layers are split into ``prelude`` (first layers, run once),
    a middle span of ``M = N - prelude - coda`` layers that is replaced by a recurrent core
    of ``core_layers`` layers (run ``max_iters`` times with shared weights), and ``coda``
    (last layers, run once).

    With ``core_init="subset"``, ``core_layers == M`` and ``max_iters == 1`` the looped
    model computes exactly the original function (identity injection at init).
    """

    prelude: int = 2
    coda: int = 2
    core_layers: int | None = None
    core_init: CoreInit = "subset"
    core_start: int = 0  # offset inside the middle span, for core_init="subset"
    max_iters: int = 4
    injection: Injection = "gated"
    state_init: StateInit = "embed"
    state_init_std: float = 1.0
    cache_strategy: CacheStrategy = "per_iteration"
    bptt_k: int | None = None  # truncated BPTT: backprop only through the last k iterations
    halting: HaltingConfig | None = None
    lora: LoopLoraConfig | None = None
    # filled by to_looped(): bookkeeping needed to rebuild the model
    base_model_name_or_path: str | None = None
    original_num_layers: int | None = None
    architecture: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.halting, dict):
            self.halting = HaltingConfig(**self.halting)
        if isinstance(self.lora, dict):
            self.lora = LoopLoraConfig(**self.lora)
        if self.prelude < 0 or self.coda < 0:
            raise ValueError("prelude and coda must be >= 0")
        if self.max_iters < 1:
            raise ValueError("max_iters must be >= 1")
        for name, allowed in (("core_init", ("subset", "average", "stepwise", "lower")),
                              ("injection", ("none", "add", "linear", "gated")),
                              ("state_init", ("embed", "zeros", "noise")),
                              ("cache_strategy", ("per_iteration", "shared"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.bptt_k is not None and self.bptt_k < 1:
            raise ValueError("bptt_k must be >= 1")

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, directory: str | os.PathLike[str]) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, CONFIG_NAME), "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, directory: str | os.PathLike[str]) -> "LoopConfig":
        with open(os.path.join(directory, CONFIG_NAME)) as f:
            return cls(**json.load(f))

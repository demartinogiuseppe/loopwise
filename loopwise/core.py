"""The recurrent core: proxies placed in the decoder ``ModuleList`` and the loop controller.

How it works without re-implementing any family's forward:

* The original ``ModuleList`` of decoder layers is replaced by
  ``[prelude layers] + [CoreProxy_0 .. CoreProxy_{K-1}] + [coda layers]``.
* The base model's own forward (embeddings, RoPE, masks for every attention type, final
  norm, LM head, ``generate()``) is untouched and calls the proxies like any layer.
* During iteration 0 each proxy runs its core layer and *records* the exact call it
  received (mask, position embeddings, cache, ...). The last proxy then replays the core
  for the remaining iterations, swapping only the hidden states. Positions therefore do
  not advance between iterations and each layer always gets the mask of its own type
  (causal / sliding window / chunked).
* KV cache: the attention modules address the cache by their ``layer_idx``. For iteration
  ``t`` the controller temporarily points the core layers' ``layer_idx`` to a dedicated
  cache slot (``per_iteration``) or keeps the iteration-0 slot and rolls it back before
  each extra iteration so that only the last iteration's K/V is kept (``shared``).
"""

from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import torch
from torch import nn

from .config import LoopConfig
from .halting import ACTHalting, Halting
from .modules import InputInjection

try:  # transformers >= 4.5x
    from transformers.cache_utils import Cache
except Exception:  # pragma: no cover
    Cache = ()  # type: ignore


@dataclass
class LoopState:
    """Mutable state shared by the controller and the LoRA modules."""

    iteration: int = 0


@dataclass
class _Runtime:
    num_iters: int
    e: torch.Tensor | None = None
    h_init: torch.Tensor | None = None
    records: dict[int, tuple[tuple, dict, bool]] = field(default_factory=dict)
    cache: Any = None
    snapshots: dict[int, dict] = field(default_factory=dict)
    active: torch.Tensor | None = None
    iters_used: torch.Tensor | None = None


# ------------------------------------------------------------------ call plumbing helpers
def _get_hidden(args: tuple, kwargs: dict) -> tuple[torch.Tensor, bool]:
    if args:
        return args[0], True
    return kwargs["hidden_states"], False


def _with_hidden(args: tuple, kwargs: dict, positional: bool, h: torch.Tensor) -> tuple[tuple, dict]:
    if positional:
        return (h,) + tuple(args[1:]), kwargs
    kw = dict(kwargs)
    kw["hidden_states"] = h
    return args, kw


def _out_hidden(out: Any) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out[0]


def _replace_out(out: Any, h: torch.Tensor) -> Any:
    if isinstance(out, torch.Tensor):
        return h
    return (h,) + tuple(out[1:])


def _find_cache(args: tuple, kwargs: dict) -> Any:
    if not isinstance(Cache, tuple):
        for v in list(args) + list(kwargs.values()):
            if isinstance(v, Cache):
                # encoder-decoder wrappers expose the self-attention cache
                return getattr(v, "self_attention_cache", v)
    return None


def _layer_idx_modules(layer: nn.Module) -> list[nn.Module]:
    return [m for m in layer.modules() if isinstance(getattr(m, "layer_idx", None), int)]


def set_layer_idx(layer: nn.Module, idx: int) -> None:
    for m in _layer_idx_modules(layer):
        m.layer_idx = idx


# ------------------------------------------------------------------ cache helpers
def _snapshot(layer: Any) -> dict:
    return dict(layer.__dict__)


def _restore(layer: Any, snap: dict) -> None:
    layer.__dict__.clear()
    layer.__dict__.update(snap)


def _append_chunk(dst: Any, src: Any, q_len: int) -> None:
    """Append the last ``q_len`` K/V positions of ``src`` to ``dst`` (copy fallback)."""
    if not getattr(src, "is_initialized", False) or src.keys is None or src.keys.numel() == 0:
        return
    k = src.keys[..., -q_len:, :]
    v = src.values[..., -q_len:, :]
    dst.update(k, v)
    missing = q_len - k.shape[-2]  # sliding-window layers may keep fewer positions
    if missing > 0 and hasattr(dst, "cumulative_length"):
        dst.cumulative_length += missing


class CoreProxy(nn.Module):
    """Stands in for core layer ``index`` inside the decoder ModuleList."""

    def __init__(self, layer: nn.Module, index: int, controller: "LoopController") -> None:
        super().__init__()
        self.layer = layer
        self.index = index
        object.__setattr__(self, "_controller", controller)
        for attr in ("attention_type", "layer_type", "is_sliding", "sliding_window"):
            if hasattr(layer, attr):
                object.__setattr__(self, attr, getattr(layer, attr))

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._controller.core_call(self.index, args, kwargs)


class LoopController(nn.Module):
    """Owns the loop-specific parameters and runs the recurrence."""

    def __init__(
        self,
        cfg: LoopConfig,
        hidden_size: int,
        core_layers: list[nn.Module],
        n_prelude: int,
        n_coda: int,
        halting: Halting | None,
        state: LoopState,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.P, self.K, self.C = n_prelude, len(core_layers), n_coda
        self.injection = InputInjection(cfg.injection, hidden_size)
        self.halting = halting
        object.__setattr__(self, "core_layers", list(core_layers))
        object.__setattr__(self, "state", state)
        self.override_iters: int | None = None
        self.record_states = False  # keep every iteration's state (hidden-state distillation)
        self.last_stats: dict[str, Any] = {}
        self._rt: _Runtime | None = None

    # ------------------------------------------------------------- slots
    @property
    def base_slots(self) -> int:
        return self.P + self.K + self.C

    def slot(self, t: int, j: int) -> int:
        if t == 0 or self.cfg.cache_strategy == "shared":
            return self.P + j
        return self.base_slots + (t - 1) * self.K + j

    def _ensure_slots(self, cache: Any, T: int) -> None:
        if self.cfg.cache_strategy == "shared":
            needed = self.base_slots
        else:
            needed = self.base_slots + (T - 1) * self.K
        layers = cache.layers
        if T > 1 and any("Static" in type(l).__name__ for l in layers):
            raise NotImplementedError(
                "loopwise supports DynamicCache (incl. sliding window) only: static caches update their "
                "write position in place and cannot be shared across loop iterations. Use the default cache.")
        lazy = getattr(cache, "layer_class_to_replicate", None) is not None
        empty = cache.get_seq_length() == 0
        while len(layers) < needed:
            s = len(layers)
            if s < self.base_slots or (lazy and empty):
                if not lazy:
                    raise RuntimeError("cache has fewer layers than the looped model")
                layers.append(cache.layer_class_to_replicate())
                continue
            # new iteration slot: start from the deepest existing iteration of that layer
            t = (s - self.base_slots) // self.K + 1
            j = (s - self.base_slots) % self.K
            layers.append(copy.copy(layers[self.slot(t - 1, j)]))

    # ------------------------------------------------------------- the loop
    def _num_iters(self) -> int:
        n = self.override_iters if self.override_iters is not None else self.cfg.max_iters
        if n < 1:
            raise ValueError(f"num_iters must be >= 1, got {n}")
        return n

    def _grad_ctx(self, t: int, T: int):
        k = self.cfg.bptt_k
        if k is None or t >= T - k:
            return nullcontext()
        return torch.no_grad()

    def _init_state(self, e: torch.Tensor) -> torch.Tensor:
        si = self.cfg.state_init
        if self.cfg.injection == "add" and si == "embed":
            si = "zeros"
        if si == "embed":
            return e
        if si == "zeros":
            return torch.zeros_like(e)
        return torch.randn_like(e) * self.cfg.state_init_std

    @contextmanager
    def _at_iteration(self, t: int, j: int) -> Iterator[None]:
        layer = self.core_layers[j]
        mods = _layer_idx_modules(layer)
        old = [m.layer_idx for m in mods]
        for m in mods:
            m.layer_idx = self.slot(t, j)
        self.state.iteration = t
        try:
            yield
        finally:
            for m, o in zip(mods, old):
                m.layer_idx = o

    def _call_layer(self, t: int, j: int, args: tuple, kwargs: dict, positional: bool) -> Any:
        """Run core layer j at iteration t. Under gradient checkpointing the recomputation in
        backward must see the same iteration (LoRA adapter, cache slot), so we checkpoint
        ourselves with a closure that re-establishes it instead of HF's per-layer wrapper."""
        layer = self.core_layers[j]
        ckpt = getattr(layer, "gradient_checkpointing", False) and layer.training and torch.is_grad_enabled()
        if not ckpt:
            with self._at_iteration(t, j):
                return layer(*args, **kwargs)
        h, _ = _get_hidden(args, kwargs)
        kw = {k: (None if isinstance(v, Cache) else v) for k, v in kwargs.items()} if not isinstance(Cache, tuple) else dict(kwargs)
        if "use_cache" in kw:
            kw["use_cache"] = False
        rest = tuple(None if (not isinstance(Cache, tuple) and isinstance(a, Cache)) else a for a in args[1:]) if positional else ()

        def run(x: torch.Tensor) -> torch.Tensor:
            a, k = _with_hidden((x,) + rest if positional else (), kw, positional, x)
            layer.gradient_checkpointing = False
            try:
                with self._at_iteration(t, j):
                    return _out_hidden(layer(*a, **k))
            finally:
                layer.gradient_checkpointing = True

        from torch.utils.checkpoint import checkpoint
        return checkpoint(run, h, use_reentrant=False)

    def core_call(self, j: int, args: tuple, kwargs: dict) -> Any:
        h, positional = _get_hidden(args, kwargs)
        if j == 0:
            T = self._num_iters()
            rt = _Runtime(num_iters=T)
            self._rt = rt
            rt.e = h
            rt.h_init = self._init_state(h)
            rt.cache = _find_cache(args, kwargs)
            if rt.cache is not None:
                self._ensure_slots(rt.cache, T)
            rt.active = torch.ones(h.shape[:-1], dtype=torch.bool, device=h.device)
            rt.iters_used = torch.zeros(h.shape[:-1], dtype=torch.long, device=h.device)
            if self.halting is not None:
                self.halting.reset(h)
            self.state.iteration = 0
            with self._grad_ctx(0, T):
                h = self.injection(rt.h_init, rt.e)
            args, kwargs = _with_hidden(args, kwargs, positional, h)
        rt = self._rt
        assert rt is not None, "core proxies called out of order"
        T = rt.num_iters
        rt.records[j] = (args, kwargs, positional)
        if rt.cache is not None and self.cfg.cache_strategy == "shared":
            rt.snapshots[j] = _snapshot(rt.cache.layers[self.slot(0, j)])
        self.state.iteration = 0
        with self._grad_ctx(0, T):
            out = self._call_layer(0, j, args, kwargs, positional)
        if j < self.K - 1:
            return out
        h_new = _out_hidden(out)
        try:
            h_final = self._run_loop(rt, h_new)
        finally:
            self._rt = None
            self.state.iteration = 0
        return _replace_out(out, h_final)

    def _end_iteration(self, rt: _Runtime, t: int, h_prev: torch.Tensor, h_new: torch.Tensor) -> torch.Tensor:
        active = rt.active
        assert active is not None and rt.iters_used is not None
        if not bool(active.all()):
            h_new = torch.where(active[..., None], h_new, h_prev)
        rt.iters_used += active.long()
        if self.halting is not None:
            T = rt.num_iters
            if isinstance(self.halting, ACTHalting) and t == T - 1:
                self.halting.mark_final()
            allowed = t + 1 >= self.halting.cfg.min_iters
            if isinstance(self.halting, ACTHalting):
                self.halting.allow_halt = allowed
                rt.active = active & ~self.halting.step(t, h_prev, h_new, active)
            elif allowed:
                rt.active = active & ~self.halting.step(t, h_prev, h_new, active)
        return h_new

    def _run_loop(self, rt: _Runtime, h: torch.Tensor) -> torch.Tensor:
        T = rt.num_iters
        assert rt.h_init is not None and rt.e is not None
        h = self._end_iteration(rt, 0, rt.h_init, h)
        states = [h] if self.record_states else None
        executed = 1
        q_len = h.shape[-2]
        for t in range(1, T):
            if rt.active is not None and not bool(rt.active.any()):
                break
            with self._grad_ctx(t, T):
                if self.cfg.bptt_k is not None and t == T - self.cfg.bptt_k:
                    h = h.detach()
                x = self.injection(h, rt.e)
                for j in range(self.K):
                    args, kwargs, positional = rt.records[j]
                    args, kwargs = _with_hidden(args, kwargs, positional, x)
                    if rt.cache is not None and self.cfg.cache_strategy == "shared":
                        _restore(rt.cache.layers[self.slot(0, j)], rt.snapshots[j])
                    x = _out_hidden(self._call_layer(t, j, args, kwargs, positional))
                h = self._end_iteration(rt, t, h, x)
            if states is not None:
                states.append(h)
            executed += 1
        # keep every per-iteration cache slot the same length (early exit / fewer iters)
        if rt.cache is not None and self.cfg.cache_strategy == "per_iteration":
            n_layers = len(rt.cache.layers)
            n_iter_slots = (n_layers - self.base_slots) // self.K + 1
            for t in range(executed, n_iter_slots):
                for j in range(self.K):
                    _append_chunk(rt.cache.layers[self.slot(t, j)], rt.cache.layers[self.slot(executed - 1, j)], q_len)
        out = self.halting.output(h) if self.halting is not None else h
        stats: dict[str, Any] = {"num_iters": T, "executed_iters": executed, "iterations": rt.iters_used}
        if self.halting is not None:
            stats.update(self.halting.stats())
        if states is not None:
            stats["iteration_states"] = states
            stats["core_output"] = out
        self.last_stats = stats
        return out


def make_readout(final_norm: nn.Module | None, lm_head: nn.Module | None) -> Callable[[torch.Tensor], torch.Tensor]:
    def readout(h: torch.Tensor) -> torch.Tensor:
        if lm_head is None:
            raise RuntimeError("KL halting needs the output embeddings (lm_head)")
        x = final_norm(h) if final_norm is not None else h
        return lm_head(x.to(lm_head.weight.dtype))

    return readout

"""Generic discovery of the decoder stack + an extensible per-family registry.

Nothing in the core of loopwise is family-specific: the registry only says *where* things
are (the ``nn.ModuleList`` of decoder layers, the final norm). When a ``model_type`` is
not registered, heuristics find the largest homogeneous ``ModuleList`` whose length
matches ``config.num_hidden_layers``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from torch import nn

_FINAL_NORM_NAMES = ("norm", "final_layernorm", "final_layer_norm", "ln_f", "final_norm")


@dataclass(frozen=True)
class ArchitectureSpec:
    """Where the pieces of a causal LM live, as dotted attribute paths from the CausalLM."""

    name: str
    layers_path: str
    final_norm_path: str | None = None
    # optional hook to validate / reject configs this spec cannot handle
    check: Callable[[nn.Module], None] | None = None
    notes: str = ""
    model_types: tuple[str, ...] = field(default_factory=tuple)


_REGISTRY: dict[str, ArchitectureSpec] = {}


def register_architecture(spec: ArchitectureSpec, *model_types: str) -> None:
    """Register (or override) the spec used for the given ``config.model_type`` values."""
    for mt in model_types or spec.model_types or (spec.name,):
        _REGISTRY[mt] = spec


def registered_model_types() -> list[str]:
    return sorted(_REGISTRY)


def _gpt2_check(model: nn.Module) -> None:
    cfg = model.config
    if getattr(cfg, "scale_attn_by_inverse_layer_idx", False):
        raise NotImplementedError(
            "GPT-2 with scale_attn_by_inverse_layer_idx=True ties the attention scale to the "
            "layer index, which loopwise remaps for the KV cache; not supported."
        )


_LLAMA_LIKE = ArchitectureSpec("llama-like", "model.layers", "model.norm")
for _mt in (
    "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3_text", "phi3",
    "olmo", "olmo2", "granite", "cohere", "stablelm", "smollm3", "ministral", "glm",
    "helium", "starcoder2", "exaone4",
):
    register_architecture(_LLAMA_LIKE, _mt)
register_architecture(ArchitectureSpec("phi", "model.layers", "model.final_layernorm"), "phi")
register_architecture(ArchitectureSpec("gpt2", "transformer.h", "transformer.ln_f", check=_gpt2_check), "gpt2")
register_architecture(ArchitectureSpec("gpt_neox", "gpt_neox.layers", "gpt_neox.final_layer_norm"), "gpt_neox")


# ---------------------------------------------------------------------------- helpers
def get_by_path(root: nn.Module, path: str) -> nn.Module:
    obj: nn.Module = root
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def set_by_path(root: nn.Module, path: str, value: nn.Module) -> None:
    parent_path, _, attr = path.rpartition(".")
    parent = get_by_path(root, parent_path) if parent_path else root
    setattr(parent, attr, value)


def _num_layers(model: nn.Module) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    try:
        cfg = cfg.get_text_config()
    except Exception:  # pragma: no cover
        pass
    for name in ("num_hidden_layers", "n_layer", "num_layers"):
        v = getattr(cfg, name, None)
        if isinstance(v, int):
            return v
    return None


def discover_layers_path(model: nn.Module) -> str:
    """Heuristic: the largest homogeneous ModuleList (preferably of length num_hidden_layers)."""
    n = _num_layers(model)
    best: tuple[int, int, str] | None = None
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.ModuleList) or len(mod) == 0:
            continue
        classes = {type(m) for m in mod}
        if len(classes) != 1:
            continue
        n_params = sum(p.numel() for p in mod.parameters())
        score = (1 if n is not None and len(mod) == n else 0, n_params)
        if best is None or score > best[:2]:
            best = (score[0], score[1], name)
    if best is None:
        raise ValueError("Could not find the decoder layer stack (no homogeneous nn.ModuleList).")
    return best[2]


def discover_final_norm_path(model: nn.Module, layers_path: str) -> str | None:
    parent_path = layers_path.rpartition(".")[0]
    parent = get_by_path(model, parent_path) if parent_path else model
    for name in _FINAL_NORM_NAMES:
        if isinstance(getattr(parent, name, None), nn.Module):
            return f"{parent_path}.{name}" if parent_path else name
    return None


def resolve_architecture(model: nn.Module) -> ArchitectureSpec:
    """Return the registered spec for ``model.config.model_type`` or a discovered one."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    spec = _REGISTRY.get(model_type) if model_type else None
    if spec is not None:
        try:
            layers = get_by_path(model, spec.layers_path)
            if isinstance(layers, nn.ModuleList):
                if spec.check:
                    spec.check(model)
                return spec
        except AttributeError:
            pass
    layers_path = discover_layers_path(model)
    return ArchitectureSpec(
        name=f"discovered:{model_type}",
        layers_path=layers_path,
        final_norm_path=discover_final_norm_path(model, layers_path),
        notes="found by heuristics",
    )

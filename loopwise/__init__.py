"""loopwise: turn any HF decoder-only LM into a looped (recurrent-depth) transformer."""

from .config import HaltingConfig, LoopConfig, LoopLoraConfig
from .halting import Halting, register_halting
from .model import LoopedModel, loopify, to_looped
from .probe import ProbeConfig, probe
from .registry import ArchitectureSpec, register_architecture, registered_model_types, resolve_architecture

__all__ = [
    "ArchitectureSpec",
    "Halting",
    "HaltingConfig",
    "LoopConfig",
    "LoopLoraConfig",
    "LoopedModel",
    "ProbeConfig",
    "probe",
    "register_architecture",
    "register_halting",
    "registered_model_types",
    "resolve_architecture",
    "to_looped",
]

__version__ = "0.1.0"

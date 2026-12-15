"""The library was renamed from ``loopify`` to ``loopwise``: old imports and saved files must keep working."""
from __future__ import annotations

import importlib
import sys

import pytest
import torch

from conftest import make_model
import loopwise
from loopwise import LoopConfig, LoopedModel, LoopLoraConfig, to_looped


def _import_old():
    for name in [m for m in sys.modules if m == "loopify" or m.startswith("loopify.")]:
        del sys.modules[name]
    with pytest.warns(FutureWarning, match="renamed to 'loopwise'"):
        return importlib.import_module("loopify")


def test_old_package_is_an_alias():
    old = _import_old()
    assert old.LoopedModel is loopwise.LoopedModel and old.LoopConfig is loopwise.LoopConfig
    assert old.loopify is loopwise.to_looped and loopwise.loopify is loopwise.to_looped
    from loopify.model import ADAPTER_NAME, LoopedModel as OldLoopedModel  # noqa: N811
    from loopify.registry import register_architecture
    assert ADAPTER_NAME == "loop_adapter.safetensors"
    assert OldLoopedModel is LoopedModel and register_architecture is loopwise.register_architecture
    assert importlib.import_module("loopify.unroll") is importlib.import_module("loopwise.unroll")


def test_adapter_saved_by_old_name_loads_with_new_name(tmp_path, tokens):
    old = _import_old()
    m = old.loopify(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=3,
                                                    lora=LoopLoraConfig(r=4)))
    with torch.no_grad():
        for p in m.loop_parameters():
            p.add_(torch.randn_like(p) * 0.05)
        ref = m(tokens).logits
    m.save_pretrained(tmp_path)
    saved = (tmp_path / "loop_config.json").read_text() + (tmp_path / "base_config.json").read_text()
    assert "loopify" not in saved and "loopwise" not in saved  # no package name in saved files
    m2 = LoopedModel.from_pretrained(tmp_path)
    with torch.no_grad():
        assert torch.allclose(m2(tokens).logits, ref, atol=1e-5)

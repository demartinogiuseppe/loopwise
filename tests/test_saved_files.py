"""Saved adapters carry no package name, so adapters trained before the rename to ``loopwise`` still load."""
from __future__ import annotations

import torch

from conftest import make_model
from loopwise import LoopConfig, LoopedModel, LoopLoraConfig, to_looped


def test_saved_adapter_has_no_package_name_and_reloads(tmp_path, tokens):
    m = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=3,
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

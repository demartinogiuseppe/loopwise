"""Loading files received from others: no code runs, existing files keep loading."""
from __future__ import annotations

import json
import os
import pickle
import random

import pytest
import torch

from conftest import make_model
from loopwise import LoopConfig, LoopedModel, LoopLoraConfig, to_looped
from loopwise.model import _saved_attn, _saved_dtype


def test_training_checkpoint_loads_with_weights_only(tmp_path):
    """Same layout as uptrain.save_checkpoint, including an fp16 loss-scaler state."""
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.AdamW([p], lr=1e-3)
    p.grad = torch.randn(4, 4)
    opt.step()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    state = {"params": {"w": p.detach()}, "opt": opt.state_dict(), "sched": sched.state_dict(),
             "scaler": scaler.state_dict(), "step": 7,
             "rng": {"torch": torch.get_rng_state(), "py": random.getstate(), "cuda": None}}
    path = tmp_path / "ckpt.pt"
    torch.save(state, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert loaded["step"] == 7
    random.setstate(loaded["rng"]["py"])


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_malicious_checkpoint_is_refused(tmp_path):
    path = tmp_path / "ckpt.pt"
    with open(path, "wb") as f:
        pickle.dump({"step": _Evil()}, f, protocol=2)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, map_location="cpu", weights_only=True)


def test_saved_values_are_validated():
    assert _saved_dtype("float16") is torch.float16
    for bad in ("load", "nn", "no_such_thing"):
        with pytest.raises(ValueError):
            _saved_dtype(bad)
    assert _saved_attn("sdpa") == "sdpa"
    assert _saved_attn("someone/attention-kernel") is None
    assert _saved_attn(None) is None


def test_tampered_config_does_not_reach_custom_code(tmp_path, tokens):
    m = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=2,
                                                  lora=LoopLoraConfig(r=4)))
    with torch.no_grad():
        ref = m(tokens).logits
    m.save_pretrained(tmp_path)
    cfg_path, base_path = tmp_path / "loop_config.json", tmp_path / "base_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["extra"]["attn_implementation"] = "someone/attention-kernel"
    cfg_path.write_text(json.dumps(cfg))
    base = json.loads(base_path.read_text())
    base["auto_map"] = {"AutoModelForCausalLM": "someone/repo--modeling.Model"}
    base_path.write_text(json.dumps(base))
    m2 = LoopedModel.from_pretrained(tmp_path)
    assert "auto_map" not in m2.base_model.config.to_dict()
    with torch.no_grad():
        torch.testing.assert_close(m2(tokens).logits, ref, atol=1e-5, rtol=1e-5)

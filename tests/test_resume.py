"""uptrain.py: an interrupted run resumed from its checkpoint ends with the same weights."""
import importlib.util
import os
import sys

import pytest
import torch
from safetensors.torch import load_file

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "uptrain.py")


def _load_script():
    spec = importlib.util.spec_from_file_location("uptrain_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(mod, monkeypatch, out, *extra):
    monkeypatch.setattr(sys, "argv", ["uptrain.py", "--smoke", "--output", str(out), "--save-every", "3", *extra])
    mod.main()


def test_resume_matches_uninterrupted(tmp_path, monkeypatch):
    mod = _load_script()
    _run(mod, monkeypatch, tmp_path / "a")
    full = load_file(str(tmp_path / "a" / "loop_model.safetensors"))

    real_step, calls = mod.uptrain_step, {"n": 0}

    def crashing_step(*a, **k):
        calls["n"] += 1
        if calls["n"] > 4:  # steps 0-3 done, checkpoint written after step 2
            raise KeyboardInterrupt
        return real_step(*a, **k)

    monkeypatch.setattr(mod, "uptrain_step", crashing_step)
    with pytest.raises(KeyboardInterrupt):
        _run(mod, monkeypatch, tmp_path / "b")
    assert torch.load(str(tmp_path / "b" / "ckpt.pt"), weights_only=False)["step"] == 3

    monkeypatch.setattr(mod, "uptrain_step", real_step)
    _run(mod, monkeypatch, tmp_path / "b", "--resume")
    resumed = load_file(str(tmp_path / "b" / "loop_model.safetensors"))
    assert full.keys() == resumed.keys()
    for k in full:
        torch.testing.assert_close(full[k], resumed[k], msg=k)

"""Hidden-state (trajectory) distillation."""
from __future__ import annotations

import torch

from conftest import make_model
from loopwise import LoopConfig, LoopLoraConfig, to_looped
from loopwise.training import UptrainConfig, uptrain_step


def _student(lora_r=64):
    return to_looped(make_model("llama"), LoopConfig(
        prelude=1, coda=1, core_layers=2, core_init="average", max_iters=2,
        lora=LoopLoraConfig(r=lora_r, alpha=lora_r, init="svd")))


def test_trajectory_loss_zero_for_exact_reconstruction(tokens):
    """Full-rank SVD init reproduces the original, so every iteration matches its teacher depth."""
    teacher = make_model("llama")
    cfg = UptrainConfig(max_iters=2, iters_distribution="fixed", kd_weight=0, lm_weight=0, hidden_kd="trajectory")
    _, logs = uptrain_step(_student(), {"input_ids": tokens}, cfg, teacher=teacher)
    assert logs["hidden"] < 1e-8


def test_hidden_kd_trains_and_does_not_leak_state(tokens):
    teacher = make_model("llama")
    s = _student(lora_r=2)
    s.freeze_base()
    opt = torch.optim.Adam([p for p in s.parameters() if p.requires_grad], lr=1e-2)
    cfg = UptrainConfig(max_iters=2, iters_distribution="fixed", kd_weight=0, lm_weight=0, hidden_kd="final")
    first = None
    for _ in range(20):
        loss, logs = uptrain_step(s, {"input_ids": tokens}, cfg, teacher=teacher)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else logs["hidden"]
    assert logs["hidden"] < first
    s(tokens)
    assert "iteration_states" not in s.loop_stats

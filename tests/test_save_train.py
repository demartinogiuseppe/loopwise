"""Save/load round trips and the uptraining utilities."""
from __future__ import annotations

import random

import torch

from conftest import make_model
from loopwise import HaltingConfig, LoopConfig, LoopedModel, LoopLoraConfig, to_looped
from loopwise.training import UptrainConfig, distillation_loss, sample_num_iters, uptrain_step


def _cfg(**kw):
    return LoopConfig(prelude=1, coda=1, core_layers=2, core_init="average", max_iters=3,
                      lora=LoopLoraConfig(r=4, init="svd"), halting=HaltingConfig("act"), **kw)


def _perturb(m):
    with torch.no_grad():
        for p in m.loop_parameters():
            p.add_(torch.randn_like(p) * 0.05)


def test_full_save_load_roundtrip(tmp_path, tokens):
    m = to_looped(make_model("qwen2"), _cfg())
    _perturb(m)
    with torch.no_grad():
        ref = m(tokens).logits
    m.save_pretrained(tmp_path)
    m2 = LoopedModel.from_pretrained(tmp_path)
    m2.eval()
    with torch.no_grad():
        torch.testing.assert_close(m2(tokens).logits, ref)
    assert m2.loop_config.lora.init == "svd"


def test_adapter_only_roundtrip(tmp_path, tokens):
    m = to_looped(make_model("llama"), _cfg())
    _perturb(m)
    with torch.no_grad():
        ref = m(tokens).logits
    m.save_pretrained(tmp_path, adapter_only=True)
    m2 = LoopedModel.from_pretrained(tmp_path, base_model=make_model("llama"))
    with torch.no_grad():
        torch.testing.assert_close(m2(tokens).logits, ref)


def test_sample_num_iters_ranges():
    rng = random.Random(0)
    for dist in ("uniform", "lognormal_poisson", "fixed"):
        cfg = UptrainConfig(min_iters=1, max_iters=6, iters_distribution=dist)
        xs = [sample_num_iters(cfg, rng) for _ in range(200)]
        assert min(xs) >= 1 and max(xs) <= 6


def test_distillation_loss_zero_when_equal():
    logits = torch.randn(2, 5, 11)
    loss, logs = distillation_loss(logits, logits.clone(), None, UptrainConfig(lm_weight=0))
    assert abs(logs["kd"]) < 1e-6


def test_uptrain_reduces_distillation_loss(tokens):
    teacher = make_model("llama")
    student = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, core_init="average",
                                                     max_iters=2, lora=LoopLoraConfig(r=4, mode="per_iteration")))
    student.freeze_base()
    student.train()
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=1e-2)
    cfg = UptrainConfig(max_iters=2, iters_distribution="fixed", lm_weight=0.0)
    batch = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}
    losses = []
    for _ in range(30):
        loss, logs = uptrain_step(student, batch, cfg, teacher=teacher)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(logs["kd"])
    assert losses[-1] < 0.5 * losses[0]


def test_truncated_bptt_blocks_early_gradients(tokens):
    m = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=1, max_iters=4, bptt_k=1,
                                               lora=LoopLoraConfig(r=2, target_modules=["q_proj"])))
    m.freeze_base()
    lora = [x for x in m.modules() if type(x).__name__ == "LoopLoRA"][0]
    with torch.no_grad():
        for b in lora.iter_B:
            b.normal_(std=0.1)
    m(tokens).logits.sum().backward()
    assert lora.iter_B[3].grad is not None and lora.iter_B[3].grad.abs().sum() > 0
    for t in range(3):
        assert lora.iter_B[t].grad is None or lora.iter_B[t].grad.abs().sum() == 0
    # the prelude still receives gradient through input injection
    assert m.loop.injection.gate.grad is not None


def test_gradient_checkpointing_matches(tokens):
    m = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=3))
    m.train()
    m(tokens).logits.sum().backward()
    g1 = m.loop.injection.proj.weight.grad.clone()
    m.zero_grad()
    m.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m(tokens).logits.sum().backward()
    torch.testing.assert_close(m.loop.injection.proj.weight.grad, g1, atol=1e-5, rtol=1e-4)


def test_from_pretrained_local_directory_is_not_downloaded(tmp_path):
    from loopwise.model import _resolve_directory

    assert _resolve_directory(tmp_path) == str(tmp_path)

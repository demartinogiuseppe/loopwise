"""Chunked LM head + loss: same loss and gradients as the full-logits path, less memory."""
from __future__ import annotations

import warnings

import pytest
import torch

from conftest import make_model
from loopwise import LoopConfig, LoopLoraConfig, to_looped
from loopwise.training import UptrainConfig, uptrain_step


def _pair(family="llama"):
    teacher = make_model(family).requires_grad_(False)
    student = to_looped(make_model(family), LoopConfig(
        prelude=1, coda=1, core_layers=2, core_init="average", max_iters=3,
        lora=LoopLoraConfig(r=4, alpha=8, init="svd")))
    student.freeze_base()
    return teacher, student


def _run(teacher, student, tokens, chunk, **kw):
    cfg = UptrainConfig(iters_distribution="fixed", max_iters=3, kd_weight=1.0, lm_weight=0.1,
                        temperature=kw.pop("temperature", 1.0), hidden_kd="trajectory", loss_chunk=chunk, **kw)
    student.zero_grad(set_to_none=True)
    loss, logs = uptrain_step(student, {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}, cfg,
                              teacher=teacher)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in student.named_parameters() if p.requires_grad}
    return loss.detach(), logs, grads


@pytest.mark.parametrize("family", ["llama", "qwen2", "gpt_neox", "gpt2"])
@pytest.mark.parametrize("chunk", [1, 5, 7, 1000])
def test_chunked_matches_full(family, chunk, tokens):
    teacher, student = _pair(family)
    ref_loss, ref_logs, ref_g = _run(teacher, student, tokens, 0, temperature=2.0)
    loss, logs, g = _run(teacher, student, tokens, chunk, temperature=2.0)
    assert getattr(student, "_loss_chunk_ok") is True
    assert torch.allclose(loss, ref_loss, rtol=1e-6, atol=1e-7)
    for k in ("kd", "ce", "hidden"):
        assert logs[k] == pytest.approx(ref_logs[k], rel=1e-5, abs=1e-6)
    for n in ref_g:
        assert torch.allclose(g[n], ref_g[n], rtol=1e-5, atol=1e-7), n


def test_padding_and_ignored_labels(tokens):
    teacher, student = _pair()
    am = torch.ones_like(tokens)
    am[1, -4:] = 0
    labels = tokens.clone()
    labels[0, 3:6] = -100
    out = []
    for chunk in (0, 3):
        cfg = UptrainConfig(iters_distribution="fixed", max_iters=2, loss_chunk=chunk)
        loss, _ = uptrain_step(student, {"input_ids": tokens, "attention_mask": am, "labels": labels}, cfg,
                               teacher=teacher)
        out.append(loss.detach())
    assert torch.allclose(out[0], out[1], rtol=1e-6)


def test_softcapped_logits_fall_back(tokens):
    """Gemma-2 post-processes logits (final softcapping): chunking must detect it and fall back."""
    teacher, student = _pair("gemma2")
    ref_loss, _, _ = _run(teacher, student, tokens, 0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        loss, _, _ = _run(teacher, student, tokens, 4)
    assert getattr(student, "_loss_chunk_ok") is False
    assert any("loss_chunk" in str(x.message) for x in w)
    assert torch.allclose(loss, ref_loss)


def test_head_restored(tokens):
    teacher, student = _pair()
    head_s, head_t = student.get_output_embeddings(), teacher.get_output_embeddings()
    _run(teacher, student, tokens, 4)
    assert student.get_output_embeddings() is head_s and teacher.get_output_embeddings() is head_t
    assert student(tokens).logits.shape[-1] == head_s.weight.shape[0]

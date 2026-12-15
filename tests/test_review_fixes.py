"""Regression tests for issues found in the independent review."""
from __future__ import annotations

import pytest
import torch

from conftest import make_model
from loopwise import HaltingConfig, LoopConfig, LoopedModel, LoopLoraConfig, to_looped
from loopwise.modules import LoopLoRA


def _lora_grads(ckpt: bool, tokens):
    m = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=3,
                                               lora=LoopLoraConfig(r=4)))
    m.freeze_base()
    torch.manual_seed(5)
    for mod in m.modules():
        if isinstance(mod, LoopLoRA):
            with torch.no_grad():
                for b in mod.iter_B:
                    b.normal_(std=0.1)
    m.train()
    if ckpt:
        m.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m(tokens).logits.pow(2).mean().backward()
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def test_grad_checkpointing_with_per_iteration_lora(tokens):
    a, b = _lora_grads(False, tokens), _lora_grads(True, tokens)
    assert a.keys() == b.keys() and len(a) > 0
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kw", [dict(core_layers=2, core_start=1), dict(prelude=0, coda=0, core_layers=3, core_init="stepwise")])
def test_svd_init_when_reference_is_a_core_layer(kw, tokens):
    base = dict(prelude=1, coda=1, max_iters=2, lora=LoopLoraConfig(r=4, init="svd"))
    base.update(kw)
    m = to_looped(make_model("llama"), LoopConfig(**base))
    assert torch.isfinite(m(tokens).logits).all()


def test_static_cache_rejected(tokens):
    m = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=3))
    with pytest.raises(NotImplementedError):
        m.generate(tokens, max_new_tokens=2, cache_implementation="static", pad_token_id=0)


def test_from_pretrained_keeps_dtype_and_attn(tmp_path, tokens):
    base = make_model("llama").to(torch.bfloat16)
    m = to_looped(base, LoopConfig(prelude=1, coda=1, max_iters=2))
    with torch.no_grad():
        ref = m(tokens).logits
    m.save_pretrained(tmp_path)
    m2 = LoopedModel.from_pretrained(tmp_path)
    assert next(m2.parameters()).dtype == torch.bfloat16
    assert m2.base_model.config._attn_implementation == "eager"
    with torch.no_grad():
        # bf16: HF keeps RoPE inv_freq in fp32 when built with dtype=, vs .to(bf16) here
        torch.testing.assert_close(m2.eval()(tokens).logits, ref, atol=1e-2, rtol=1e-2)


def test_act_respects_min_iters_and_num_iters_validated(tokens):
    m = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=5,
                                               halting=HaltingConfig("act", act_init_bias=10, min_iters=3)))
    m(tokens)
    assert m.loop_stats["executed_iters"] == 3
    with pytest.raises(ValueError):
        m(tokens, num_iters=0)


def test_config_validation():
    with pytest.raises(ValueError):
        LoopConfig(cache_strategy="per_iter")  # type: ignore[arg-type]

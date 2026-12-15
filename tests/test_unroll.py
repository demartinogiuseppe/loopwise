"""Unrolled export: the loop expanded into standard layers, LoRA merged."""
from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM

from conftest import ALL_FAMILIES, make_model
from loopwise import LoopConfig, LoopLoraConfig, to_looped
from loopwise.unroll import _injection_dropped, compare, save_unrolled, size_report, unroll


def _randomize_lora(looped, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in looped.named_parameters():
            if any(k in n for k in ("iter_B", "shared_B")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)


def _looped(family, injection="none", mode="both", T=3, **kw):
    cfg = LoopConfig(prelude=1, coda=2, core_layers=2, core_init="average", max_iters=T, injection=injection,
                     lora=LoopLoraConfig(r=4, mode=mode, init="zeros") if mode else None, **kw)
    looped = to_looped(make_model(family), cfg)
    if mode:
        _randomize_lora(looped)
    return looped


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_unrolled_matches_looped(family, tokens):
    looped = _looped(family)
    un = unroll(looped)
    assert un.config.num_hidden_layers == 1 + 2 * 3 + 2
    mask = torch.ones_like(tokens)
    mask[0, :3] = 0
    with torch.no_grad():
        a = looped(tokens, attention_mask=mask).logits
        b = un(tokens, attention_mask=mask).logits
    torch.testing.assert_close(b[mask.bool()], a[mask.bool()], atol=1e-4, rtol=1e-4)
    types = getattr(un.config, "layer_types", None)
    if types is not None:
        assert len(types) == un.config.num_hidden_layers
        lt = looped.base_model.config.layer_types  # prelude, core..., coda
        assert types == lt[:1] + lt[1:3] * 3 + lt[3:]


@pytest.mark.parametrize("T", [1, 2, 5])
def test_other_iteration_counts(T, tokens):
    looped = _looped("qwen2", T=3)
    un = unroll(looped, num_iters=T)
    with torch.no_grad():
        torch.testing.assert_close(un(tokens).logits, looped(tokens, num_iters=T).logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", ["per_iteration", "shared", None])
def test_lora_modes(mode, tokens):
    looped = _looped("llama", mode=mode)
    un = unroll(looped)
    with torch.no_grad():
        torch.testing.assert_close(un(tokens).logits, looped(tokens).logits, atol=1e-4, rtol=1e-4)
    # per-iteration copies really differ when the adapters differ
    if mode == "per_iteration":
        w = [un.model.layers[1 + 2 * t].self_attn.q_proj.weight for t in range(3)]
        assert not torch.equal(w[0], w[1])


def test_save_and_load_without_loopwise(tmp_path, tokens):
    looped = _looped("qwen2")
    info = save_unrolled(looped, tmp_path / "out", check_ids=tokens)
    assert info["check"]["max_abs_logit_diff"] < 1e-3
    assert info["check"]["top1_agreement"] == 1.0
    assert (tmp_path / "out" / "model.safetensors").exists()
    plain = AutoModelForCausalLM.from_pretrained(tmp_path / "out", dtype=torch.float32)
    assert type(plain).__module__.startswith("transformers.")
    with torch.no_grad():
        torch.testing.assert_close(plain(tokens).logits, looped(tokens).logits, atol=1e-4, rtol=1e-4)


def test_cached_generation_matches(tokens):
    looped = _looped("llama")
    un = unroll(looped)
    prompt = tokens[:1, :6]
    kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=0, attention_mask=torch.ones_like(prompt))
    assert torch.equal(un.generate(prompt, **kw), looped.generate(prompt, **kw))


def test_gated_injection_needs_drop(tokens):
    looped = _looped("llama", injection="gated")
    # gate at init is zero -> exact
    un = unroll(looped)
    assert any("exact" in n for n in un.unroll_notes)
    with torch.no_grad():
        torch.testing.assert_close(un(tokens).logits, looped(tokens).logits, atol=1e-4, rtol=1e-4)
        looped.loop.injection.gate.fill_(0.5)
    with pytest.raises(ValueError, match="injection"):
        unroll(looped)
    un = unroll(looped, injection_policy="drop")
    assert any("dropped" in n for n in un.unroll_notes)
    with torch.no_grad(), _injection_dropped(looped):
        torch.testing.assert_close(un(tokens).logits, looped(tokens).logits, atol=1e-4, rtol=1e-4)
    res = compare(looped, un, tokens)
    assert res["kl_mean"] > 0


def test_add_injection_and_halting_rules():
    looped = _looped("llama", injection="add")
    with pytest.raises(ValueError):
        unroll(looped)
    unroll(looped, injection_policy="drop")
    from loopwise import HaltingConfig
    looped = _looped("llama", halting=HaltingConfig(criterion="kl", threshold=1e-2))
    assert any("halting" in n for n in unroll(looped).unroll_notes)


def test_unrolled_is_larger():
    looped = _looped("llama", T=3)
    sizes = size_report(looped, unroll(looped))
    assert sizes["unrolled_params"] > sizes["looped_params"]

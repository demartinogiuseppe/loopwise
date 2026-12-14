"""Milestone 2: fixed loop, KV cache strategies, generate()."""
from __future__ import annotations

import pytest
import torch
from transformers import DynamicCache

from conftest import ALL_FAMILIES, make_model
from loopwise import LoopConfig, to_looped


def _looped(family, strategy="per_iteration", T=3, core_layers=2, **kw):
    m = make_model(family)
    return to_looped(m, LoopConfig(prelude=1, coda=1, core_layers=core_layers, max_iters=T, cache_strategy=strategy, **kw))


def _incremental_logits(model, tokens, split, num_iters=None):
    """Prefill `split` tokens, then decode the rest one at a time with the cache."""
    out = model(tokens[:, :split], use_cache=True, num_iters=num_iters)
    cache = out.cache if hasattr(out, "cache") else out.past_key_values
    logits = [out.logits]
    for i in range(split, tokens.shape[1]):
        out = model(tokens[:, i:i + 1], cache=cache, use_cache=True, num_iters=num_iters)
        cache = out.cache if hasattr(out, "cache") else out.past_key_values
        logits.append(out.logits)
    return torch.cat(logits, dim=1), cache


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_per_iteration_cache_is_exact(family, tokens):
    """Per-iteration cache: incremental decoding == full recomputation, for T > 1."""
    model = _looped(family, T=3)
    with torch.no_grad():
        full = model(tokens).logits
        inc, cache = _incremental_logits(model, tokens, split=5)
    torch.testing.assert_close(inc, full, atol=1e-4, rtol=1e-4)
    # prelude(1) + core(2) + coda(1) + 2 extra iterations x 2 core layers
    assert len(cache.layers) == 4 + 2 * 2


@pytest.mark.parametrize("family", ["llama", "qwen2", "mistral", "gemma3_text", "gpt2"])
def test_shared_cache_runs_and_is_small(family, tokens):
    model = _looped(family, strategy="shared", T=3)
    with torch.no_grad():
        inc, cache = _incremental_logits(model, tokens, split=5)
    assert len(cache.layers) == 4
    assert torch.isfinite(inc).all()


@pytest.mark.parametrize("strategy", ["per_iteration", "shared"])
def test_shared_equals_per_iter_at_one_iteration(strategy, tokens):
    ref = make_model("llama")
    with torch.no_grad():
        full = ref(tokens).logits
    model = _looped("llama", strategy=strategy, T=1, core_layers=None)
    with torch.no_grad():
        inc, _ = _incremental_logits(model, tokens, split=4)
    torch.testing.assert_close(inc, full, atol=1e-4, rtol=1e-4)


def test_shared_cache_keeps_last_iteration(tokens):
    """With the shared strategy the cached K/V of the prompt is the one of the last iteration."""
    model = _looped("llama", strategy="shared", T=3)
    with torch.no_grad():
        out = model(tokens, use_cache=True)
    c = out.cache if hasattr(out, "cache") else out.past_key_values
    assert all(layer.keys.shape[-2] == tokens.shape[1] for layer in c.layers)


@pytest.mark.parametrize("family", ["llama", "qwen2", "gemma3_text", "gpt_neox", "gpt2", "phi"])
@pytest.mark.parametrize("strategy", ["per_iteration", "shared"])
def test_generate_with_and_without_cache(family, strategy, tokens):
    model = _looped(family, strategy=strategy, T=3)
    mask = torch.ones_like(tokens)
    kw = dict(max_new_tokens=6, do_sample=False, attention_mask=mask, pad_token_id=0)
    with_cache = model.generate(tokens, use_cache=True, **kw)
    no_cache = model.generate(tokens, use_cache=False, **kw)
    assert with_cache.shape == (2, 18)
    if strategy == "per_iteration":
        assert torch.equal(with_cache, no_cache)


def test_generate_left_padding(tokens):
    model = _looped("qwen2", T=2)
    mask = torch.ones_like(tokens)
    mask[0, :4] = 0
    a = model.generate(tokens, attention_mask=mask, max_new_tokens=4, do_sample=False, pad_token_id=0)
    b = model.generate(tokens, attention_mask=mask, max_new_tokens=4, do_sample=False, pad_token_id=0, use_cache=False)
    assert torch.equal(a, b)


def test_more_iterations_at_test_time_extends_cache(tokens):
    """Raising num_iters mid-generation creates new slots seeded from the deepest one."""
    model = _looped("llama", T=2)
    with torch.no_grad():
        out = model(tokens[:, :6], use_cache=True, num_iters=2)
        cache = out.cache if hasattr(out, "cache") else out.past_key_values
        assert len(cache.layers) == 6
        out = model(tokens[:, 6:7], cache=cache, use_cache=True, num_iters=4)
        assert len(cache.layers) == 10
        assert all(l.keys.shape[-2] == 7 for l in cache.layers)
        # and back to fewer iterations: unused slots are kept aligned
        out = model(tokens[:, 7:8], cache=cache, use_cache=True, num_iters=1)
        assert all(l.keys.shape[-2] == 8 for l in cache.layers)
        assert torch.isfinite(out.logits).all()


def test_sliding_window_cache_beyond_window():
    """Mistral with window 4: decode past the window with per-iteration cache stays exact."""
    model = _looped("mistral", T=2)
    toks = torch.randint(0, 128, (1, 14))
    with torch.no_grad():
        full = model(toks).logits
        inc, _ = _incremental_logits(model, toks, split=3)
    torch.testing.assert_close(inc, full, atol=1e-4, rtol=1e-4)


def test_lazy_dynamic_cache(tokens):
    model = _looped("llama", T=3)
    with torch.no_grad():
        full = model(tokens).logits
        cache = DynamicCache()
        out = model(tokens[:, :5], cache=cache, use_cache=True)
        out2 = model(tokens[:, 5:], cache=cache, use_cache=True)
    torch.testing.assert_close(torch.cat([out.logits, out2.logits], 1), full, atol=1e-4, rtol=1e-4)

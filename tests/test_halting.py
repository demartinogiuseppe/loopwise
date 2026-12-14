"""Milestone 4: adaptive per-token halting and early exit."""
from __future__ import annotations

import pytest
import torch

from conftest import make_model
from loopwise import HaltingConfig, LoopConfig, to_looped
from loopwise.halting import Halting, register_halting


def _looped(halting, T=6, injection="none", **kw):
    return to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=T,
                                                   injection=injection, halting=halting, **kw))


def test_no_halting_runs_all_iterations(tokens):
    m = _looped(None)
    m(tokens)
    assert m.loop_stats["executed_iters"] == 6
    assert (m.loop_stats["iterations"] == 6).all()


def test_huge_threshold_exits_after_min_iters(tokens):
    m = _looped(HaltingConfig("convergence", threshold=1e9, min_iters=2))
    m(tokens)
    assert m.loop_stats["executed_iters"] == 2
    assert (m.loop_stats["iterations"] == 2).all()


def test_zero_threshold_never_exits(tokens):
    m = _looped(HaltingConfig("convergence", threshold=0.0))
    m(tokens)
    assert m.loop_stats["executed_iters"] == 6


class HaltOddPositions(Halting):
    """Test criterion: positions with odd index halt after the first iteration."""

    def step(self, t, h_prev, h_new, active):
        mask = torch.zeros(h_new.shape[:-1], dtype=torch.bool, device=h_new.device)
        mask[:, 1::2] = True
        return mask


def test_per_token_exit_freezes_state_and_keeps_batch(tokens):
    register_halting("odd", HaltOddPositions)
    m = _looped(HaltingConfig("odd"), T=4)  # type: ignore[arg-type]
    m(tokens)
    it = m.loop_stats["iterations"]
    assert (it[:, 1::2] == 1).all() and (it[:, 0::2] == 4).all()
    assert m.loop_stats["executed_iters"] == 4


def test_frozen_tokens_match_one_iteration_states(tokens):
    """A token that halts at iteration 1 has exactly the 1-iteration state (causal attn => only
    earlier tokens matter; position 0 halts and has no predecessors)."""

    class HaltFirst(Halting):
        def step(self, t, h_prev, h_new, active):
            mask = torch.zeros(h_new.shape[:-1], dtype=torch.bool, device=h_new.device)
            mask[:, 0] = True
            return mask

    register_halting("first", HaltFirst)
    m = _looped(HaltingConfig("first"), T=4)  # type: ignore[arg-type]
    with torch.no_grad():
        a = m(tokens).logits[:, 0]
        b = m(tokens, num_iters=1).logits[:, 0]
    torch.testing.assert_close(a, b)


def test_kl_halting(tokens):
    m = _looped(HaltingConfig("kl", threshold=1e9))
    m(tokens)
    assert m.loop_stats["executed_iters"] == 1
    m2 = _looped(HaltingConfig("kl", threshold=-1.0))
    m2(tokens)
    assert m2.loop_stats["executed_iters"] == 6


def test_act_training_ponder_cost_and_gradients(tokens):
    m = _looped(HaltingConfig("act", threshold=0.01, act_init_bias=-1.0), injection="gated")
    m.train()
    out = m(tokens)
    ponder = m.loop_stats["ponder_cost"]
    assert ponder.shape == tokens.shape and (ponder >= 1).all()
    (out.logits.mean() + 0.01 * ponder.mean()).backward()
    assert m.loop.halting.head.proj.bias.grad is not None


def test_act_high_bias_halts_immediately(tokens):
    m = _looped(HaltingConfig("act", threshold=0.01, act_init_bias=10.0))
    with torch.no_grad():
        a = m(tokens).logits
        b = m(tokens, num_iters=1).logits
    assert m.loop_stats["executed_iters"] == 1
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("strategy", ["per_iteration", "shared"])
def test_early_exit_with_cache_and_generate(strategy, tokens):
    m = _looped(HaltingConfig("convergence", threshold=0.5), cache_strategy=strategy)
    out = m.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=5,
                     do_sample=False, pad_token_id=0)
    assert out.shape == (2, 17)
    # caches stay aligned even when decode steps exit early
    o = m(tokens, use_cache=True)
    c = o.cache if hasattr(o, "cache") else o.past_key_values
    assert len({l.keys.shape[-2] for l in c.layers}) == 1


def test_early_exit_fills_skipped_iteration_slots():
    m = _looped(HaltingConfig("convergence", threshold=1e9, min_iters=1), T=4)
    toks = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        o = m(toks, use_cache=True)
    c = o.cache if hasattr(o, "cache") else o.past_key_values
    assert m.loop_stats["executed_iters"] == 1
    assert len(c.layers) == 4 + 3 * 2
    assert all(l.keys.shape[-2] == 6 for l in c.layers)
    # skipped slots carry the K/V of the last executed iteration
    torch.testing.assert_close(c.layers[4].keys, c.layers[1].keys)

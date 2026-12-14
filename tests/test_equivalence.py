"""Milestone 1: discovery, partition, exact equivalence at max_iters=1."""
from __future__ import annotations

import pytest
import torch

from conftest import ALL_FAMILIES, make_model
from loopwise import LoopConfig, to_looped, resolve_architecture


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_discovery(family):
    m = make_model(family)
    spec = resolve_architecture(m)
    layers = m.get_submodule(spec.layers_path)
    assert len(layers) == 6
    assert spec.final_norm_path is not None
    m.get_submodule(spec.final_norm_path)


@pytest.mark.parametrize("family", ALL_FAMILIES)
@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("injection", ["gated", "linear", "none", "add"])
def test_identity_at_one_iteration(family, attn, injection, tokens):
    ref_model = make_model(family)
    ref_model.config._attn_implementation = attn
    mask = torch.ones_like(tokens)
    mask[0, :3] = 0  # left padding
    with torch.no_grad():
        ref = ref_model(tokens, attention_mask=mask).logits
    m = make_model(family)
    m.config._attn_implementation = attn
    looped = to_looped(m, LoopConfig(prelude=2, coda=1, max_iters=1, injection=injection))
    with torch.no_grad():
        out = looped(tokens, attention_mask=mask).logits
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_heuristic_discovery_without_registry(tokens):
    from loopwise import registry
    m = make_model("llama")
    m.config.model_type = "my_custom_arch"
    spec = resolve_architecture(m)
    assert spec.layers_path == "model.layers"
    assert spec.final_norm_path == "model.norm"


@pytest.mark.parametrize("core_init", ["subset", "lower", "stepwise", "average"])
def test_partition_shapes(core_init, tokens):
    m = make_model("llama")
    looped = to_looped(m, LoopConfig(prelude=1, coda=1, core_layers=2, core_init=core_init, max_iters=3))
    assert len(m.model.layers) == 4
    assert m.config.num_hidden_layers == 4
    out = looped(tokens).logits
    assert out.shape == (2, 12, 128)
    assert looped.loop_stats["executed_iters"] == 3


def test_average_init_is_mean():
    m = make_model("llama")
    w = [m.model.layers[i].mlp.up_proj.weight.detach().clone() for i in range(1, 5)]
    to_looped(m, LoopConfig(prelude=1, coda=1, core_layers=2, core_init="average"))
    torch.testing.assert_close(m.model.layers[1].layer.mlp.up_proj.weight, (w[0] + w[2]) / 2)
    torch.testing.assert_close(m.model.layers[2].layer.mlp.up_proj.weight, (w[1] + w[3]) / 2)


def test_bad_partition():
    with pytest.raises(ValueError):
        to_looped(make_model("llama"), LoopConfig(prelude=3, coda=3))
    with pytest.raises(ValueError):
        to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=5))


def test_positions_do_not_advance(tokens):
    """Replayed iterations get the very same position embeddings / mask objects."""
    m = make_model("llama")
    looped = to_looped(m, LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=3))
    seen = []
    layer = m.model.layers[1].layer
    h = layer.register_forward_pre_hook(lambda mod, a, kw: seen.append((kw["position_embeddings"], kw["attention_mask"])), with_kwargs=True)
    looped(tokens)
    h.remove()
    assert len(seen) == 3
    assert all(s[0] is seen[0][0] and s[1] is seen[0][1] for s in seen)


def test_sliding_window_types_preserved():
    m = make_model("gemma3_text")
    types = list(m.config.layer_types)
    to_looped(m, LoopConfig(prelude=2, coda=1, core_layers=2, core_start=1))
    assert m.config.layer_types == types[:2] + types[3:5] + types[5:]

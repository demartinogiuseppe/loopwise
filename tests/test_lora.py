"""Milestone 3: LoRA on the core (per-iteration / shared), SVD init, peft compatibility."""
from __future__ import annotations

import pytest
import torch

from conftest import make_model
from loopwise import LoopConfig, LoopLoraConfig, to_looped
from loopwise.modules import LoopLoRA


def test_zero_init_lora_is_noop(tokens):
    a = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=3))
    b = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=3,
                                               lora=LoopLoraConfig(r=4, mode="both")))
    b.loop.injection.load_state_dict(a.loop.injection.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(a(tokens).logits, b(tokens).logits)


def test_svd_init_recovers_original_model(tokens):
    """average-init core + full-rank per-iteration LoRA (SVD of the residuals) == original."""
    ref = make_model("llama")
    with torch.no_grad():
        target = ref(tokens).logits
    cfg = LoopConfig(prelude=1, coda=1, core_layers=2, core_init="average", max_iters=2,
                     lora=LoopLoraConfig(r=64, alpha=64, mode="per_iteration", init="svd"))
    looped = to_looped(make_model("llama"), cfg)
    with torch.no_grad():
        out = looped(tokens).logits
    torch.testing.assert_close(out, target, atol=1e-4, rtol=1e-3)
    # low rank: only approximate, but better than no LoRA at all
    cfg_low = LoopConfig(prelude=1, coda=1, core_layers=2, core_init="average", max_iters=2,
                         lora=LoopLoraConfig(r=4, mode="per_iteration", init="svd"))
    no_lora = LoopConfig(prelude=1, coda=1, core_layers=2, core_init="average", max_iters=2)
    with torch.no_grad():
        e_low = (to_looped(make_model("llama"), cfg_low)(tokens).logits - target).abs().mean()
        e_none = (to_looped(make_model("llama"), no_lora)(tokens).logits - target).abs().mean()
    assert e_low < e_none


def test_per_iteration_adapters_get_their_own_gradients(tokens):
    cfg = LoopConfig(prelude=1, coda=1, core_layers=1, max_iters=3,
                     lora=LoopLoraConfig(r=2, mode="per_iteration", target_modules=["q_proj"]))
    looped = to_looped(make_model("llama"), cfg)
    looped.freeze_base()
    lora = [m for m in looped.modules() if isinstance(m, LoopLoRA)]
    assert len(lora) == 1
    with torch.no_grad():  # make B non-zero so A gets gradient too
        for b in lora[0].iter_B:
            b.normal_(std=0.1)
    looped(tokens, num_iters=2).logits.sum().backward()
    grads = [b.grad for b in lora[0].iter_B]
    assert grads[0] is not None and grads[0].abs().sum() > 0
    assert grads[1] is not None and grads[1].abs().sum() > 0
    assert grads[2] is None or grads[2].abs().sum() == 0  # iteration 3 never ran


def test_trainable_parameter_count():
    cfg = LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=2, lora=LoopLoraConfig(r=4))
    looped = to_looped(make_model("llama"), cfg)
    looped.freeze_base()
    names = [n for n, p in looped.named_parameters() if p.requires_grad]
    assert names and all(("iter_" in n) or ("loop." in n) for n in names)


def test_peft_on_top_of_loopified_model(tokens):
    peft = pytest.importorskip("peft")
    looped = to_looped(make_model("llama"), LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=2))
    pm = peft.get_peft_model(looped.base_model, peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
    out = looped(tokens).logits
    assert torch.isfinite(out).all()
    n_lora = sum(1 for n, _ in pm.named_parameters() if "lora_A" in n)
    assert n_lora == 2 * 4  # 4 remaining layers x (q, v)


def test_gpt2_conv1d_lora(tokens):
    cfg = LoopConfig(prelude=1, coda=1, core_layers=2, max_iters=2, lora=LoopLoraConfig(r=4, init="svd"))
    looped = to_looped(make_model("gpt2"), cfg)
    assert any(isinstance(m, LoopLoRA) and m.transposed for m in looped.modules())
    assert torch.isfinite(looped(tokens).logits).all()

from __future__ import annotations

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

VOCAB = 128
COMMON = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)

FAMILY_CONFIGS: dict[str, dict] = {
    "llama": dict(COMMON),
    "qwen2": dict(COMMON),
    "qwen3": dict(COMMON, head_dim=8),
    "mistral": dict(COMMON, sliding_window=4),
    "gemma": dict(COMMON, head_dim=8),
    "gemma2": dict(COMMON, head_dim=8, sliding_window=4, attn_logit_softcapping=None),
    "gemma3_text": dict(COMMON, head_dim=8, sliding_window=4, sliding_window_pattern=2),
    "phi3": dict(COMMON),
    "phi": dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                num_attention_heads=4, max_position_embeddings=128),
    "gpt2": dict(vocab_size=VOCAB, n_embd=32, n_layer=6, n_head=4, n_positions=128),
    "gpt_neox": dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                     num_attention_heads=4, max_position_embeddings=128),
}
CORE_FAMILIES = ["llama", "qwen2"]
ALL_FAMILIES = list(FAMILY_CONFIGS)


def make_model(family: str, seed: int = 0, **extra) -> torch.nn.Module:
    torch.manual_seed(seed)
    kw = dict(FAMILY_CONFIGS[family])
    kw.update(pad_token_id=0, bos_token_id=1, eos_token_id=2)
    kw.update(extra)
    cfg = AutoConfig.for_model(family, **kw)
    cfg._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    model.eval()
    return model


@pytest.fixture
def tokens() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, VOCAB, (2, 12), generator=g)

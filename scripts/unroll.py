#!/usr/bin/env python
"""Export a trained looped model as a standard Hugging Face model with the loop unrolled.

Every iteration of the core becomes its own copy of the core layers, with that iteration's
LoRA merged into the weights. The output folder loads with ``transformers`` alone
(``AutoModelForCausalLM.from_pretrained``) and is a normal checkpoint of the base family, so
it can later be converted to GGUF (llama.cpp ``convert_hf_to_gguf.py``) for LM Studio.

The unrolled model is BIGGER on disk than the looped one (the core is stored once per
iteration). If the loop was trained with a gated/linear/add input injection, that term cannot
be expressed by standard layers: pass ``--injection drop`` to export without it, and look at the
comparison this script prints (KL, top-1 agreement, perplexity looped vs unrolled).

Example (Qwen2.5-0.5B P8C10 K2x3 adapter):
    python scripts/unroll.py --model Qwen/Qwen2.5-0.5B --checkpoint runs/qwen-loop-p8c10-long \
        --injection drop --out exports/qwen-p8c10-unrolled --eval-tokens 100000

``--smoke`` uses a tiny random model (CPU, no download).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loopwise import LoopConfig, LoopedModel, LoopLoraConfig, to_looped  # noqa: E402
from loopwise.unroll import _no_halting, compare, save_unrolled  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="base model (HF id or folder)")
    p.add_argument("--checkpoint", default=None, help="folder written by uptrain.py (loop_config.json + adapter)")
    p.add_argument("--num-iters", type=int, default=None, help="iterations to unroll (default: max_iters of the run)")
    p.add_argument("--injection", default="error", choices=["error", "drop"],
                   help="what to do if the input injection is not the identity (drop = approximate export)")
    p.add_argument("--dtype", default="bfloat16", help="dtype of the saved weights (merging is done in float32)")
    p.add_argument("--out", required=True)
    p.add_argument("--eval-tokens", type=int, default=0,
                   help="compare looped vs unrolled on this many WikiText-2 test tokens (0: a short check only)")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if args.smoke:
        torch.manual_seed(0)
        cfg = AutoConfig.for_model("qwen2", vocab_size=256, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=1024, tie_word_embeddings=True)
        base = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        # gated injection "trained" away from zero only with --injection drop (approximate export);
        # by default the smoke run checks the exact export (injection none)
        inj = "gated" if args.injection == "drop" else "none"
        looped = to_looped(base, LoopConfig(prelude=2, coda=2, core_layers=2, core_init="average", max_iters=3,
                                          injection=inj, lora=LoopLoraConfig(r=8, init="svd")))
        if inj == "gated":
            with torch.no_grad():  # pretend it was trained
                looped.loop.injection.gate.normal_(0, 0.05)
        return looped, None
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(args.model)
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required (folder written by scripts/uptrain.py)")
    looped = LoopedModel.from_pretrained(args.checkpoint, base_model=base)
    return looped, tok


def eval_ids(args, tok) -> torch.Tensor:
    if args.smoke or args.eval_tokens <= 0:
        g = torch.Generator().manual_seed(0)
        vocab = 256 if args.smoke else tok.vocab_size
        return torch.randint(0, vocab, (1, min(args.seq_len, 256)), generator=g)
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[:, : args.eval_tokens]


@torch.no_grad()
def windowed(looped, unrolled, ids, seq_len, T) -> dict[str, float]:
    """Same protocol as evaluate.py (non-overlapping windows), token-weighted averages."""
    tot = {"nll_l": 0.0, "nll_u": 0.0, "kl": 0.0, "agree": 0.0, "n": 0}
    for s in range(0, ids.shape[1] - 1, seq_len):
        chunk = ids[:, s: s + seq_len]
        if chunk.shape[1] < 2:
            break
        r = compare(looped, unrolled, chunk, T)
        n = chunk.shape[1] - 1
        tot["nll_l"] += math.log(r["ppl_looped"]) * n
        tot["nll_u"] += math.log(r["ppl_unrolled"]) * n
        tot["kl"] += r["kl_mean"] * n
        tot["agree"] += r["top1_agreement"] * n
        tot["n"] += n
    n = max(tot["n"], 1)
    return {"tokens": tot["n"], "ppl_looped": math.exp(tot["nll_l"] / n), "ppl_unrolled": math.exp(tot["nll_u"] / n),
            "kl_mean": tot["kl"] / n, "top1_agreement": tot["agree"] / n}


def main() -> None:
    args = parse()
    looped, tok = load(args)
    looped.eval()
    dtype = torch.float32 if args.smoke else getattr(torch, args.dtype)
    info = save_unrolled(looped, args.out, args.num_iters, args.injection, tok, dtype=dtype)
    T = info["num_iters"]
    print(f"saved unrolled model ({info['sizes']['unrolled_layers']} layers, {T} iterations) to {args.out}")
    for n in info["notes"]:
        print("  -", n)
    s = info["sizes"]
    print(f"  params: looped {s['looped_params'] / 1e6:.1f}M -> unrolled {s['unrolled_params'] / 1e6:.1f}M")

    # reload the saved folder with plain transformers and compare it with the looped model
    from transformers import AutoModelForCausalLM

    del info
    dev = device()
    plain = AutoModelForCausalLM.from_pretrained(args.out, dtype=dtype).to(dev).eval()
    looped.to(dev)
    ids = eval_ids(args, tok)
    with _no_halting(looped):
        res = windowed(looped, plain, ids, args.seq_len, T)
    print(f"check on {res['tokens']} tokens ({'WikiText-2 test' if args.eval_tokens > 0 and not args.smoke else 'random'}): "
          f"ppl looped {res['ppl_looped']:.3f} | unrolled {res['ppl_unrolled']:.3f} | "
          f"KL {res['kl_mean']:.4g} | top-1 agreement {100 * res['top1_agreement']:.2f}%")
    path = os.path.join(args.out, "loopwise_unroll.json")
    with open(path) as f:
        full = json.load(f)
    full["check"] = dict(res, dtype=str(dtype).replace("torch.", ""))
    with open(path, "w") as f:
        json.dump(full, f, indent=2)
    size = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out) if f.endswith(".safetensors"))
    print(f"  weights on disk: {size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Compare starting configurations *before* training (WikiText-2 perplexity).

A less destructive starting point usually trains faster and further. Each entry is
``name:core_layers:core_init:max_iters:lora_r`` (prelude/coda from --prelude/--coda).

    python scripts/sweep_init.py --model Qwen/Qwen2.5-0.5B --fp16 \
        --configs "avg4x4:4:average:4:64,avg8x2:8:average:2:64,step8x2:8:stepwise:2:64,sub8x2:8:subset:2:64"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loopwise import LoopConfig, LoopLoraConfig, to_looped  # noqa: E402


@torch.no_grad()
def ppl(model, ids, seq_len, dev):
    nll, n = 0.0, 0
    for s in range(0, ids.shape[1] - 1, seq_len):
        x = ids[:, s:s + seq_len].to(dev)
        if x.shape[1] < 2:
            break
        logits = model(x, use_cache=False).logits.float()
        nll += float(torch.nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum"))
        n += x.shape[1] - 1
    return math.exp(nll / n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--prelude", type=int, default=4)
    p.add_argument("--coda", type=int, default=4)
    p.add_argument("--configs", default="avg4x4:4:average:4:64,avg8x2:8:average:2:64,step8x2:8:stepwise:2:64,"
                                        "sub8x2:8:subset:2:64,avg8x2_nolora:8:average:2:0")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--max-eval-tokens", type=int, default=50_000)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--out", default="results/sweep_init.json")
    args = p.parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if args.fp16 else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(args.model)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, : args.max_eval_tokens]
    results = {}
    for spec in args.configs.split(","):
        name, k, init, t, r = spec.split(":")
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)  # SVD init in fp32
        cfg = LoopConfig(prelude=args.prelude, coda=args.coda, core_layers=int(k), core_init=init,
                         max_iters=int(t),
                         lora=LoopLoraConfig(r=int(r), alpha=2 * int(r), init="svd") if int(r) > 0 else None)
        m = to_looped(base, cfg).to(dev, dtype).eval()
        n_params = sum(p.numel() for p in m.parameters())
        results[name] = {"ppl": ppl(m, ids, args.seq_len, dev), "params_M": n_params / 1e6, **vars(cfg) | {"lora": r}}
        print(name, json.dumps({k: results[name][k] for k in ("ppl", "params_M")}), flush=True)
        del m, base
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    main()

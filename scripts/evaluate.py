#!/usr/bin/env python
"""Benchmark a looped model against its baselines.

Models compared (``--variants``):
  * ``original``  - the unmodified HF model;
  * ``reduced``   - same prelude/core/coda partition, 1 iteration, no LoRA (non-looped model
                    with the same number of parameters as the looped one);
  * ``looped``    - a checkpoint saved by ``scripts/uptrain.py`` (``--checkpoint``), or the
                    untrained loopified model if no checkpoint is given.

Metrics: WikiText-2 perplexity as a function of test-time iterations, latency and peak memory
per generated token, distribution of iterations per token (with halting), and optionally
lm-eval-harness tasks (``--lm-eval arc_easy,hellaswag,gsm8k,mmlu``).

Example:
    python scripts/evaluate.py --model Qwen/Qwen2.5-0.5B --checkpoint runs/qwen-loop \
        --iters 1,2,4,8 --lm-eval arc_easy,arc_challenge,hellaswag --lm-eval-limit 500 --out results/qwen

``--smoke`` uses a tiny random model and random tokens (CPU, no download).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loopwise import HaltingConfig, LoopConfig, LoopedModel, to_looped  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--variants", default="original,reduced,looped")
    p.add_argument("--prelude", type=int, default=4)
    p.add_argument("--coda", type=int, default=4)
    p.add_argument("--core-layers", type=int, default=4)
    p.add_argument("--core-init", default="average")
    p.add_argument("--iters", default="1,2,4,8")
    p.add_argument("--halting", default=None, choices=[None, "convergence", "kl", "act"])
    p.add_argument("--halting-threshold", type=float, default=1e-2)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--max-eval-tokens", type=int, default=300_000)
    p.add_argument("--gen-tokens", type=int, default=128)
    p.add_argument("--lm-eval", default="")
    p.add_argument("--lm-eval-limit", type=int, default=None)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out", default="results/eval")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ data
def wikitext_ids(args, tokenizer) -> torch.Tensor:
    if args.smoke:
        g = torch.Generator().manual_seed(0)
        return torch.randint(0, 256, (1, 4 * args.seq_len), generator=g)
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n\n".join(ds["text"]), return_tensors="pt").input_ids
    return ids[:, : args.max_eval_tokens]


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, seq_len: int, num_iters: int | None) -> tuple[float, dict]:
    """Non-overlapping windows of seq_len (same protocol for every variant)."""
    nll, count = 0.0, 0
    iters_hist: dict[int, int] = {}
    for s in range(0, ids.shape[1] - 1, seq_len):
        chunk = ids[:, s: s + seq_len].to(device())
        if chunk.shape[1] < 2:
            break
        kw = {"num_iters": num_iters} if isinstance(model, LoopedModel) else {}
        logits = model(chunk, use_cache=False, **kw).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], chunk[0, 1:], reduction="sum")
        nll += float(loss)
        count += chunk.shape[1] - 1
        if isinstance(model, LoopedModel) and "iterations" in model.loop_stats:
            vals, cnts = model.loop_stats["iterations"].flatten().unique(return_counts=True)
            for v, c in zip(vals.tolist(), cnts.tolist()):
                iters_hist[v] = iters_hist.get(v, 0) + c
    return math.exp(nll / max(count, 1)), iters_hist


@torch.no_grad()
def latency(model, prompt: torch.Tensor, n_new: int, num_iters: int | None) -> dict[str, float]:
    dev = device()
    prompt = prompt.to(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    kw: dict[str, Any] = dict(max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False,
                              attention_mask=torch.ones_like(prompt), pad_token_id=0)
    if isinstance(model, LoopedModel):
        kw["num_iters"] = num_iters
    model.generate(prompt, max_new_tokens=2, do_sample=False, attention_mask=torch.ones_like(prompt), pad_token_id=0)
    t0 = time.perf_counter()
    model.generate(prompt, **kw)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    out = {"ms_per_token": 1000 * dt / n_new}
    if dev.type == "cuda":
        out["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    return out


def lm_eval_scores(model, tokenizer, tasks: list[str], limit: int | None, num_iters: int | None) -> dict:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    base = model.base_model if isinstance(model, LoopedModel) else model
    lm = HFLM(pretrained=base, tokenizer=tokenizer, batch_size=8)
    ctx = model.iterations(num_iters) if isinstance(model, LoopedModel) else _null()
    with ctx:
        res = lm_eval.simple_evaluate(model=lm, tasks=tasks, limit=limit)
    return {t: {k: v for k, v in r.items() if isinstance(v, (int, float))} for t, r in res["results"].items()}


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ------------------------------------------------------------------ models
def load_base(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, args.dtype) if not args.smoke else torch.float32
    if args.smoke:
        cfg = AutoConfig.for_model("llama", vocab_size=256, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2)
        torch.manual_seed(0)
        m = AutoModelForCausalLM.from_config(cfg)
        return m, None
    return AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype), AutoTokenizer.from_pretrained(args.model)


def build_variant(name: str, args):
    base, tok = load_base(args)
    if name == "original":
        return base.to(device()).eval(), tok
    halting = HaltingConfig(args.halting, threshold=args.halting_threshold) if args.halting else None
    if name == "reduced":
        cfg = LoopConfig(prelude=args.prelude, coda=args.coda, core_layers=args.core_layers,
                         core_init=args.core_init, max_iters=1)
        return to_looped(base, cfg).to(device()).eval(), tok
    if name == "looped":
        if args.checkpoint:
            m = LoopedModel.from_pretrained(args.checkpoint, base_model=base)
        else:
            m = to_looped(base, LoopConfig(prelude=args.prelude, coda=args.coda, core_layers=args.core_layers,
                                         core_init=args.core_init, max_iters=max(int(i) for i in args.iters.split(","))))
        if halting is not None:
            from loopwise.halting import build_halting
            from loopwise.core import make_readout
            spec = m.spec
            norm = m.base_model.get_submodule(spec.final_norm_path) if spec.final_norm_path else None
            m.loop_config.halting = halting
            m.loop.cfg.halting = halting
            h = build_halting(halting, m.base_model.config.get_text_config().hidden_size,
                              make_readout(norm, m.base_model.get_output_embeddings()))
            if m.loop.halting is not None and type(m.loop.halting) is type(h):
                m.loop.halting.cfg = halting  # keep trained head weights, new threshold
            else:
                m.loop.halting = h.to(device())
        return m.to(device()).eval(), tok
    raise ValueError(name)


def main() -> None:
    args = parse()
    if args.smoke:
        args.prelude, args.coda, args.core_layers = 2, 2, 2
        args.seq_len, args.gen_tokens = 64, 8
    os.makedirs(args.out, exist_ok=True)
    results: dict[str, Any] = {"args": vars(args), "device": str(device()), "variants": {}}
    iters = [int(i) for i in args.iters.split(",")]
    ids = None
    for name in args.variants.split(","):
        model, tok = build_variant(name, args)
        if ids is None:
            ids = wikitext_ids(args, tok)
        n_params = sum(p.numel() for p in model.parameters())
        r: dict[str, Any] = {"params": n_params, "by_iters": {}}
        grid = iters if name == "looped" else [None]
        prompt = ids[:, :64]
        for n in grid:
            ppl, hist = perplexity(model, ids, args.seq_len, n)
            entry: dict[str, Any] = {"ppl": ppl, **latency(model, prompt, args.gen_tokens, n)}
            if hist:
                total = sum(hist.values())
                entry["iters_hist"] = {k: v / total for k, v in sorted(hist.items())}
                entry["mean_iters"] = sum(k * v for k, v in hist.items()) / total
            if args.lm_eval:
                entry["lm_eval"] = lm_eval_scores(model, tok, args.lm_eval.split(","), args.lm_eval_limit, n)
            r["by_iters"][str(n) if n else "-"] = entry
            print(name, n, json.dumps(entry), flush=True)
        results["variants"][name] = r
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    lines = ["| variant | iters | params | ppl | ms/token | peak GB | mean iters |", "|---|---|---|---|---|---|---|"]
    for name, r in results["variants"].items():
        for n, e in r["by_iters"].items():
            lines.append(f"| {name} | {n} | {r['params'] / 1e6:.1f}M | {e['ppl']:.2f} | {e['ms_per_token']:.1f} | "
                         f"{e.get('peak_mem_gb', float('nan')):.2f} | {e.get('mean_iters', float('nan')):.2f} |")
    table = "\n".join(lines)
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()

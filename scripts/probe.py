#!/usr/bin/env python
"""Is looping this model worth it? Estimate it in minutes, without training.

    python scripts/probe.py --model Qwen/Qwen2.5-0.5B --fp16 --out results/probe_qwen05
    python scripts/probe.py --smoke            # tiny random model, CPU, no download

Measures layer redundancy (angular distance, update similarity, weight dispersion),
tolerance to skipping/repeating each layer with frozen weights, ranks every partition
(prelude, coda, core K x T iterations), loopifies the best ones without training and
reports perplexity, parameter saving, cost and a verdict (worth it / worth trying /
not worth it) from the calibration points in loopwise/probe_calibration.json.
Writes probe.json and probe.md in --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loopwise.probe import DEFAULT_CALIBRATION, ProbeConfig, probe, report_markdown  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--iters", default="2,3,4", help="iteration counts T to consider")
    p.add_argument("--min-prelude", type=int, default=1)
    p.add_argument("--min-coda", type=int, default=1)
    p.add_argument("--min-saving", type=float, default=0.10)
    p.add_argument("--top-k", type=int, default=2, help="candidates loopified per T")
    p.add_argument("--core-init", default="average", choices=["average", "subset", "stepwise"])
    p.add_argument("--lora-r", type=int, default=0, help=">0: SVD-initialised per-iteration LoRA (slower)")
    p.add_argument("--extra", default="", help="always evaluate these, e.g. '4:4:4:4,4:4:8:2' (P:C:K:T)")
    p.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    p.add_argument("--good-ratio", type=float, default=1.3)
    p.add_argument("--maybe-ratio", type=float, default=2.0)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=16_384, help="calibration tokens (WikiText-2 test)")
    p.add_argument("--text-file", default=None, help="use this text instead of WikiText-2")
    p.add_argument("--fp16", action="store_true", help="fp16 instead of bf16 (Turing GPUs, T4)")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--out", default="results/probe")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles/redirects default to cp1252 (no "Δ", "×")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if (a.fp32 or a.smoke or dev.type == "cpu") else (torch.float16 if a.fp16 else torch.bfloat16)
    if a.smoke:
        torch.manual_seed(0)
        cfg = AutoConfig.for_model("llama", vocab_size=256, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2)
        model = AutoModelForCausalLM.from_config(cfg)
        ids = torch.randint(0, 256, (1, 1024), generator=torch.Generator().manual_seed(0))
        a.seq_len = 128
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
        if a.text_file:
            with open(a.text_file, encoding="utf-8") as f:
                text = f.read()
        else:
            from datasets import load_dataset
            text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
        ids = tok(text, return_tensors="pt").input_ids[:, : a.max_tokens]
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
    model = model.to(dev, dtype).eval()

    extra = [tuple(int(v) for v in s.split(":")) for s in a.extra.split(",") if s]
    cfg = ProbeConfig(iters=tuple(int(t) for t in a.iters.split(",")), min_prelude=a.min_prelude,
                      min_coda=a.min_coda, min_saving=a.min_saving, top_k_per_iter=a.top_k,
                      core_init=a.core_init, lora_r=a.lora_r, extra_configs=extra,
                      good_ratio=a.good_ratio, maybe_ratio=a.maybe_ratio, calibration=a.calibration)
    res = probe(model, ids, cfg, seq_len=a.seq_len)
    res["model"] = "smoke" if a.smoke else a.model
    res["device"] = str(dev)
    if dev.type == "cuda":
        res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "probe.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    md = report_markdown(res, res["model"])
    with open(os.path.join(a.out, "probe.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md.split("## Layer")[0])


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Train + evaluate a looped model on a free Kaggle GPU, as a background ("Save & Run All") run.

Kaggle keeps only what is in /kaggle/working when the run ends normally, and kills a run after
12 hours. So this script:
  * writes everything (checkpoints, logs, adapter, results) to /kaggle/working/<run-name>/;
  * resumes from a ckpt.pt found in --resume-from (e.g. the output of a previous version of the
    notebook, added as input) or already in the run directory;
  * stops training on its own after --max-hours (the last checkpoint is kept) and always exits
    normally, so the version's output is saved and the next version can continue.

Defaults = the Qwen2.5-3B run started on Colab (P14 C12, core 2 x5, trajectory KD, fp16).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="qwen3b-p14c12-2x5")
    p.add_argument("--out-root", default="/kaggle/working")
    p.add_argument("--resume-from", default=None, help="directory (or ckpt.pt) of a previous run to continue")
    p.add_argument("--max-hours", type=float, default=10.5, help="stop training after this long (Kaggle limit: 12 h)")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B")
    p.add_argument("--prelude", type=int, default=14)
    p.add_argument("--coda", type=int, default=12)
    p.add_argument("--core-layers", type=int, default=2)
    p.add_argument("--core-init", default="average")
    p.add_argument("--max-iters", type=int, default=5)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", default="2e-4")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--extra", default="--hidden-kd trajectory --bptt-k 2 --kd-weight 1 --lm-weight 0.1")
    p.add_argument("--eval-iters", default="1,3,5")
    p.add_argument("--eval-variants", default="original,looped")
    p.add_argument("--eval-tokens", type=int, default=100000)
    p.add_argument("--smoke", action="store_true", help="tiny CPU test")
    return p.parse_args()


def run(cmd, log_path, timeout_s=None) -> str:
    """Run cmd, stream output to stdout and to log_path. Returns 'ok', 'timeout' or 'error'."""
    print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", PYTHONUTF8="1")
    start = time.time()
    with open(log_path, "a") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=REPO,
                             start_new_session=True)
        assert p.stdout is not None
        os.set_blocking(p.stdout.fileno(), True)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            if timeout_s is not None and time.time() - start > timeout_s:
                print(f"\n>>> time budget reached ({timeout_s / 3600:.1f} h): stopping, the last checkpoint is kept",
                      flush=True)
                os.killpg(p.pid, signal.SIGTERM)
                p.wait()
                return "timeout"
        return "ok" if p.wait() == 0 else "error"


def main():
    a = parse()
    run_dir = os.path.join(a.out_root, a.run_name)
    os.makedirs(run_dir, exist_ok=True)
    status = {"run_dir": run_dir, "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    ckpt = os.path.join(run_dir, "ckpt.pt")
    if a.resume_from is None and os.path.isdir("/kaggle/input"):
        found = [dp for dp, _, fs in os.walk("/kaggle/input") if "ckpt.pt" in fs and a.run_name in dp]
        a.resume_from = found[0] if found else None
    if a.resume_from and not os.path.exists(ckpt):
        src = a.resume_from
        if os.path.isdir(src):  # previous version output: <input>/<run-name>/... or files at the top
            cands = [os.path.join(dp, "ckpt.pt") for dp, _, fs in os.walk(src) if "ckpt.pt" in fs]
            src = cands[0] if cands else None
        if src and os.path.exists(src):
            shutil.copy(src, ckpt)
            print("continuing from", src, flush=True)
            prev = os.path.dirname(src)
            for f in ("train_log.jsonl", "train.log"):
                if os.path.exists(os.path.join(prev, f)) and not os.path.exists(os.path.join(run_dir, f)):
                    shutil.copy(os.path.join(prev, f), os.path.join(run_dir, f))
        else:
            print("no ckpt.pt in", a.resume_from, "- starting from scratch", flush=True)

    py = sys.executable
    fp = [] if a.smoke else ["--fp16"]
    smoke = ["--smoke"] if a.smoke else []
    adapter = any(os.path.exists(os.path.join(run_dir, f)) for f in ("loop_adapter.safetensors", "loop_model.safetensors"))
    if adapter:
        status["train"] = "already done"
    else:
        train = [py, "scripts/uptrain.py", "--model", a.model, "--prelude", str(a.prelude), "--coda", str(a.coda),
                 "--core-layers", str(a.core_layers), "--core-init", a.core_init, "--max-iters", str(a.max_iters),
                 "--lora-r", str(a.lora_r), "--lora-init", "svd",
                 "--dataset", "Salesforce/wikitext", "--dataset-config", "wikitext-103-raw-v1",
                 "--seq-len", str(a.seq_len), "--batch-size", str(a.batch_size), "--grad-accum", str(a.grad_accum),
                 "--steps", str(a.steps), "--lr", a.lr, "--grad-ckpt", *fp, "--log-every", "10",
                 "--save-every", str(a.save_every), "--resume", "--output", run_dir, *shlex.split(a.extra), *smoke]
        status["train"] = run(train, os.path.join(run_dir, "train.log"), timeout_s=a.max_hours * 3600)
    adapter = any(os.path.exists(os.path.join(run_dir, f)) for f in ("loop_adapter.safetensors", "loop_model.safetensors"))
    res_dir = os.path.join(run_dir, "results")
    if adapter and not os.path.exists(os.path.join(res_dir, "results.json")):
        ev = [py, "scripts/evaluate.py", "--model", a.model, "--checkpoint", run_dir, "--variants", a.eval_variants,
              "--prelude", str(a.prelude), "--coda", str(a.coda), "--core-layers", str(a.core_layers),
              "--core-init", a.core_init, "--iters", a.eval_iters, "--seq-len", str(a.seq_len),
              "--max-eval-tokens", str(a.eval_tokens), "--gen-tokens", "64",
              "--dtype", "float32" if a.smoke else "float16", "--out", res_dir, *smoke]
        status["eval"] = run(ev, os.path.join(run_dir, "eval.log"))
    if os.path.exists(os.path.join(res_dir, "results.md")):
        print(open(os.path.join(res_dir, "results.md")).read())
    log = os.path.join(run_dir, "train_log.jsonl")
    if os.path.exists(log):
        rows = [json.loads(l) for l in open(log) if l.strip()]
        if rows:
            status["last_step"] = rows[-1].get("step")
            status["last_log"] = rows[-1]
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(run_dir, "status.json"), "w") as f:
        json.dump(status, f, indent=2)
    print(json.dumps(status, indent=2))
    # always exit 0: Kaggle then saves /kaggle/working and the next version can resume from it


if __name__ == "__main__":
    main()

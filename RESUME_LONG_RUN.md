# Long run — paused (Qwen2.5-0.5B, avg8x2 + hidden-KD trajectory)

Paused on request on 2026-12-08 at 21:17 (Italian time), on the Windows PC (RTX 2070 SUPER, 8 GB).

## State

| | |
|---|---|
| Steps done | 3000 of 5000. The checkpoint is at step 3000; the log reached step 3020, and steps 3000–3020 are lost and will be redone. |
| Checkpoint | `runs/qwen-loop-long/ckpt.pt` (301 MB). Holds the trainable params, optimizer, LR scheduler, fp16 scaler, next step and RNG states. I checked that it loads. |
| Logs | `runs/qwen-loop-long/train_log.jsonl`, `stdout.log` + `stderr.log` (steps 0–2480), `stdout2.log` + `stderr2.log` (steps 2400–3020) |
| Warm start | `runs/qwen-loop-v2` (the 1000-step v2 adapter). It is needed on resume too, because `--init-from` runs before the checkpoint is loaded. |
| Code | branch `combined`. The training code is unchanged since commit `a0caea2`. |
| Env | `.venv` (Python 3.13, torch 2.11+cu128, transformers 5.27). The working folder on the PC is `<repo>`. |
| LR at pause | 1.265e-4 (warmup 100, then sqrt decay to 0 at step 5000) |
| Recent loss | Mean of the last 200 steps: KD 0.516, CE 3.133, hidden 0.407. The 500 steps before: KD 0.515, CE 3.160, hidden 0.398. KD has flattened. |
| Speed | 7.1 s/step while the PC was idle and 12.4 s/step after the 19:05 resume. 2000 steps remain, which is about 4–7 h. |

`runs/` is gitignored, so the checkpoint, logs and adapters exist only on the PC.

## Resume (PowerShell, from the repo folder)

```powershell
cd <repo>
git checkout combined
$env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
.\.venv\Scripts\python.exe scripts/uptrain.py --model Qwen/Qwen2.5-0.5B --prelude 4 --coda 4 --core-layers 8 --core-init average --max-iters 2 --lora-r 64 --lora-init svd --seq-len 512 --batch-size 2 --grad-accum 16 --steps 5000 --lr 2e-4 --warmup 100 --kd-weight 1 --lm-weight 0.1 --hidden-kd trajectory --hidden-weight 1.0 --log-every 10 --bptt-k 2 --fp16 --grad-ckpt --init-from runs/qwen-loop-v2 --skip-batches 16000 --save-every 200 --resume --output runs/qwen-loop-long > runs/qwen-loop-long/stdout3.log 2> runs/qwen-loop-long/stderr3.log
```

Before training restarts, it fast-forwards the wikitext-103 stream past 16000 + 3000×16 = 64,000 micro-batches. That means tokenizing them again and takes a few minutes. The log line `resumed from ... at step 3000` confirms the resume. Keep the PC awake while it runs, for example with `powercfg /change standby-timeout-ac 0`.

## What remains

1. Finish training to step 5000. It ends with `saved to runs/qwen-loop-long`, which writes `loop_adapter.safetensors`.
2. Evaluate exactly like v2. The settings are WikiText-2 test, 100k tokens, seq 512, bf16.

```bash
E="--model Qwen/Qwen2.5-0.5B --checkpoint runs/qwen-loop-long --prelude 4 --coda 4 --core-layers 8 --core-init average --iters 1,2,4,8 --seq-len 512 --max-eval-tokens 100000 --gen-tokens 64"
.venv/Scripts/python scripts/evaluate.py $E --variants looped --out results/qwen_long
.venv/Scripts/python scripts/evaluate.py $E --variants looped --halting kl --halting-threshold 1e-2 --out results/qwen_long_kl1e-2
.venv/Scripts/python scripts/evaluate.py $E --variants looped --halting kl --halting-threshold 5e-2 --out results/qwen_long_kl5e-2
```

With `--iters 1,2,4,8` and halting enabled, the iteration count acts as the cap, so caps 4 and 8 are the iters=4 and iters=8 rows.

3. Compare against these baselines, all measured with the same settings:

| model | best ppl |
|---|---|
| original | 16.94 |
| reference (avg4x4, 1000 steps) | 34.80 at 4 iterations |
| v2 (avg8x2 + hidden-KD, 1000 steps) | 25.32 at 2 iterations |

The tables are in `results/qwen_trained*`, `results/qwen_v2*` and `results/qwen_untrained`.

4. Report whether the loss was still falling over the last 1000 steps, using `train_log.jsonl`. Then commit `results/qwen_long*/results.{md,json}` on `combined` with `git add -f`, because `results/` is gitignored.

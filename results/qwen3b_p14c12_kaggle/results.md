# Qwen2.5-3B, P14 C12 K2×5 (Kaggle T4, free tier)

Trained 2026-12-14 on a Kaggle T4 (16 GB) with `notebooks/kaggle_train.py` (defaults): 1000 steps, batch 2 × 16
accumulation × 512 tokens, LoRA r=64 per iteration (svd init), core average, max 5 iterations, trajectory hidden
KD, kd 1 / lm 0.1, bptt-k 2, fp16, grad checkpointing, `--loss-chunk 256`, shared teacher.
Peak training memory 8.17 GB, about 35.8 s/step, about 10 h including evaluation. Trainable parameters 41.65M.
Adapter and logs are in the Kaggle notebook output (`/kaggle/working/qwen3b-p14c12-2x5/`), not in this repository.

WikiText-2 test, 100k tokens, seq 512, fp16, same GPU:

| variant | iters | params | ppl | ms/token | peak GB | mean iters |
|---|---|---|---|---|---|---|
| original | - | 3085.9M | 10.44 | 51.6 | 5.87 | nan |
| looped | 1 | 2511.0M | 13.27 | 43.4 | 4.78 | 1.00 |
| looped | 3 | 2511.0M | 12.63 | 53.3 | 4.78 | 3.00 |
| looped | 5 | 2511.0M | 12.47 | 63.1 | 4.78 | 5.00 |

Probe prediction before training (results/probe_qwen3b_aggr): ×1.08; measured ×1.19 at 5 iterations.

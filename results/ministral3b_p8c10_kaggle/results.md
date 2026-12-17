# Ministral 3 3B Base, P8 C10 K2×4 (Kaggle T4, free tier)

A check of the probe on a family it was not calibrated on. The prediction was made before training
(`results/probe_ministral3b_aggr`, written into the notebook): ×1.30, indicative range ×1.19–×1.43.
**Measured ×1.20 at 4 iterations: inside the range, at its low edge (the probe was pessimistic by about 8%).**

Model: `mistralai/Ministral-3-3B-Base-2512` (Apache 2.0) at revision `6f9c4b1`, text part only: the 236
`language_model.*` tensors loaded as `Ministral3ForCausalLM`, vision tower dropped, weights unchanged. Tokenizer:
Mistral's Tekken (131k vocabulary); the transformers warning about its regex is harmless here (the tokens of
WikiText-2 are identical with `fix_mistral_regex=True`).

Trained 2026-12-16/17 with `notebooks/loopwise_kaggle_ministral3b.ipynb` (loopwise at 84b4577, `kaggle_train.py`
defaults except `--max-iters 4`): 1000 steps, batch 2 × 16 accumulation × 512 tokens, LoRA r=64 per iteration (svd
init), core average, trajectory hidden KD, kd 1 / lm 0.1, bptt-k 2, fp16, grad checkpointing, shared teacher.
Peak training memory 9.33 GB, about 37.5 s/step (10.4 h; it finished 2 minutes before the notebook's 10.5 h
stop). Trainable parameters 49.3M. Adapter and logs are in the Kaggle notebook output, not in this repository.

WikiText-2 test, 100k tokens, seq 512, fp16, same GPU:

| variant | iters | params | ppl | ms/token | peak GB | mean iters |
|---|---|---|---|---|---|---|
| original | - | 3429.0M | 10.27 | 42.5 | 6.42 | nan |
| looped | 1 | 2779.9M | 13.11 | 37.3 | 5.21 | 1.00 |
| looped | 2 | 2779.9M | 12.65 | 43.6 | 5.21 | 2.00 |
| looped | 4 | 2779.9M | 12.34 | 53.8 | 5.21 | 4.00 |

The probe reports (`results/probe_ministral3b`, `results/probe_ministral3b_aggr`) were run on an RTX 2070 SUPER
(8 GB) through a small wrapper that keeps the tied embedding / LM-head matrix in system RAM and streams it to the
GPU in slices (no quantization; base perplexity 9.4056 vs 9.4106 in bf16). Their base perplexity (9.41) is lower
than the 10.27 above because the probe uses the first 16,384 tokens of WikiText-2 test and the evaluation 100k: each
ratio compares models on the same tokens.

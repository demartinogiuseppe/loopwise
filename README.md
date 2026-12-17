<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/logo-wordmark-dark.svg">
    <img alt="loopwise" src="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/logo-wordmark-light.svg" height="96">
  </picture>
</h1>

[![PyPI](https://img.shields.io/pypi/v/loopwise)](https://pypi.org/project/loopwise/)
[![Python](https://img.shields.io/pypi/pyversions/loopwise)](https://pypi.org/project/loopwise/)
[![Tests](https://github.com/demartinogiuseppe/loopwise/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/demartinogiuseppe/loopwise/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/demartinogiuseppe/loopwise/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25337597.svg)](https://doi.org/10.5281/zenodo.25337597)

*[Versione italiana](https://github.com/demartinogiuseppe/loopwise/blob/main/README.it.md)*

A generic, PEFT-style adapter that turns a 🤗 transformers decoder-only LLM into a **looped transformer**
(recurrent depth with shared weights): *prelude* → *recurrent core* × T → *coda*.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/architecture-en-dark.svg">
    <img alt="Diagram: text goes through the prelude (first layers), a shared core repeated T times with LoRA per iteration, and the coda (last layers)" src="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/architecture-en-light.svg" width="820">
  </picture>
</p>

It also ships a **probe** that estimates in a few minutes, without training, whether looping a given model is worth
it and which layers to loop, and an **unrolled export** that turns a trained looped model back into a plain
Hugging Face checkpoint (usable with llama.cpp / GGUF).

**In short.** Looping pays off more as models grow. On Qwen2.5-3B a loop trained for 1000 steps on a free Kaggle T4
removes 19% of the parameters at ×1.19 WikiText-2 perplexity, against ×1.30 for a similar cut (−21%) on
Qwen2.5-0.5B; run with 1 iteration it is also faster than the original on the same GPU (43.4 vs 51.6 ms/token, at
×1.27 perplexity). What loopwise adds is not a new looping method (see [Prior art](#prior-art)) but one adapter that
works across many Hugging Face families without rewriting their code, and a probe that estimates the
post-training loss before you spend GPU hours. These are single runs with one training recipe and two 3B models: see
[Results](#results).

> **Status: alpha, research code.** Trained and evaluated only on Qwen2.5-0.5B, 1.5B, 3B, Llama-3.2-1B and Ministral 3 3B. See
> [What has been verified](#what-has-been-verified) and [Limitations](#limitations) before relying on it.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from loopwise import to_looped, LoopConfig, LoopLoraConfig, HaltingConfig

device = "cuda" if torch.cuda.is_available() else "cpu"
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype="bfloat16").to(device)
model = to_looped(base, LoopConfig(
    prelude=8, coda=10, core_layers=2, core_init="average", max_iters=3,
    lora=LoopLoraConfig(r=64, mode="per_iteration", init="svd"),
    halting=HaltingConfig("kl", threshold=5e-2),
))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
ids = tok("The capital of France is", return_tensors="pt").to(device)
out = model.generate(**ids, max_new_tokens=20, num_iters=3)   # iterations can change at test time
print(tok.decode(out[0], skip_special_tokens=True))             # untrained loop: repetitive text, see below
print(model.loop_stats["iterations"])                          # iterations per token, last forward call
model.save_pretrained("qwen-loop", adapter_only=True)
```

`save_pretrained(..., adapter_only=True)` warns that the core weights are not stored: harmless unless you trained
the core (`--train-core`). An untrained loop is much worse than the original model: it has to be **uptrained** (distilled from the original,
see [Training](#training-uptraining)) or loaded from a trained adapter.

## Install

Library only (`to_looped`, `LoopedModel`, `loopwise.probe`, `loopwise.unroll`):

```bash
pip install loopwise
```

Latest development version: `pip install git+https://github.com/demartinogiuseppe/loopwise`.

The command-line scripts used below (`scripts/probe.py`, `uptrain.py`, `evaluate.py`, `unroll.py`,
`sweep_init.py`) are not installed by pip: clone the repository and run them from its folder.

```bash
git clone https://github.com/demartinogiuseppe/loopwise
cd loopwise
pip install -e ".[train,eval,dev]"   # [train] accelerate, datasets; [eval] datasets, lm-eval; [dev] pytest, peft
python scripts/probe.py --smoke      # tiny random model on CPU, no download: checks the install
pytest                               # optional, about 15 s on CPU
```

Python ≥ 3.10, `torch >= 2.6`, `transformers >= 5.10` (developed and tested with 5.27), `safetensors`, `huggingface_hub`.
The scripts download models and WikiText from the Hugging Face Hub; gated models (Llama) need `HF_TOKEN`.

**GPU:** on Windows (and wherever PyPI only has CPU wheels) `pip` installs a CPU-only `torch` and everything runs
on the CPU without any warning. Check with `python -c "import torch; print(torch.cuda.is_available())"`. Install the
CUDA build of torch from [pytorch.org](https://pytorch.org/get-started/locally/) **before** loopwise; if a CPU
build is already there, pip answers "Requirement already satisfied", so name the version explicitly, e.g.
`pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126` (tested on an RTX 2070
SUPER, Windows).

## Pretrained adapters

Two trained loop adapters are on the Hugging Face Hub. Each one loads on top of its original base model:

| adapter | config | size | license |
|---|---|---|---|
| [gdm32569/loopwise-qwen2.5-0.5b](https://huggingface.co/gdm32569/loopwise-qwen2.5-0.5b) | P8 C10 K2×3 | 42 MB | Apache 2.0 |
| [gdm32569/loopwise-qwen2.5-3b](https://huggingface.co/gdm32569/loopwise-qwen2.5-3b) | P14 C12 K2×5 | 167 MB | Qwen Research License, **non-commercial use only** |

```python
from loopwise import LoopedModel
model = LoopedModel.from_pretrained("gdm32569/loopwise-qwen2.5-0.5b")   # downloads Qwen/Qwen2.5-0.5B as base
```

`LoopedModel.from_pretrained` accepts a local folder (written by `uptrain.py` or `save_pretrained`) or a Hugging Face
Hub repo id (only the loop files are
downloaded; the base model comes from `base_model_name_or_path` in `loop_config.json`).

## Results

All numbers: WikiText-2 test perplexity (100k tokens, seq 512), fp16. Training: distillation from the original
model (logit KD + hidden-state trajectory KD + 0.1 LM loss), LoRA r=64 per iteration, WikiText-103 train, batch
32 × 512 tokens. Only the loop parameters were trained (core frozen). The GPU column says where each model was
trained and evaluated (ms/token is only comparable within the same GPU):

- **RTX 2070 SUPER** (8 GB, local PC): Qwen2.5-0.5B, Llama-3.2-1B.
- **Colab T4** (16 GB, free tier): Qwen2.5-1.5B.
- **Kaggle T4** (16 GB, free tier): Qwen2.5-3B, peak training memory 8.17 GB thanks to the shared teacher and
  chunked loss (see [Training](#training-uptraining)); Ministral 3 3B, peak training memory 9.33 GB.

| model | config (prelude / coda / core K×T) | steps | params | ppl | ms/token | GPU |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B original | 24 layers | – | 494.0M | 16.94 | 34 | RTX 2070 SUPER |
| Qwen2.5-0.5B looped | P8 C10 K2×3 | 1000 + 4000 | 444.8M (−10%) | **17.61** (×1.04) | 41 | RTX 2070 SUPER |
| Qwen2.5-0.5B looped | P7 C9 K2×4 | 2000 | 417.9M (−15%) | 19.58 (×1.16) | 45 | RTX 2070 SUPER |
| Qwen2.5-0.5B looped | P5 C9 K2×5 | 1500 | 391.0M (−21%) | 22.05 (×1.30) | 47 | RTX 2070 SUPER |
| Llama-3.2-1B original | 16 layers | – | 1235.8M | 13.23 | 24 | RTX 2070 SUPER |
| Llama-3.2-1B looped | P6 C7 K1×3 | 1000 | 1131.0M (−8%) | 15.18 (×1.15) | 30 | RTX 2070 SUPER |
| Qwen2.5-1.5B original | 28 layers | – | 1544M | 12.05 | 33.6 | Colab T4 |
| Qwen2.5-1.5B looped | P4 C4 K10×2 | 1000 | 1133M (−27%) | 21.22 (×1.76) | 54.1 | Colab T4 |
| Qwen2.5-3B original | 36 layers | – | 3085.9M | 10.44 | 51.6 | Kaggle T4 |
| Qwen2.5-3B looped, 5 iterations | P14 C12 K2×5 | 1000 | 2511.0M (−19%) | **12.47** (×1.19) | 63.1 | Kaggle T4 |
| Qwen2.5-3B looped, 3 iterations | same | – | 2511.0M (−19%) | 12.63 (×1.21) | 53.3 | Kaggle T4 |
| Qwen2.5-3B looped, 1 iteration | same | – | 2511.0M (−19%) | 13.27 (×1.27) | 43.4 | Kaggle T4 |
| Ministral 3 3B original | 26 layers | – | 3429.0M | 10.27 | 42.5 | Kaggle T4 |
| Ministral 3 3B looped, 4 iterations | P8 C10 K2×4 | 1000 | 2779.9M (−19%) | **12.34** (×1.20) | 53.8 | Kaggle T4 |
| Ministral 3 3B looped, 1 iteration | same | – | 2779.9M (−19%) | 13.11 (×1.28) | 37.3 | Kaggle T4 |

What this means, honestly:

- Looping **saves parameters (memory), not time**. Every iteration re-runs the core, so the looped model is
  slower per token than the original. Fewer iterations at test time are faster but worse (Qwen P8C10: 18.49 ppl
  at 1 iteration, 31.5 ms/token).
- At these sizes the trade-off is modest: about −10% parameters for +4% perplexity is the best point measured.
- Small models have few redundant layers; larger ones have more. On Qwen2.5-3B, −19% parameters cost ×1.19
  perplexity at 5 iterations, a much better trade-off than on the 0.5B (−21% for ×1.30). Run with 1 iteration
  it is also faster than the original on the same GPU (43.4 vs 51.6 ms/token) at ×1.27 perplexity.
- The 1.5B run (P4C4 K10×2) cut much deeper (−27%) and lost much more (×1.76): it was not chosen with the probe.
- The probe predicted ×1.08 for the 3B P14C12 K2×5 run before training; the measured ×1.19 showed that a fit on the
  untrained gap alone underestimates the loss when a large share of the parameters is removed. The calibration now
  also uses the fraction of parameters removed (see below); fitted without the 3B point it predicts ×1.19 for it.
- Ministral 3 3B (Mistral family, Tekken tokenizer: not in the calibration until then) was a check of the probe on a
  new family: predicted ×1.30 (range ×1.19–×1.43) before training, measured ×1.20, inside the range at its low edge.
  One run, so a first check rather than proof that the probe holds across families.
- Adaptive halting (`kl`, threshold 5e-2) gives almost the same perplexity with slightly fewer mean iterations
  (Qwen P8C10: 17.65 at 2.95 mean iterations) but does not make decoding faster on this GPU.
- Perplexity is in-domain (trained and evaluated on Wikipedia text). Downstream benchmarks (`lm-eval`) have not
  been run on the trained models yet.

Raw reports are in [`results/`](https://github.com/demartinogiuseppe/loopwise/tree/main/results) (`results.md` / `results.json` per run, `probe.md` per probe run;
probe reports from before the first release were regenerated in English from their `probe.json`). The Qwen2.5-1.5B report stayed on Google Drive and is not in the repository;
its numbers are in the table above and in the probe calibration file.

### Probe calibration

The probe predicts the post-training perplexity ratio with a linear fit, in ln ppl, over real training runs
([`loopwise/probe_calibration.json`](https://github.com/demartinogiuseppe/loopwise/blob/main/loopwise/probe_calibration.json), 11 points: 7 Qwen2.5-0.5B, 1 Llama-3.2-1B,
1 Qwen2.5-1.5B, 1 Qwen2.5-3B, 1 Ministral 3 3B):

`ln(ppl_trained / ppl_orig) ≈ a + b · ln(ppl_untrained / ppl_orig) + c · fraction of parameters removed`

Currently a = −0.159, b = 0.030, c = 1.822. The untrained gap says how broken the loop is before training; the
second term is the capacity that uptraining does not give back. With the untrained gap only (the previous fit) the
3B run was predicted at ×1.08 and measured at ×1.19: its loop worked well untrained (small gap) but removed 20% of
the parameters.

Each point predicted by a fit on the other ten (leave-one-out), as predicted/measured ratio: Ministral 3B 1.10,
Qwen 3B 1.06, Qwen 1.5B 0.93, Llama 1B 0.90, the seven Qwen 0.5B points 0.84–1.57. Overall leave-one-out error
±0.16 in ln ppl (about ±18% on the ratio); the probe report shows this range next to each prediction. It was ±0.09
(about ±10%) on the first nine points: the last two, deliberately bad loop placements on Qwen2.5-0.5B, showed that
the untrained gap is not monotonic when a loop sits very early (P1 C17: untrained gap 7.5, ×1.24 after training;
P15 C3: gap 2.5, ×1.32), and the worst LOO point (1.57) is P1 C17. When a candidate's untrained gap is well above
every calibration point, the report marks the estimate as an extrapolation.

Predictions made *before* each run vs measured, with the fit available at the time: Llama P6C7 ×1.13 vs ×1.147,
Qwen P5C9 ×1.286 vs ×1.30, Qwen P7C9 ×1.155 vs ×1.156, Qwen 3B P14C12 ×1.08 vs ×1.19, Ministral 3B P8C10 ×1.30 vs
×1.20, Qwen P15C3 ×1.21 vs ×1.32, Qwen P1C17 ×1.73 vs ×1.24 (the 1.5B run was not chosen
with the probe; probed afterwards, the old fit gave ×1.60 for a measured ×1.76). With 11 points, 3 coefficients,
three models above 1B and a single run outside Qwen and Llama, all of one recipe family, this is still provisional: good for ranking and rejecting
candidates, not a guarantee for other families, larger models or different training recipes. Add a point (with
`param_saving` from `probe.json`) after every real training run.

The full list, misses included, is in [`results/predicted_vs_measured.md`](https://github.com/demartinogiuseppe/loopwise/blob/main/results/predicted_vs_measured.md),
with two checks: seed noise (four seeds of the same Qwen2.5-0.5B run: 0.1% spread on the ratio, far below the
probe's leave-one-out error) and two deliberately bad loop placements (both trained worse than the probe's pick, as predicted, but
one of the two estimates missed its range).

## What has been verified

- **Unit tests** (`pytest`, 235 tests, CPU) on tiny random models of 11 families: llama, qwen2, qwen3, mistral,
  gemma, gemma2, gemma3_text, phi, phi3, gpt2, gpt_neox. They cover exact equivalence at 1 iteration, exact
  per-iteration KV cache vs full recompute, `generate()`, sliding window, more iterations at test time, LoRA (SVD
  reconstruction, gradients per iteration, Conv1D, `peft` on top), halting, save/load, distillation, resume,
  unrolled export.
- **Compatibility check** (tiny random models, transformers 5.27): exact also for olmo2, granite, smollm3,
  starcoder2, cohere, glm, stablelm, helium, exaone4, falcon, gptj, bloom, opt and MoE models (mixtral, qwen2_moe,
  qwen3_moe, olmoe, deepseek_v3, gpt_oss).
- **Real training and evaluation**: Qwen2.5-0.5B, Llama-3.2-1B, Qwen2.5-1.5B, Qwen2.5-3B and Ministral 3 3B (table
  above; for Ministral only the text part of the checkpoint, `results/ministral3b_p8c10_kaggle`).
- **Unrolled export → GGUF**: Qwen P8C10 exported, converted with llama.cpp (Q8_0 and F16) and run; F16 greedy
  output matches transformers fp32.

**Not supported**: hybrid / state-space architectures (Mamba, Jamba, Falcon-H1) and linear-attention models
(Qwen3-Next): the loop breaks their recurrent state. Encoder-decoder models are out of scope.

## How it works

No re-implementation of any model's forward and no global monkey-patching.

1. **Architecture discovery** (`loopwise/registry.py`). A registry maps `model_type` → path of the decoder stack
   and final norm (Llama, Mistral, Qwen2/3, Gemma 1/2/3, Phi, Phi-3, GPT-2, GPT-NeoX, OLMo, Granite, ...). For
   unregistered models a heuristic finds the largest homogeneous `ModuleList` of length `num_hidden_layers` and the
   final norm. New families: `register_architecture(ArchitectureSpec(...), "my_type")`.
2. **Partition.** The N layers become `prelude` (first P), a middle span of M = N−P−C layers replaced by a core of K
   layers, and `coda` (last C). Core init (`core_init`): `subset`, `lower`, `stepwise` or `average` (mean of the
   layers being tied, as in Relaxed Recursive Transformers).
3. **Proxy in the ModuleList.** Core layers are replaced by `CoreProxy`. The model's own forward (embeddings, RoPE,
   masks for every attention type, final norm, LM head, `generate()`) stays intact. At iteration 0 each proxy runs
   its layer and *records* the call; the last proxy then replays the core for further iterations, changing only
   the hidden state. Positions do not advance between iterations and every layer always gets the mask of its type.
4. **Input injection** (`injection`): `none`, `add`, `linear` (`W[h;e]`, init `[I,0]`), `gated`
   (`h + tanh(g)·W[h;e]`, g=0). All variants are the identity at init: **with `max_iters=1` and the core equal to
   the middle span, logits match the original**.
5. **KV cache** (`cache_strategy`): `per_iteration` (one slot per iteration and core layer; incremental decoding
   is exactly equal to full recompute) or `shared` (one slot per core layer, original memory, approximate).
   Works with `generate()`, `DynamicCache`, beam search and left padding.
6. **Adaptive per-token halting** (`HaltingConfig`): `convergence`, `kl` (logit lens) or `act` (learned head with
   ponder cost). Halted tokens freeze their state; when the whole batch has halted the loop stops.
7. **LoRA on the core** (`LoopLoraConfig`): `per_iteration`, `shared` or `both`. `init="svd"` initialises the
   adapter of iteration t from the truncated SVD of the difference between the original layer it replaces and the
   shared weight: at full rank the looped model **reconstructs the original**. `peft` LoRA can be stacked on top.

## Training (uptraining)

`scripts/uptrain.py` (accelerate): logit distillation from the original model + LM loss, optional hidden-state
distillation (`--hidden-kd final|trajectory`), random number of iterations per batch, truncated BPTT
(`--bptt-k`), gradient checkpointing, bf16/fp16, checkpoint and resume (`--save-every`, `--resume`), warm start
(`--init-from`). By default only the loop parameters are trained; `--train-core` also trains the core.
`scripts/sweep_init.py` compares starting configurations before training.

Recipe used for the results above (fits in 8 GB for Qwen2.5-0.5B):

```bash
accelerate launch scripts/uptrain.py --model Qwen/Qwen2.5-0.5B --prelude 8 --coda 10 --core-layers 2 \
  --core-init average --max-iters 3 --lora-r 64 --lora-init svd --seq-len 512 --batch-size 2 --grad-accum 16 \
  --steps 1000 --lr 2e-4 --warmup 100 --kd-weight 1 --lm-weight 0.1 --hidden-kd trajectory --hidden-weight 1.0 \
  --bptt-k 2 --fp16 --grad-ckpt --save-every 200 --resume --output runs/qwen-loop-p8c10
```

## Is looping worth it? (probe before training)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/probe-en-dark.svg">
    <img alt="Diagram: the probe measures redundancy and tolerance, ranks prelude/core/coda splits, tests the best loops untrained and predicts the perplexity after training (about ±18%, fit on 11 real runs), then gives a verdict" src="https://raw.githubusercontent.com/demartinogiuseppe/loopwise/main/assets/probe-en-light.svg" width="820">
  </picture>
</p>

`scripts/probe.py` measures, with frozen weights, layer redundancy (angular distance, update norms, update
similarity, weight dispersion) and tolerance (NLL increase when a layer is skipped or repeated), ranks all
prelude/coda/core partitions, really loopifies the best ones (untrained) and turns their perplexity gap into a
predicted post-training gap with the calibration fit (untrained gap + fraction of parameters removed, with a
leave-one-out range). Verdict: `worth it` / `worth trying` / `not worth it`; `promising (below calibration)`
when the untrained gap is well below the smallest calibration point, so no number is predicted. The report
(`probe.md`) parameter saving counts only the
layers removed, not the LoRA and injection parameters added for training, so it is a little higher than in the
results table (Qwen P8C10: 12% in the probe, −10% in the table with LoRA r=64). The warning "Token indices sequence
length is longer than the specified maximum" while tokenising WikiText is harmless.

```bash
python scripts/probe.py --model Qwen/Qwen2.5-0.5B --fp16 --out results/probe_qwen05
python scripts/probe.py --smoke   # tiny random model, CPU, no download
```

The smoke runs of the other scripts also need no download: `accelerate launch scripts/uptrain.py --smoke --output
/tmp/smoke`, `python scripts/evaluate.py --smoke`, `python scripts/unroll.py --smoke --out /tmp/smoke-unrolled`.

## Evaluation

`scripts/evaluate.py` compares `original`, `reduced` (same partition, 1 iteration, no LoRA) and `looped`:
perplexity vs iterations, ms and peak memory per generated token, iterations per token with halting, and
lm-eval-harness tasks (`--lm-eval arc_easy,hellaswag ...`).

```bash
python scripts/evaluate.py --model Qwen/Qwen2.5-0.5B --checkpoint runs/qwen-loop-p8c10 --prelude 8 --coda 10 \
  --core-layers 2 --core-init average --iters 1,2,3,4 --variants original,looped --out results/qwen_p8c10
```

## Unrolled export (plain Hugging Face model)

`scripts/unroll.py` (API: `loopwise.unroll`) expands the core into `K*T` real layers, one per iteration, each with
its iteration's LoRA merged. The result loads with `AutoModelForCausalLM.from_pretrained` without loopwise and can
be converted to GGUF with llama.cpp.

- It is **as large as an un-looped model** with `P + K*T + C` layers (for Qwen P8C10 K2×3: 24 layers, the same as
  the original). It is useful for running a trained loop in standard tools, not for saving memory.
- Exact only when the loop was trained with `--injection none`. A trained `gated`/`linear`/`add` injection needs
  `--injection drop` (approximate; the script measures the gap). Measured on Qwen P8C10: injection `none` → looped
  17.73, unrolled 17.74 (KL 0.0008); injection `gated` dropped → 17.61 → 18.62.
- Fixed number of iterations; no adaptive halting.

```bash
python scripts/unroll.py --model Qwen/Qwen2.5-0.5B --checkpoint runs/qwen-loop-p8c10-noinj \
  --dtype bfloat16 --eval-tokens 100000 --out exports/qwen-p8c10-unrolled
```

## Limitations

- Only `DynamicCache`; `StaticCache` is rejected for T > 1.
- Early exit with the `per_iteration` cache is approximate (depends on batch composition); exact without halting.
  The `shared` cache is approximate by construction.
- With `average`/`stepwise` init, norms and biases are not adapted per iteration.
- Single device only (no multi-GPU `device_map`).
- `output_hidden_states` contains one entry per layer call, including core iterations.
- GPT-2 with `scale_attn_by_inverse_layer_idx=True` is not supported.
- Per-forward state lives on the instance: do not call the same model from several threads.

## Prior art

loopwise does not introduce a new looping method. Converting a pretrained model into a looped or weight-shared
one has been done before, and most of the techniques used here come from the works below. What loopwise adds is
engineering: one adapter that works on many Hugging Face families without rewriting their forward, exact
per-iteration KV cache, pluggable halting, an unrolled export, and a probe whose estimate of the post-training
perplexity is calibrated on real training runs (see [Probe calibration](#probe-calibration); it has few points).

Looped / recurrent-depth transformers:

- Dehghani et al. 2018, *Universal Transformers* ([arXiv:1807.03819](https://arxiv.org/abs/1807.03819)): shared
  block repeated per position, adaptive computation time (our `act` halting).
- Geiping et al. 2025, *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*
  ([arXiv:2502.05171](https://arxiv.org/abs/2502.05171)): prelude / recurrent core / coda, input injection,
  random iterations in training, shared cache.

Converting pretrained models:

- Bae et al. 2024, *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA*
  ([arXiv:2410.20672](https://arxiv.org/abs/2410.20672)): the closest work. Average / stepwise core init,
  per-iteration LoRA initialised from the SVD of the residual, distillation from the original model, early exit.
  loopwise's core init, LoRA and training recipe follow it.
- McLeish et al. 2025, *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence*
  ([arXiv:2511.07384](https://arxiv.org/abs/2511.07384)): prelude / core / coda built from the layers of
  pretrained models, including Llama-3.2-1B.
- Koishekenov et al. 2025, *Encode, Think, Decode: Scaling test-time reasoning with recursive latent thoughts*
  ([arXiv:2510.07358](https://arxiv.org/abs/2510.07358)): picks the middle layers to iterate in OLMo 2.
- Marchenko et al. 2026, *Closing the Loop: Practical Training Recipes for Looped Language Models*
  ([arXiv:2610.00673](https://arxiv.org/abs/2610.00673)).
- Zhao et al. 2026, *Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals* (LoopRes,
  [arXiv:2611.31094](https://arxiv.org/abs/2611.31094)).
- Chen et al. 2026, *UpLoop: Upcycling Large Language Models with Gated Loop*
  ([arXiv:2610.25004](https://arxiv.org/abs/2610.25004)): gates on the residual branch, close to our `gated`
  injection.
- Mikaelyan et al. 2025, *DeltaLLM: Compress LLMs with Low-Rank Deltas between Shared Weights*
  ([arXiv:2501.18596](https://arxiv.org/abs/2501.18596)) and Wang et al. 2025, *SHARP: Accelerating Language Model
  Inference by Sharing Adjacent Layers with Recovery Parameters* ([arXiv:2502.07832](https://arxiv.org/abs/2502.07832)):
  shared weights plus low-rank corrections for compression, without repeating the computation.
- [open-loopify](https://github.com/tongyao-zhu/open-loopify) (Apache-2.0): loops a span of Qwen3 layers to add
  compute at the same parameter count and exports an unrolled checkpoint for Transformers and vLLM. Unrelated
  code with a similar name; loopwise's unrolled export was written independently.

Layer redundancy and choosing what to loop without training:

- Men et al. 2024, *ShortGPT: Layers in Large Language Models are More Redundant Than You Expect*
  ([arXiv:2403.03853](https://arxiv.org/abs/2403.03853)) and Gromov et al. 2024, *The Unreasonable
  Ineffectiveness of the Deeper Layers* ([arXiv:2403.17887](https://arxiv.org/abs/2403.17887)): the per-layer
  similarity and angular-distance measures used by the probe.
- Sukthanker and Cameron 2026, *There Is No Free Loop: When Does Looping a Trained Model Pay for Its Inference
  Compute?* ([arXiv:2610.42030](https://arxiv.org/abs/2610.42030)): also scores untrained loop configurations
  before training, to choose where to place the loop.

## Layout

```
loopwise/  config.py registry.py core.py model.py modules.py halting.py training.py probe.py unroll.py
scripts/  uptrain.py evaluate.py probe.py unroll.py sweep_init.py
tests/    pytest suite (CPU, tiny random models)
results/  measured runs and probe reports
```

## Google Colab

`notebooks/loopwise_colab.ipynb` runs `sweep_init.py`, `uptrain.py` and `evaluate.py` on a Colab GPU (T4 16 GB),
with checkpoints, logs and results on Google Drive (`MyDrive/loopwise/<RUN_NAME>/`). If the session closes, reopen
the notebook and run all: training resumes from the last checkpoint (`--save-every`/`--resume`) and finished steps
are skipped. The Colab secret `GITHUB_TOKEN` is needed only to clone a private copy of the repository
(fine-grained token, read-only contents); `HF_TOKEN` only for gated models.
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/demartinogiuseppe/loopwise/blob/main/notebooks/loopwise_colab.ipynb)

## Kaggle

`notebooks/loopwise_kaggle.ipynb` is one cell that clones the repository (a Kaggle secret `GITHUB_TOKEN` is used
only if present, for a private copy, and passed to git through the environment so it never appears in logs) and runs `notebooks/kaggle_train.py`: training and
evaluation as a background "Save & Run All" job on a free T4, everything written to `/kaggle/working/<run>/`.
Training stops on its own before Kaggle's 12-hour limit and the job always ends normally, so the output is kept;
to continue an interrupted run, add the previous version's output as input and run again (`ckpt.pt` is found and
resumed). Defaults are the Qwen2.5-3B run in the table (about 36 s/step, 10 hours including evaluation).

## Security

Adapters and full looped models are stored as `safetensors` (tensors only, no code). Loading one from someone
else does not run code: names read from its config files are checked, custom-code entries (`auto_map`) are ignored,
and training checkpoints (`ckpt.pt`) are opened with `torch.load(weights_only=True)`. The base model named in an
adapter's `loop_config.json` is downloaded from the Hub, so check which model it is before loading an adapter from
an unknown source, and never pass `trust_remote_code=True` for one. To report a vulnerability, see
[SECURITY.md](https://github.com/demartinogiuseppe/loopwise/blob/main/SECURITY.md).

## Contributing and citing

Bug reports, results on new models and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/demartinogiuseppe/loopwise/blob/main/CONTRIBUTING.md). Changes
between versions are in [CHANGELOG.md](https://github.com/demartinogiuseppe/loopwise/blob/main/CHANGELOG.md). To cite loopwise, use [CITATION.cff](https://github.com/demartinogiuseppe/loopwise/blob/main/CITATION.cff) (GitHub's
"Cite this repository" button). Every release is archived on Zenodo: DOI
[10.5281/zenodo.25337597](https://doi.org/10.5281/zenodo.25337597) always points to the latest version.
The technical report on the probe and its calibration, *loopwise: predicting before training whether looping a pretrained LLM pays off*, is on Zenodo too:
[doi:10.5281/zenodo.25338130](https://doi.org/10.5281/zenodo.25338130) (PDF, CC BY 4.0).

## License

Apache License 2.0, see [LICENSE](https://github.com/demartinogiuseppe/loopwise/blob/main/LICENSE). Trained adapters are derived from their base models and are also
subject to the base model's license (e.g. Qwen2.5-0.5B: Apache 2.0; Qwen2.5-3B: Qwen Research License,
non-commercial use only; Llama 3.2: Llama 3.2 Community License).

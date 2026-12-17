# Probe: predicted vs measured

Every real training run, with what the probe said and what training gave. Ratios are
`ppl_trained / ppl_orig` on WikiText-2 test (perplexity of the looped model over the original). Misses stay in the
table. Add a row after every run.

"Before training" means the prediction was written down before the run started, with the calibration fit available
at the time. The range is the leave-one-out error of that fit (shown in probe reports since 2026-12-16).

| model | config | params removed | predicted (before training) | range | measured | in range | notes |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | P4 C4 K4×4 | 36% | — | — | ×2.05 | — | first calibration point |
| Qwen2.5-0.5B | P4 C4 K8×2 | 24% | — | — | ×1.49 | — | first calibration point |
| Qwen2.5-0.5B | P8 C10 K2×3 | 12% | "promising (below calibration)", no number | — | ×1.10 | — | probe's top pick |
| Llama-3.2-1B | P6 C7 K1×3 | 10% | ×1.13 | — | ×1.15 | — | |
| Qwen2.5-0.5B | P5 C9 K2×5 | 24% | ×1.29 | — | ×1.30 | — | |
| Qwen2.5-0.5B | P7 C9 K2×4 | 18% | ×1.16 | — | ×1.16 | — | |
| Qwen2.5-3B | P14 C12 K2×5 | 20% | ×1.08 | — | ×1.19 | — | under-predicted; led to the `param_saving` term |
| Qwen2.5-1.5B | P4 C4 K10×2 | — | not predicted before (probed afterwards: ×1.60) | — | ×1.76 | — | not chosen with the probe |
| Ministral 3 3B | P8 C10 K2×4 | 20% | ×1.30 | ×1.19–×1.43 | ×1.20 | yes (edge) | first family outside Qwen and Llama |
| Qwen2.5-0.5B | P15 C3 K2×3 | 12% | ×1.21 | ×1.10–×1.32 | ×1.32 | yes (edge) | deliberately bad placement, [below](#deliberately-bad-placements) |
| Qwen2.5-0.5B | P1 C17 K2×3 | 12% | ×1.73 | ×1.58–×1.89 | ×1.24 | **no** | deliberately bad placement; untrained gap far above the calibration range |

The last two rows were added to the calibration afterwards; see [Effect on the calibration](#effect-on-the-calibration).

## Seed noise

Is the ±10% range bigger than the run-to-run noise of training? The calibration run Qwen2.5-0.5B P8 C10 K2×3
(1000 steps, the v2 recipe) was repeated changing only `--seed`, on an RTX 2070 SUPER, evaluated at 3 iterations
(WikiText-2 test, 100k tokens). Raw reports: [`seed_noise_qwen05/`](seed_noise_qwen05/).

| seed | ppl | ratio (orig 16.94) |
|---|---|---|
| 0 (original run, 2026-12-12) | 18.578 | ×1.0967 |
| 0 (re-run on current code) | 18.579 | ×1.0967 |
| 1 | 18.568 | ×1.0961 |
| 2 | 18.573 | ×1.0964 |
| 3 | 18.555 | ×1.0954 |

Standard deviation 0.0005 in ln ppl (spread about 0.1% on the ratio), against a leave-one-out error of 0.09: seed
noise is far smaller than the probe's error, so the probe's error is in its fit, not in training noise. The seed-0
re-run matches the original, so code changes since then did not move the result.

Limit: `--seed` sets the sampled number of iterations per step and the random part of the loop's initial state.
The training data (WikiText-103 train, streamed) is read in a fixed order, so data-order noise is not measured here.

## Deliberately bad placements

Three ways to remove the same 12% of Qwen2.5-0.5B's parameters (two layers looped three times), differing only in
where the loop sits. The probe ran first, with the 9-point fit (raw report: [`bad_placement_qwen05/`](bad_placement_qwen05/)),
then the two bad ones were trained with the same recipe and seed as the good one.

| config | loop position | untrained ppl | predicted | measured | ppl after training |
|---|---|---|---|---|---|
| P8 C10 K2×3 | layers 8–13 (middle) | 34.6 | ×1.07 | ×1.10 | 18.58 |
| P15 C3 K2×3 | layers 15–20 (late) | 195.9 | ×1.21 | ×1.32 | 22.42 |
| P1 C17 K2×3 | layers 1–6 (right after the first layer) | 28463 | ×1.73 | ×1.24 | 21.07 |

- **Good vs bad: right.** Both bad placements came out worse than the one the probe recommends.
- **Order between the two bad ones: wrong.** The probe put P15 C3 ahead of P1 C17; training gave the opposite.
- **P1 C17 is a miss.** Its untrained gap (7.5 in ln ppl) is far above the largest calibration point (4.9), so
  the ×1.73 was an extrapolation; the probe report now marks such estimates as extrapolated. Training recovers a broken early
  loop much better than the linear fit assumes.
- **P15 C3** lands at the upper edge of its range.

## Effect on the calibration

Both runs are now points in `loopwise/probe_calibration.json` (11 points). The leave-one-out error went from ±0.09
to ±0.16 in ln ppl (roughly ±10% → ±18% on the ratio), mainly because the untrained gap is not monotonic here
(P1 C17: gap 7.5 → ×1.24; P15 C3: gap 2.5 → ×1.32). The wider range is the honest one: it is what the probe's
error looks like once it is tested on placements it would not have picked.

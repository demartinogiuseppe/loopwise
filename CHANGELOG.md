# Changelog

All notable changes to loopwise. Versions follow [semantic versioning](https://semver.org/); before 1.0 a minor
version can contain breaking changes.

## Unreleased

- Zenodo DOI (10.5281/zenodo.25337597, all versions): badge in the README, `doi` in `CITATION.cff`.
- Technical report on Zenodo (10.5281/zenodo.25338130): linked from the README, listed under `references` in `CITATION.cff`.

## 0.1.4

Probe calibration and reports; the loop adapter itself is unchanged.

- Probe calibration: a ninth point, Ministral 3 3B (first family outside Qwen and Llama), predicted ×1.30 before
  training and measured ×1.20. Fit a = −0.144, b = 0.072, c = 1.271; leave-one-out error unchanged (±0.09).
- Results and probe reports for Ministral 3 3B, and the Kaggle notebook used to train it.
- `results/predicted_vs_measured.md`: the probe's prediction before each training run against the measured result,
  misses included. Seed noise on Qwen2.5-0.5B P8C10 (four seeds, 0.1% spread on the ratio) and two deliberately
  bad loop placements (P15C3 predicted ×1.21, measured ×1.32; P1C17 predicted ×1.73, measured ×1.24, outside its
  range).
- Probe calibration: the two bad placements added (11 points). Fit a = −0.159, b = 0.030, c = 1.822; leave-one-out
  error ±0.16 in ln ppl (about ±18%, was ±0.09).
- Probe: a candidate whose untrained gap is well above every calibration point keeps its estimate but is marked
  `extrapolated` (in `probe.json` and in the report).

## 0.1.3

Documentation only, no code changes.

- README: architecture and probe diagrams (`assets/`), English and Italian, light and dark.

## 0.1.2

Documentation only, no code changes.

- Logo (`assets/`), shown at the top of the README, and a social preview image for the repository.

## 0.1.1

Documentation and packaging only, no code changes.

- PyPI page: installation with `pip install loopwise`, more precise summary (not every architecture is supported).
- Contributing guide, code of conduct, issue and pull request templates, citation file (`CITATION.cff`), this
  changelog.
- README: badges, current test count.

## 0.1.0 (2026-12-15)

First release on PyPI.

- `to_looped` / `LoopedModel`: looped transformer adapter for Hugging Face decoder-only models (prelude, recurrent
  core, coda), exact per-iteration KV cache, per-iteration LoRA, halting (`kl`, `act`, ...).
- `loopwise.probe`: estimate of the post-training perplexity before training, calibrated on 8 real runs.
- `loopwise.unroll`: export of a trained looped model as a plain Hugging Face checkpoint (GGUF-convertible).
- Pretrained adapters on Hugging Face for Qwen2.5-0.5B and Qwen2.5-3B.

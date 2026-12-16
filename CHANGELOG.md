# Changelog

All notable changes to loopwise. Versions follow [semantic versioning](https://semver.org/); before 1.0 a minor
version can contain breaking changes.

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

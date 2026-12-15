# Contributing to loopwise

Thanks for your interest. loopwise is alpha research code maintained by one person, so answers can take a few days.

## Reporting a bug

Open an [issue](https://github.com/demartinogiuseppe/loopwise/issues/new/choose) with the bug template. Please
include the loopwise, torch and transformers versions, the model (`model_type` and Hugging Face id), the
`LoopConfig` you used and the full error. A short script that reproduces the problem on a tiny random model is the
most useful thing you can send.

Security problems: do not open a public issue, see [SECURITY.md](SECURITY.md).

## Results on new models

Training runs on models or configurations not in the README are welcome as issues (template "Result report"):
they are also the points that calibrate the probe. Please give the probe report (`probe.json`), the training
command and the measured perplexity of the original and looped model.

## Pull requests

1. Open an issue first for anything larger than a small fix, so we can agree on the approach.
2. Fork, create a branch, and install the development extras:
   ```bash
   pip install -e ".[train,eval,dev]"
   pytest
   ```
3. Add or update tests (tiny random models on CPU, no downloads: see `tests/`). All tests must pass; the
   `pytest` check runs on every pull request and is required to merge.
4. Keep the README (`README.md`) up to date. The Italian version (`README.it.md`) can be updated by the maintainer
   if you don't speak Italian.
5. New model families: register them with `register_architecture` in `loopwise/registry.py` and add the family to
   the tests.

By submitting a contribution you agree that it is licensed under the Apache License 2.0, as the rest of the project
(see section 5 of [LICENSE](LICENSE)). Do not copy code from projects with incompatible licenses.

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

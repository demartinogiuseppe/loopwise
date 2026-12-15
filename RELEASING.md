# Releasing loopwise to PyPI

Publishing is done by `.github/workflows/publish.yml` through PyPI Trusted Publishing: no API token is stored
in the repository or in GitHub secrets. It runs only when a GitHub release is published, never on a push.

One-time setup (already needed before the first release):

1. On PyPI, a (pending) trusted publisher for project `loopwise`: owner `demartinogiuseppe`, repository `loopwise`,
   workflow `publish.yml`, environment `pypi`.
2. On GitHub, Settings > Environments > New environment `pypi` (optionally with "Required reviewers" so every
   upload waits for a manual approval).

Each release:

1. Set the same new version in `pyproject.toml` (`version`) and `loopwise/__init__.py` (`__version__`), through a PR.
   A version number can be uploaded to PyPI only once, even if the release is later deleted.
2. After the PR is merged: Releases > Draft a new release > tag `vX.Y.Z` (new tag on `main`) > Publish release.
3. The `publish` workflow builds the sdist and wheel, checks them with `twine check`, stops if the tag does not
   match the version, installs the wheel in a clean environment, then uploads to PyPI.

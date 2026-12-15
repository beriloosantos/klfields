# Contributing to klfields

Thanks for your interest! Questions, bug reports and pull requests are welcome.

## Reporting a problem

Open an [issue](https://github.com/beriloosantos/klfields/issues) with:

- what you ran (a minimal script if possible), what you expected and what happened;
- `python -c "import klfields as kf; print(kf.__version__, kf.available())"`;
- your OS, Python version and, for GPU problems, the output of
  `python -c "from klfields import gpu; print(gpu.device_info())"`.

## Development setup

```bash
git clone https://github.com/beriloosantos/klfields.git && cd klfields
python -m venv .venv && . .venv/bin/activate
pip install scikit-build-core pybind11 numpy scipy
pip install -e ".[test]" --no-build-isolation   # rebuild after changing C++ sources
pytest
```

GPU tests run only when CuPy finds a CUDA device; they are skipped otherwise.

## Pull requests

1. Open an issue first for larger changes, so we can agree on the approach.
2. Work on a branch; keep each pull request focused on one change.
3. Add or update tests in `tests/` and make sure `pytest` passes.
4. Update the docstrings, the demos (edit `demos/NN_*.py`, then run
   `python demos/build_notebooks.py NN`) and `CHANGELOG.md` (section *Unreleased*).
5. Keep lines under 120 characters and follow the style of the surrounding code.

## Releases

Versions follow semantic versioning. To release `X.Y.Z`:

1. Move the *Unreleased* entries of `CHANGELOG.md` under `## [X.Y.Z] - date`.
2. Set the version in `pyproject.toml`, `src/klfields/__init__.py` and `CITATION.cff`
   (also `date-released`), commit and push to `main`.
3. Tag and push: `git tag -a vX.Y.Z -m "klfields X.Y.Z" && git push origin vX.Y.Z`.
4. Publish a GitHub release from the tag, with the CHANGELOG entry as description.

Publishing the release archives it on Zenodo (new version DOI) and runs
`.github/workflows/release.yml`, which builds the sdist and wheels for Linux, Windows and macOS, tests them,
and uploads to TestPyPI and then PyPI.

## Code of conduct

Be respectful and constructive. Harassment or personal attacks are not tolerated;
report problems to the maintainers through an issue or by email.

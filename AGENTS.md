# Contributing to Pursuit of Alpha

Work from the repository root with Python 3.12. Install the locked development environment with `python -m pip install -r requirements-dev.txt`. Put reusable calculations in `modules/`, command entry points in `pipelines/` and deterministic tests in `tests/`. Keep the two root notebooks offline. The historical material under `archive/` is inactive.

## Checks and runs

- Run `make verify` and `python -m pytest -m slow` before submitting. Include commands, output and remaining risks in the pull request.
- Run `make full` for a fresh rolling study. For separate stages run `make train`, `make backtest`, `make walk-forward` and `make sensitivity` in order. Run `python -m pipelines.evaluate_model --also MSFT GOOG` for the separate transfer diagnostic.
- Run `make replay SNAPSHOT="$SNAPSHOT"` with the original local input to compare all seven CSVs. Use `make check-replay` after a full run and sensitivity analysis. Use `make check-results` for the published aggregates and `make tables` to regenerate the reader table from its dated sources.
- The demonstration generator is independent. Use `make scaffold SCAFFOLD_ROOT=/path/to/empty-directory` only in a new directory.

## Research and release rules

Split before building labels. Keep execution and benchmark costs matched. Do not change thresholds or select parameters from observed test results. Use only dates after December 29, 2026 for the separate relative-price experiment. Keep credentials, patches, Yahoo bars, per-bar traces, trained models and local caches out of Git and release assets.

Publish aggregate evidence with the input fingerprint, clean source revision, package versions and platform. Never replace a reference table with a rolling result. Run the release check before a manual Kaggle refresh, then verify the default public ZIP against the tagged Git tree. No weekly import is necessary.

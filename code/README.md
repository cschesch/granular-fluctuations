# Code

See the [main README](../README.md) for installation and the full run.
Use these commands from the repository root with the Python environment activated.

| Command | Analyses |
| --- | --- |
| `make -C code PYTHON=python applications` | Empirical applications, figures and tables |
| `make -C code PYTHON=python variations` | Great Moderation and Atalay elasticity exercises |
| `make -C code PYTHON=python simulations` | Inference and GIV Monte Carlo |
| `make -C code PYTHON=python empirical` | Grouping comparisons and Compustat appendix |

`run_replication.py` runs the sections. Source-specific code lives in
`applications/`. Shared grouping and estimation are in `mgp_core.py`, and
inference is in `gradient_bootstrap.py`. See [numerical methods](NUMERICAL_METHODS.md)
for the solver formulations and [exhibits](EXHIBITS.md) for output producers.

LPT preserves panel order within equal-size ties and selects the lowest-index
bucket when loads tie. Bootstrap intervals use 999 draws and type-6 quantiles.
Inference simulations use 1,000 panels per design. Subsampling keeps up to 999
evenly spaced overlapping windows of length `floor(T^(2/3))`.

`run_factor_count_tests.py` fits Gaussian LR, Hayakawa RLS and ADF J to the same
grouped panels. Tests with insufficient observations for the weighting matrix
are left blank.

## Checks

- `make -C code PYTHON=python verify` checks the bundled file hashes.
- `output/run_report.json` lists completed, skipped and failed analyses.
- `make -C code PYTHON=python check-results` checks selected public estimates
  against fixed references and fails on missing results or discrepancies.

Use `make -C code PYTHON=python test` for tests or `make -C code PYTHON=python smoke`
for a small synthetic run. `python code/check_public_results.py` rebuilds the
three public reference estimates in a temporary checkout.

Figures, tables and text results go to `output/`. Prepared data, estimates and
checkpoints go to `code/.cache/`.

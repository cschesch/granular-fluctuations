# Code

See the [main README](../README.md) for installation and the full replication.
Run commands below from the repository root with the environment activated.

## Sections

| Command | Analyses |
| --- | --- |
| `make -C code PYTHON=python applications` | Empirical applications, application figures and tables |
| `make -C code PYTHON=python variations` | Volatility and Atalay elasticity exercises |
| `make -C code PYTHON=python simulations` | Inference and GIV Monte Carlo experiments |
| `make -C code PYTHON=python empirical` | Grouping comparison and Compustat appendix results |

The empirical section first rebuilds the quarterly Compustat results it needs
when the data are available. The `all` target runs all sections in the required
order. To inspect a section:

```sh
python code/run_replication.py simulations --plan
```

Quarterly Compustat sales and labor productivity use 100 growth observations
from 2000Q1 through 2024Q4, with fixed 1999Q4 sales weights. The Welburn application
uses the same quarterly sales cohort and initial quarter. These applications and
their diagnostics share `COMPUSTAT_LAST_QUARTER` in `wrds_inputs.py`.

Each run records completed, skipped and failed analyses, reasons, selected input
files, command logs and timings in `output/run_report.json`. The report is updated
as execution progresses, with a copy beside each run's logs. Use `--strict` to
fail on unavailable analyses. Missing table entries are dashes or empty cells,
not estimated zeros. A completed run has not necessarily reproduced reference
numbers; check those separately below.

Paper WRDS filenames are pinned beside each source. Explicitly select newer
local exports with `python code/run_replication.py --inputs latest`; their paths
and checksums are recorded. Such a run is not a replication of the pinned inputs.

LPT preserves panel order within equal-size ties and selects the lowest-index
bucket when bucket loads tie.

Production bootstrap intervals use 999 draws and type-6 quantiles. The inference simulations
retain 1,000 simulated panels per design. Subsampling uses overlapping windows
of length floor(T^(2/3)) and keeps at most 999 evenly spaced windows.

## Modules

`run_replication.py` runs the analyses. Source preparation and analysis live in
`applications/`; `applications/registry.py` lists independent panel applications.
`applications/common.py` and `applications/networks.py` contain shared estimators.

`mgp_core.py` provides panel preparation, grouping and estimation helpers;
`gradient_bootstrap.py` provides inference. `fast_mgp.py` and `mgp_kernels.py`
implement batched numerical solvers. `network_solver.py` wraps the shared Octave
model solver. Source-specific MATLAB exporters sit beside their applications.

`run_inference_mc.py` and `run_grouped_giv_mc.py` run the simulations.
`plot_*.py` and `build_*.py` produce figures and tables; `plot_style.py` contains
plotting helpers. See [the output map](EXHIBITS.md).

## Tests

```sh
make -C code PYTHON=python test              # all discovered test modules
make -C code PYTHON=python test-fast         # no licensed data or external tools
make -C code PYTHON=python test-numerical    # numerical solver cross-checks
make -C code PYTHON=python test-integration  # source-specific checks
make -C code PYTHON=python smoke            # small synthetic pipeline
```

Tests are discovered from `tests/test_*.py` and run in temporary copies. Missing
integration inputs produce explicit skips. `python code/run_tests.py --list`
lists the groups. Reports are saved under `code/.cache/`. Smoke settings are
deliberately smaller than the paper settings and never replace paper estimates.

## Three separate checks

- **File integrity:** `make -C code PYTHON=python verify` checks the bundled
  files listed in `SHA256SUMS`. Additional user-supplied data are allowed.
- **Run completeness:** inspect `output/run_report.json`; `make -C code
  PYTHON=python check` checks that the required figure/table files exist and
  reports completeness. `strict` fails if requested analyses are unavailable.
- **Numerical agreement:** `make -C code PYTHON=python check-results` compares
  selected public-data estimates with fixed references and stated tolerances.
  `python code/check_results.py --strict` also fails if any reference result is
  unavailable. References are in `reference_results.json`, separate from new runs.

`python code/check_public_results.py` rebuilds the three public reference
applications in a temporary checkout, verifies their input hashes and runs the
strict numerical check with 999 bootstrap draws. The reference comparisons
cover point estimates and sample dimensions.

## Generated files

Figures, tables, text records and run reports are written to `output/`. Prepared data,
estimates, logs and checkpoints are stored in `code/.cache/`. These folders
are created automatically and are ignored by Git.

Clean-panel caches are keyed by input-file hashes and cleaning versions.
Derivative solves retry the same draw with general SDP solvers when needed.
An unresolved solve stops the affected analysis before confidence intervals are
computed. Bootstrap checkpoints resume only validated draws; older checkpoints
without solver-success metadata are recomputed. Clean-panel caches are retained.
M-sweep redraws also validate the inference version; plotting-only edits do not
invalidate estimates. Retired research results belong in `archive/`, outside the
active caches. Stella preserves replaced results under `archive/stella_results/`.

## Factor-count figure

`run_factor_count_tests.py` reconstructs each available application's ten
grouped series from the application inputs. It fits Gaussian LR, Hayakawa RLS,
and ADF J to the same observations. A test whose weighting matrix cannot be
estimated is left blank. Each fit is cached by the grouped observations,
numerical code and optimizer settings. To refit after running the applications:

```sh
python code/run_factor_count_tests.py --force
python code/plot_factor_count_overview.py
```

The default uses 128 ML starts and 64 ADF starts. The figure reads
`code/.cache/run_outputs/factor_count_tests_summary.csv`. The text record counts
Gaussian LR rank rejections across the available applications.

## Numbers quoted in the paper

Text records in `output/` contain the prose-only calculations. See the
[output map](EXHIBITS.md#numbers-quoted-in-the-paper) for their producers.
Each run also retains the command logs under `code/.cache/run_outputs/logs/`.
The paths to those logs and the text records appear in `output/run_report.json`.

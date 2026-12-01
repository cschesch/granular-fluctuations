# Figures and tables

This table maps the paper's figures and tables to output files and producer
modules. All output paths are relative to the repository root.

From the repository root, run `make -C code PYTHON=python all`, or use the
section commands in [Code](README.md). Individual modules run with
`python -m MODULE` from `code/`; plotting modules may require estimates
produced by earlier steps. Files listed below are written under `output/`.

| Figure/table | Description | Output file | Producer module |
| --- | --- | --- | --- |
| Figure 1 | Granularity across applications | `figure1.pdf` | `plot_expanded_applications` |
| Figure 2 | Compustat LPT buckets | `lpt_compustat_qtr.pdf` | `applications.compustat.run_compustat_quarterly` |
| Figure 3 | Homoskedastic versus heteroskedastic bounds | `figure1_hmgp.pdf` | `build_homoskedastic_applications_table` |
| Figure 4 | Atalay elasticity profiles | `atalay_elasticity_profile.pdf` | `applications.atalay.run_atalay_elasticity_profile` |
| Figure 5 | Factor-rank lower bounds | `factor_count_overview.pdf` | `plot_factor_count_overview` |
| Table A.1 | Application estimates and sample definitions | `table_applications_vertical.tex` | `build_applications_vertical` |
| Figure A.1 | Foerster influence-weight LPT buckets | `lpt_foerster_net_M10.pdf` | `applications.foerster.run_foerster_epsilon` |
| Figure A.2 | Sensitivity to group count | `msweep_combined.pdf` | `plot_m_sweep` |
| Table A.2 | Matched Foerster comparison | `table_foerster_matched_tabular.tex` | `applications.foerster.run_foerster_matched_comparison` |
| Table A.3 | Stella input moments | `table_stella_input_moments.tex` | `applications.stella.audit_stella_input_moments` |
| Table A.4 | Welburn input moments | `welburn_input_moments.tex` | `applications.welburn.build_welburn_moments` |
| Figure A.3 | Atalay calibration: one-factor estimate and factor-free ceiling | `atalay_surface_comparison.pdf` | `applications.atalay.run_atalay_elasticity_surface` |
| Figure D.1 | Confidence-limit coverage | `mc_new_coverage.pdf` | `plot_inference_mc` |
| Figure D.2 | Sampling distributions | `mc_new_limit_law.pdf` | `plot_inference_mc` |
| Figure D.3 | Finite-sample bias | `mc_new_bias.pdf` | `plot_inference_mc` |
| Figure D.4 | Coverage across simulation designs | `mc_new_designs.pdf` | `plot_inference_mc` |
| Table D.1 | Simulation estimates and coverage | `table_mc_new_tabular.tex` | `plot_inference_mc` |
| Figure D.5 | Near-optimality tolerance | `mc_new_delta.pdf` | `plot_inference_mc` |
| Figure D.6 | Compustat confidence intervals | `mc_new_compustat_intervals.pdf` | `plot_inference_mc` |
| Table D.2 | Alternative grouping schemes | `table_grouping_schemes_mc_new_tabular.tex` | `run_grouping_schemes` |
| Figure D.7 | Tightness under Gaussian factors | `mc_new_tightness.pdf` | `plot_inference_tightness` |
| Table E.1 | Homoskedastic application estimates | `table_applications_homoskedastic.tex` | `build_homoskedastic_applications_table` |
| Figure E.1 | Within-industry dependence | `compustat_industry_dependence_ci.pdf` | `applications.compustat.run_compustat_industry_ci` |
| Table E.2 | Idiosyncratic covariance budgets | `table_sales_covariance_budget_tabular.tex` | `applications.compustat.run_sales_covariance_budget_table` |
| Table F.1 | GIV simulation estimates | `table_grouped_giv_mc_combined_tabular.tex` | `run_grouped_giv_mc` |

Figures B.1 and C.1 are drawn directly in the manuscript and have no external
generated file. `run_inference_mc` produces the simulation estimates used by
`plot_inference_mc`; `plot_inference_tightness` computes its own population grid.

## Upstream code

The producer modules above also use the following preparation, estimation and
validation code. These dependencies remain part of the exhibit pipeline even
when they do not write a manuscript figure or table themselves.

| Code | Exhibits supported |
| --- | --- |
| `applications/` panel loaders, `registry.py`, `run_panels.py`, `run_multi_source.py` | Figure 1, Figure 3, Figure 5, Table A.1, Figure A.2 and Table E.1 |
| `applications/carvalho_gabaix/run_original.py` | Original 77-sector Carvalho–Gabaix results in those application exhibits; 1961–2005 innovations and fixed 1960 weights |
| `run_sector_output_baseline.py` | Sector-TFP benchmark in the application exhibits |
| Network application preparation, calibration, source audits and MATLAB exporters | Network rows in the application exhibits, Figures A.1 and A.3, and Tables A.2–A.4 |
| `applications/stella/build_stella_x12.py` | X-12 engine used to prepare Stella sales for the application exhibits and Table A.3 |
| `applications/bls_cpi/build_*.py`, `check_cpi_sanity.py` | CPI panel construction and aggregation checks for the application exhibits |
| `applications/compustat/`, `applications/volatility/` | Compustat and volatility exhibits listed above, including shared input preparation |
| `mgp_core.py`, `mgp_kernels.py`, `fast_mgp.py`, `near_optimal.py`, `mosek_face.py`, `gradient_bootstrap.py`, `factor_rank.py`, `network_solver.py`, `network_dynamic_solver.m` | Shared estimation and inference |
| `inference_mc.py`, `run_inference_mc.py`, `find_nonregular_zipf_population.py`, `mc_regularity_audit.py`, `compare_grouping_tolerance.py`, `grouping_schemes.py`, `grouped_giv*.py` | Simulation and grouping exhibits in Appendices D and F |
| `project_paths.py`, `wrds_inputs.py`, `plot_style.py`, `run_replication.py`, `paper_outputs.py`, `Makefile` | Shared paths, inputs, plotting and reproduction commands |
| `tests/`, `run_tests.py`, `smoke.py`, `check_results.py`, `check_public_results.py`, `verify_release.py` | Tests, reference-result checks and release validation for the exhibit pipeline |

Acquisition scripts under `data/` preserve the inputs used by these applications;
deposited third-party source code remains with its original data.


## Numbers quoted in the paper

| Output file | Results | Producer module |
| --- | --- | --- |
| `aggregate_growth_comparisons.txt` | Fit to raw bank lending, exports and world GDP, and coverage of the raw totals | `applications.report_aggregate_comparisons` |
| `forbes_aggregate_comparison.txt` | Average share of individual Forbes wealth-return variance explained by the aggregate | `run_multi_source` |
| `compustat_sales_robustness.txt` | Fit to raw sales, winsorization sensitivity and covariance restrictions | `applications.compustat.report_sales_robustness` |
| `carvalho_gabaix_levels.txt` | Fixed and annual shock recovery, and measured TFP | `applications.carvalho_gabaix.run_original` |
| `carvalho_gabaix_moderation.txt` | Observed, model-implied and granular variance declines | `applications.carvalho_gabaix.run_moderation` |
| `acemoglu_network_robustness.txt` | Matched sectors and the two manufacturing-industry sensitivity checks | `applications.acemoglu.run_acemoglu2012_bea1992` |
| `atalay_elasticity_profile.txt` | Ceilings and one-factor estimates at the calibrations discussed in the text | `applications.atalay.run_atalay_elasticity_profile` |
| `factor_count_text_results.txt` | Gaussian likelihood-ratio rejection counts | `run_factor_count_tests` |
| `inference_mc_text_results.txt` | Coverage, bias and near-optimality tolerance diagnostics | `plot_inference_mc` |
| `compustat_inference_text_results.txt` | Confidence intervals and estimated first-order bias for sales | `plot_inference_mc` |
| `grouping_text_results.txt` | Effective sample size and changes in precision from grouping | `run_grouping_schemes` |
| `grouped_giv_text_results.txt` | Simulated detection, bias and coverage results for GIV | `run_grouped_giv_mc` |

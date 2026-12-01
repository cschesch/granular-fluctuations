"""Reproduce the quarterly-sales robustness checks quoted in the manuscript."""

from argparse import Namespace

import cvxpy as cp
import numpy as np
import pandas as pd

from applications.compustat.run_compustat_quarterly import load_compustat_panel
from mgp_core import (
    OUTPUT_DIR,
    RUN_OUTPUT_CACHE,
    build_lpt_grouped_data,
    mgp_share,
    remove_periodic_means,
    sample_cov,
    standardize_panel,
)
from wrds_inputs import COMPUSTAT_LAST_QUARTER, wrds_path


def spectral_ceiling(covariance, weights, kappa):
    """Solve the grouped spectral relaxation for a fixed correlation budget."""
    candidate = cp.Variable(covariance.shape, symmetric=True)
    diagonal = cp.diag(cp.Variable(len(weights), nonneg=True))
    constraints = [
        candidate >> 0,
        covariance - candidate >> 0,
        candidate - diagonal >> 0,
        kappa * diagonal - candidate >> 0,
    ]
    problem = cp.Problem(cp.Maximize(cp.quad_form(weights, candidate)), constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-10, tol_feas=1e-10, tol_gap_rel=1e-10)
    if problem.status != cp.OPTIMAL:
        raise ValueError(f"Spectral bound solve returned {problem.status}")
    if min(np.linalg.eigvalsh(c.args[0].value).min() for c in constraints) < -1e-7:
        raise ValueError("Spectral bound solve returned an infeasible covariance")
    return problem.value / (weights @ covariance @ weights)


def main():
    panel = load_compustat_panel(Namespace(
        compustat_csv=wrds_path("compustat_quarterly_sales"),
        last_date=COMPUSTAT_LAST_QUARTER, T=100, coverage_threshold=.8,
    ))
    shares = (panel.sizes / panel.sizes.sum()).to_numpy()
    dates = panel.wide.columns
    raw = panel.panel.loc[panel.start_date:panel.last_date]
    growth = raw.saleq_logdiff.unstack("datadate").reindex_like(panel.wide)
    seasonal = remove_periodic_means(growth, 4)
    np.testing.assert_allclose(standardize_panel(seasonal), panel.wide, atol=1e-14)

    grouped, _, _, grouping = build_lpt_grouped_data(panel.wide.to_numpy(), shares, 10)
    baseline = mgp_share(grouped, "CLARABEL")["mgp_share"]
    lines = [
        "Quarterly Compustat sales robustness",
        f"{len(shares)} firms, {panel.start_date}–{panel.last_date}, "
        f"initial sales in {panel.weight_date}, 10 groups",
        "",
        "Ceiling by pooled winsorization cutoff (same firms and LPT partition)",
    ]
    for tail in (0., .01, .10):
        x = (grouping @ standardize_panel(seasonal, q=tail).to_numpy()).T
        point = mgp_share(x, "CLARABEL")["mgp_share"]
        lines.append(f"{tail:.0%} clipped in each tail: {point:.6%}")

    # Match the dates and seasonal adjustment of the baseline aggregate. Use
    # the raw levels to form the two totals before taking log differences.
    balanced_sales = raw.saleq.unstack("datadate").reindex_like(panel.wide)
    balanced_lagged = raw.lagged_saleq.unstack("datadate").reindex_like(panel.wide)
    all_sales = panel.full_sales_by_date.sort_index()
    baseline_growth = pd.Series(shares @ panel.wide.to_numpy(), index=dates)
    lines += ["", "Correlation of fixed-weight growth with seasonally adjusted total growth"]
    for label, growth in (
        ("Same balanced cohort", np.log(balanced_sales.sum() / balanced_lagged.sum())),
        ("All eligible firms", np.log(all_sales / all_sales.shift()).reindex(dates)),
    ):
        adjusted = remove_periodic_means(growth.to_frame().T, 4).iloc[0]
        lines.append(f"{label}: {baseline_growth.corr(adjusted):.8f}")

    # Work with bucket averages and scale by a typical unit variance for the
    # SDP solver. The normalized variance share is invariant to both rescalings.
    bucket_weights = grouping.sum(axis=1)
    reference_variance = np.median(panel.wide.var(axis=1, ddof=1))
    covariance = sample_cov(grouped) / np.outer(bucket_weights, bucket_weights) / reference_variance
    summary = pd.read_pickle(RUN_OUTPUT_CACHE / "compustat_qtr_summary.pkl").iloc[0]
    np.testing.assert_allclose(summary.aggregate_variance, sample_cov(grouped).sum(), rtol=1e-10)
    np.testing.assert_allclose(summary.mgp_share, baseline, atol=1e-6, rtol=0)
    ucl = summary.moving_block_gradient_bootstrap_p95
    lines += ["", "Bounds allowing a budget for absolute idiosyncratic correlations"]
    for delta in (.20, .30, .50):
        kappa = (1 + delta) / (1 - delta)
        line = f"delta={delta:.2f}: inflated ceiling {kappa * baseline:.6%}"
        if delta == .20:
            line += f", inflated 95% upper limit {kappa * ucl:.6%}"
        else:
            line += f", reoptimized ceiling {spectral_ceiling(covariance, bucket_weights, kappa):.6%}"
        lines.append(line)
    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "compustat_sales_robustness.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Point estimates allowing unrestricted dependence within NAICS clusters.

Retains the headline quarterly nominal-sales panel and cleaning. Collapse the
fixed company-code clusters using size weights, then run squared-industry-size
LPT and the ordinary grouped MGP. The classification comes from fixed company
header codes, which are distinct from point-in-time classifications.
"""
from __future__ import annotations

from wrds_inputs import wrds_path, COMPUSTAT_LAST_QUARTER

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from applications.compustat import run_compustat_quarterly as quarterly
from mgp_core import (RUN_OUTPUT_CACHE, atomic_write_pickle,
                      build_lpt_grouped_data, mgp_share)

PREFIX = "compustat_industry_dependence"
M = 10


def fixed_industries(panel, csv: Path):
    raw = pd.read_csv(csv, usecols=["gvkey", "datacqtr", "sic", "naics", "loc", "fic"],
                      dtype={"gvkey": str, "sic": str, "naics": str})
    raw["gvkey"] = raw.gvkey.str.zfill(6)
    raw["quarter"] = pd.PeriodIndex(raw.datacqtr, freq="Q")
    raw = raw[raw["loc"].eq("USA") & raw.fic.eq("USA")
              & raw.gvkey.isin(panel.wide.index)
              & raw.quarter.eq(panel.weight_date)]
    raw = raw.drop_duplicates(["quarter", "gvkey"], keep="last").copy()
    for field in ("sic", "naics"):
        raw[field] = raw[field].str.strip().replace("", pd.NA)
        assert raw[field].dropna().str.fullmatch(r"\d+").all()
    fixed = raw.set_index("gvkey").reindex(panel.wide.index)
    assert fixed[["sic", "naics"]].notna().all().all()
    fixed["sic"] = fixed.sic.str.zfill(4)
    return fixed


def cluster_grouping(y: np.ndarray, shares: np.ndarray, labels: pd.Series):
    """Collapse industries, then LPT on their total squared size shares."""
    codes, names = pd.factorize(labels, sort=True)
    k = len(names)
    assert k >= M and (codes >= 0).all()
    incidence = np.eye(k)[codes].T
    industry_shares = incidence @ shares
    industry_contributions = (incidence * shares) @ y
    industry_growth = industry_contributions / industry_shares[:, None]
    x, _, _, grouping = build_lpt_grouped_data(industry_growth, industry_shares, M)
    # Validate two-stage aggregation against applying the composite map to firms.
    composite = (grouping / industry_shares[None, :]) @ (incidence * shares)
    assert np.allclose(x, y.T @ composite.T, atol=1e-13, rtol=1e-12)
    assert np.allclose(x.sum(axis=1), shares @ y, atol=1e-13, rtol=1e-12)
    assert (np.count_nonzero(composite, axis=0) == 1).all()
    firm_bucket = composite.argmax(axis=0)
    for c in range(k):
        assert np.unique(firm_bucket[codes == c]).size == 1, "industry split across buckets"
    return x, k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", default="CLARABEL")
    args = parser.parse_args()
    csv = wrds_path("compustat_quarterly_sales")
    panel = quarterly.load_compustat_panel(argparse.Namespace(
        compustat_csv=csv, last_date=COMPUSTAT_LAST_QUARTER, T=100, coverage_threshold=0.8))
    shares = (panel.sizes / panel.sizes.sum()).to_numpy(float)
    y = panel.wide.to_numpy(float)
    y = y - y.mean()
    fixed = fixed_industries(panel, csv)
    assert (fixed.sic.astype(int).to_numpy() ==
            panel.panel.loc[panel.start_date].reindex(panel.wide.index).sic.to_numpy()).all()
    naics_sector = fixed.naics.str[:2].replace(
        {"31": "31-33", "32": "31-33", "33": "31-33",
         "44": "44-45", "45": "44-45", "48": "48-49", "49": "48-49"})
    specifications = [("naics2", "NAICS, 2-digit sectors", naics_sector)]
    specifications += [(f"naics{digits}", f"NAICS, {digits} digits", fixed.naics.str[:digits])
                       for digits in (3, 4, 5, 6)]
    baseline_x, _, _, _ = build_lpt_grouped_data(y, shares, M)
    baseline = mgp_share(baseline_x, args.solver)
    cached = pd.read_pickle(RUN_OUTPUT_CACHE / "compustat_qtr_summary.pkl").iloc[0]
    assert abs(baseline["mgp_share"] - cached.mgp_share) < 1e-7
    rows = [dict(key="firms", label="Independent firms (baseline)", clusters=len(shares), **baseline)]
    grouped_panels = {"firms": baseline_x}
    for key, label, labels in specifications:
        x, clusters = cluster_grouping(y, shares, labels)
        estimate = mgp_share(x, args.solver)
        assert abs(estimate["aggregate_variance"] - baseline["aggregate_variance"]) < 1e-12
        rows.append(dict(key=key, label=label, clusters=clusters, **estimate))
        grouped_panels[key] = x
    result = pd.DataFrame(rows)
    result["N"] = len(shares); result["T"] = y.shape[1]; result["M"] = M
    result["start_date"] = str(panel.start_date); result["last_date"] = str(panel.last_date)
    result["weight_date"] = str(panel.weight_date)
    atomic_write_pickle(result, RUN_OUTPUT_CACHE / f"{PREFIX}_summary.pkl")
    atomic_write_pickle(grouped_panels, RUN_OUTPUT_CACHE / f"{PREFIX}_panels.pkl")
    print(result[["label", "clusters", "mgp_share"]].to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot and tabulate homoskedastic and heteroskedastic application bounds.

Preserves the main table's metadata and heteroskedastic estimates. The figure
contains 43 applications; the two additional annual Compustat rows use the
same hMGP implementation and 999-draw inference.
"""
import hashlib
import numpy as np
import pandas as pd

import build_applications_vertical as vertical
import run_homoskedastic_mgp as hom
from applications.figure_layout import format_application_rows, format_share_axis, hierarchy_positions
from mgp_core import atomic_write_pickle
from applications.registry import PANEL_ENTITIES

OUT = vertical.OUT
CACHE = vertical.CACHE
STEM = "table_applications_homoskedastic"
ANNUAL_COMPUSTAT = {
    "Sales (annual)": ("compustat_ann_sales", "compustat_annual_sale"),
    "Productivity (annual)": ("compustat_ann_tfp", "compustat_annual_tfp"),
}
ENTITY_ITEMS = {entity: item for item, entity in PANEL_ENTITIES.items()}
FIGURE_ITEMS = {application: ENTITY_ITEMS[entity]
                for application, entity in vertical.ADDITIONAL_ENTITIES.items()}
FIGURE_ITEMS.update({
    "Sales (quarterly)": "Sales",
    "Productivity (quarterly)": "Productivity",
    "Stock returns": "Stocks",
    "Billionaire wealth": "Forbes Billionaires",
    "Consumer prices": "Price by item",
    "Sector employment": "Employment by sector",
})


def figure_item(application):
    """Join by application identity; figure and table orders are independent."""
    return FIGURE_ITEMS.get(application, application.replace("--", "–"))


def plot(figure, estimates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    positions, headings, ymax = hierarchy_positions()
    fig, ax = plt.subplots(figsize=(10, 12.5))
    for item, row in figure.iterrows():
        if not np.isfinite(row.estimate):
            continue
        position = positions[item]
        lower, upper = 100 * row.low, 100 * row.high
        if np.isfinite(lower) and np.isfinite(upper):
            ax.hlines(position - .13, 0, max(0, lower), color="#B9D9EE", lw=2, zorder=2)
            ax.hlines(position - .13, lower, upper, color="#1f77b4", lw=2, zorder=3)
        ax.plot(100 * row.estimate, position - .13, "o", color="#1f77b4", ms=5, zorder=4)
        if item in estimates.index and np.isfinite(estimates.at[item, "hmgp"]):
            estimate = estimates.loc[item]
            if np.isfinite(estimate.h_lo) and np.isfinite(estimate.h_hi):
                lower, upper = 100 * max(0, estimate.h_lo), 100 * min(1, estimate.h_hi)
                ax.hlines(position + .13, 0, lower, color="#C7E9C0", lw=2, zorder=2)
                ax.hlines(position + .13, lower, upper, color="#2ca02c", lw=2, zorder=3)
            ax.plot(100 * min(1, estimate.hmgp), position + .13, "s",
                    color="#2ca02c", ms=5, zorder=4)
        if np.isfinite(row.homoskedastic):
            ax.plot(min(100, 100 * row.homoskedastic), position, "D",
                    color="#d62728", ms=5.4, clip_on=False, zorder=5)

    format_application_rows(ax, positions, headings, ymax)
    format_share_axis(ax)
    ax.legend(handles=[
        Line2D([0], [0], marker="D", color="#d62728", lw=0, markersize=5.4,
               label="Naive estimate"),
        Line2D([0], [0], marker="o", color="#1f77b4", lw=2, markersize=5,
               label="Heteroskedastic ceiling"),
        Line2D([0], [0], marker="s", color="#2ca02c", lw=2, markersize=5,
               label="Homoskedastic ceiling"),
    ], loc="upper right", frameon=True, framealpha=.95, edgecolor="0.75",
       facecolor="white", borderpad=.55, fontsize=11.5)
    fig.subplots_adjust(left=.215, right=.98, top=.988, bottom=.055)
    fig.savefig(OUT / "figure1_hmgp.pdf", dpi=190, facecolor="white", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def main():
    metadata = pd.read_csv(CACHE / "table_applications_vertical_data.csv")
    figure = pd.read_csv(CACHE / "applications_coefficients_expanded_data.csv").set_index("item")
    estimates = pd.read_csv(CACHE / "hmgp_figure1_data.csv").set_index("item")
    joined = []
    annual_path = CACHE / "hmgp_annual_compustat_table.pkl"
    annual = pd.read_pickle(annual_path) if annual_path.exists() else {}
    for section, applications in vertical.SECTIONS:
        for application in applications:
            selected = metadata[metadata.application.eq(application)]
            assert len(selected) == 1, application
            row = selected.iloc[0].to_dict()
            if pd.isna(row["estimate"]):
                joined.append(dict(row, homoskedastic_estimate=np.nan, homoskedastic_ucl95=np.nan))
                continue
            if application not in ANNUAL_COMPUSTAT:
                item = figure_item(application)
                q = estimates.loc[item]
                original = figure.loc[item]
                assert np.isclose(row["estimate"], original.estimate, atol=1e-12)
                assert np.isclose(row["ci_high"], original.high, atol=1e-12)
            else:
                prefix, clean = ANNUAL_COMPUSTAT[application]
                inputs = hom.core_panel(prefix, clean)
                signature = hashlib.sha256(inputs[0].tobytes() + inputs[1].tobytes()).hexdigest()
                if application not in annual or annual[application].get("input_fingerprint") != signature:
                    annual[application] = hom.hmgp(*inputs, seed=20260916)
                    annual[application]["input_fingerprint"] = signature
                    atomic_write_pickle(annual, annual_path)
                q = pd.Series(annual[application])
            assert tuple(int(row[c]) for c in ("N", "T", "M")) == tuple(int(q[c]) for c in ("N", "T", "M")), application
            row.update(homoskedastic_estimate=float(q.hmgp), homoskedastic_ucl95=float(q.h_hi))
            assert row["homoskedastic_estimate"] <= row["estimate"] + 1e-7, application
            joined.append(row)
    table = pd.DataFrame(joined)
    assert len(table) == len(metadata) == sum(len(items) for _, items in vertical.SECTIONS)
    atomic_write_pickle(table, CACHE / f"{STEM}_summary.pkl")
    lines = ["% Generated by code/build_homoskedastic_applications_table.py. Do not edit.",
             r"{\setlength{\tabcolsep}{3pt}%", r"\renewcommand{\arraystretch}{1.0}%",
             r"\begin{tabular}{@{}lllcr@{--}lrrrr@{}}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{} & \multicolumn{2}{c}{Heteroskedastic} & \multicolumn{2}{c}{Homoskedastic} \\",
             r"\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r"Outcome & Unit & Source & Freq. & \multicolumn{2}{c}{Sample} & $\hat{\tilde\gamma}$ & 95\% UCL & $\hat{\tilde\gamma}$ & 95\% UCL \\",
             r"\midrule"]
    for section, applications in vertical.SECTIONS:
        lines += [r"\addlinespace[2pt]", rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{section}}}}} \\"]
        for application in applications:
            row = table[table.application.eq(application)].iloc[0]
            cells = [vertical.fmt_text(row.outcome).replace("CO2", r"CO$_2$"),
                     vertical.fmt_text(row.unit), vertical.fmt_text(row.source),
                     vertical.fmt_text(row.frequency), vertical.split_sample(row["sample"]),
                     vertical.fmt_ceiling(row.estimate), vertical.fmt_ucl(row.ci_high),
                     vertical.fmt_ceiling(row.homoskedastic_estimate), vertical.fmt_ucl(row.homoskedastic_ucl95)]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}"]
    (OUT / f"{STEM}.tex").write_text("\n".join(lines)+"\n")
    plot(figure, estimates)
    print(table[["application", "estimate", "ci_high", "homoskedastic_estimate", "homoskedastic_ucl95"]].to_string(index=False))


if __name__ == "__main__":
    main()

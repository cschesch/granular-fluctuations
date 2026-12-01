#!/usr/bin/env python3
"""Three-test factor-count overview on fixed-M=10 application inputs."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from mgp_core import ROOT, RUN_OUTPUT_CACHE
from applications.figure_layout import HIERARCHY, hierarchy_positions, format_application_rows


OUT = ROOT / "output"
SUMMARY = RUN_OUTPUT_CACHE / "factor_count_tests_summary.csv"
METHODS = (
    ('gaussian_lr', 'Gaussian LR', '^'),
    ('hayakawa_rls', 'Hayakawa RLS', 'v'),
    ('adf_j', 'ADF J', 'o'),
)


def application_rows(comparison: pd.DataFrame) -> list[dict[str, object]]:
    """Select valid current test results and their display upper median.

    This helper deliberately does not consult the legacy ADF-only summary.
    Availability belongs to each new test, not to an application-wide status.
    """
    required = {'section', 'item', 'M', 'method', 'factor_count', 'status'}
    missing = required - set(comparison.columns)
    if missing:
        raise ValueError(f'Missing factor-count columns: {sorted(missing)}')
    comparison = comparison.copy()
    comparison['item'] = comparison['item'].replace({
        'Herskovic et al. (2020), Schur shocks': 'Herskovic et al. (2020)',
        'Herskovic et al. (2020), reported links': 'Herskovic et al. (2020)',
    })
    comparison = comparison.loc[comparison.method.isin([method for method, _, _ in METHODS])]
    if not pd.to_numeric(comparison.M, errors='coerce').eq(10).all():
        raise ValueError('The three-test figure requires M=10 for every result.')
    if comparison.duplicated(['section', 'item', 'method']).any():
        raise ValueError('Duplicate current application/test results.')
    comparison['factor_count'] = pd.to_numeric(comparison.factor_count, errors='coerce')
    valid = comparison.loc[comparison.status.eq('ok') & np.isfinite(comparison.factor_count)]
    if ((valid.factor_count < 0) | (valid.factor_count > 6)).any():
        raise ValueError('Reported factor counts must lie between zero and six.')
    if not np.allclose(valid.factor_count, np.rint(valid.factor_count)):
        raise ValueError('Reported factor counts must be integers.')
    rows = []
    for section, items in HIERARCHY:
        for item in items:
            group = valid.loc[(valid.section == section) & (valid.item == item)]
            counts = dict(zip(group.method, group.factor_count))
            values = np.sort(np.asarray(list(counts.values()), dtype=float))
            rows.append({
                'section': section, 'item': item, 'M': 10, 'counts': counts,
                'band_start': float(values[len(values) // 2]) if len(values) else np.nan,
            })
    return rows


def load_rows(path=SUMMARY) -> list[dict[str, object]]:
    """Read only the current, independently statused M=10 test summary."""
    return application_rows(pd.read_csv(path))


def main() -> None:
    rows = load_rows()
    methods = METHODS
    positions, headings, ymax = hierarchy_positions()
    for row in rows:
        row["y"] = positions[row["item"]]


    fig, ax = plt.subplots(figsize=(10, 12.5))

    for row in rows:
        y = float(row['y'])
        estimate = float(row['band_start'])
        if np.isfinite(estimate):
            # The display band starts at the upper median of available tests.
            ax.hlines(y, estimate, 10, color="#B9D9EE", lw=3.2, zorder=2)
        for method, label, marker in methods:
            if method in row['counts']:
                ax.plot(float(row['counts'][method]), y, marker=marker, color='#1f77b4',
                        linestyle='none', ms=5.2, zorder=5)

    format_application_rows(ax, positions, headings, ymax, fontsize=11.8, heading_x=-.015)

    ax.set_xlim(0, 6.2)
    ax.set_xticks(np.arange(0, 7, 1))
    ax.tick_params(axis="x", labelsize=11.2)
    ax.set_xlabel("Number of common factors", fontsize=12)
    for x in range(1, 6):
        ax.axvline(x, color="0.88" if x % 2 == 0 else "0.92",
                   linestyle="--" if x % 2 == 0 else ":", linewidth=0.72, zorder=0)

    ax.axvline(6, color='#d62728', linestyle='--', linewidth=1.2, zorder=3)
    handles = [Line2D([0],[0],marker=marker,color='#1f77b4',lw=0,markersize=5.8,label=label)
               for method,label,marker in methods]
    handles.append(Line2D([0],[0],color='#d62728',ls='--',lw=1.2,label='Ledermann bound'))
    ax.legend(handles=handles,loc='upper right',ncol=1,
              frameon=True,framealpha=.95,edgecolor='0.75',facecolor='white',
              borderpad=.55,fontsize=10.0,columnspacing=1.2)
    fig.subplots_adjust(left=0.255, right=0.985, top=0.96, bottom=0.055)
    fig.savefig(OUT / "factor_count_overview.pdf", dpi=190, facecolor="white",
                bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    main()

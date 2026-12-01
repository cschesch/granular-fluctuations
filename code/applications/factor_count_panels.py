"""Construct the ten-group observations used in the factor-rank tests."""

from dataclasses import dataclass
import argparse
import re

import numpy as np
import pandas as pd

from applications.figure_layout import HIERARCHY
from applications.registry import innovation_loaders, panel_loaders
from applications.stella.paths import VARIANTS as STELLA_VARIANTS
from mgp_core import align_sizes_to_panel, build_lpt_grouped_data, lpt_buckets
from wrds_inputs import COMPUSTAT_LAST_QUARTER, wrds_path


@dataclass
class Panel:
    section: str
    item: str
    dataset: str
    x: np.ndarray
    n: int

    @property
    def t(self) -> int:
        return int(self.x.shape[0])

    @property
    def m(self) -> int:
        return int(self.x.shape[1])


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def rank_test_m(n: int, t: int) -> int:
    """Use the grouping exercise's M=10, irrespective of time-series length."""
    if int(n) < 10:
        raise ValueError(f'M=10 grouping is unavailable with only N={n} units; do not reduce M.')
    return 10


def grouped_application(section: str, item: str, dataset: str, app, m: int | None = None) -> Panel:
    y, sizes = align_sizes_to_panel(app.y, app.sizes)
    shares = (sizes / sizes.sum()).to_numpy(float)
    required_m = rank_test_m(y.shape[0], y.shape[1])
    if m is not None and int(m) != required_m:
        raise ValueError(f'Factor-count grouping must use M=10, got M={m}.')
    m = required_m
    if getattr(app, "aggregation", "weighted") == "sum":
        y = app.relative_outcomes(y, sizes)
    x, _, _, _ = build_lpt_grouped_data(y.to_numpy(float), shares, m)
    return Panel(section, item, dataset, x, int(y.shape[0]))


def core_panels(available) -> list[Panel]:
    from applications.compustat import run_compustat_quarterly as quarterly
    from applications.bls_ces.panel import load_bls_ces_panel
    from applications.bls_cpi.panel import load_bls_cpi_panel
    from applications.compustat.panel import load_compustat_annual_panel, load_compustat_quarterly_tfp_panel
    from applications.crsp.panel import load_crsp_panel
    from applications.forbes.panel import FORBES_ARCHIVE_DAILY, load_forbes_billionaire_panels

    panels: list[Panel] = []

    if "Sales" in available:
        qargs = argparse.Namespace(
            compustat_csv=wrds_path("compustat_quarterly_sales"),
            last_date=COMPUSTAT_LAST_QUARTER, T=100, coverage_threshold=0.8,
            use_panel_cache=True, refresh_panel_cache=False,
        )
        panel = quarterly.load_compustat_panel(qargs)
        y = panel.wide.to_numpy(dtype=float)
        sizes = panel.sizes.to_numpy(dtype=float)
        x, *_ = build_lpt_grouped_data(y - y.mean(), sizes / sizes.sum(), 10)
        panels.append(Panel("Firms", "Sales", "compustat_quarterly_sales", x, y.shape[0]))
    if "Employment" in available:
        annual_emp = load_compustat_annual_panel("emp", 50, True, False)
        panels.append(grouped_application("Firms", "Employment", "compustat_annual_employment", annual_emp))
    if "Productivity" in available:
        qtfp = load_compustat_quarterly_tfp_panel(100, COMPUSTAT_LAST_QUARTER, True, False)
        panels.append(grouped_application("Firms", "Productivity", "compustat_quarterly_tfp", qtfp))
    if "Stocks" in available:
        crsp = load_crsp_panel(20 * 252, True, False)
        panels.append(grouped_application("Returns", "Stocks", "crsp_daily_returns_rank_M10", crsp))

    use_returns = "Mutual funds" in available
    use_flows = "Mutual fund flows" in available
    if use_returns or use_flows:
        from applications.mutual_funds import run_mutual_fund_applications as mutual
        return_app, flow_app = mutual.load_applications()
        if use_returns:
            panels.append(grouped_application("Returns", "Mutual funds", "mutual_fund_returns", return_app))
        if use_flows:
            panels.append(grouped_application("Financial flows", "Mutual fund flows", flow_app.entity, flow_app))

    if "Forbes Billionaires" in available:
        forbes = load_forbes_billionaire_panels(None, FORBES_ARCHIVE_DAILY, True, False)
        full = next(panel for panel in forbes if panel.name == "forbes_billionaire_wealth_daily_full")
        forbes_panel = grouped_application("Returns", "Forbes Billionaires", "forbes_full", full)
        forbes_panel.dataset = f"forbes_full_M{forbes_panel.m}"
        panels.append(forbes_panel)
    if "Employment by sector" in available:
        bls = load_bls_ces_panel(True, False)
        panels.append(grouped_application("Prices and labor", "Employment by sector", "bls_ces", bls))
    if "Price by item" in available:
        cpi = load_bls_cpi_panel(True, False)
        cpi_panel = grouped_application("Prices and labor", "Price by item", "cpi1967", cpi)
        cpi_panel.dataset = f"cpi1967_M{cpi_panel.m}"
        panels.append(cpi_panel)
    return panels


def loaded_panels(loaders, prefix, available):
    sections = {item: section for section, items in HIERARCHY for item in items}
    panels = []
    for item, loader in loaders.items():
        if item in available:
            app = loader()
            panels.append(grouped_application(sections[item], item, f"{prefix}_{slug(app.entity)}", app))
    return panels


def additional_panels(available) -> list[Panel]:
    return loaded_panels(panel_loaders(), "additional", available)


def innovation_panels(available) -> list[Panel]:
    return loaded_panels(innovation_loaders(), "innovation", available)


def election_panels(available) -> list[Panel]:
    from applications.elections import run_election_applications as election

    jobs = (
        ("Democratic votes by state", "election_presidential_votes_by_state", election.state_application),
        ("Democratic votes by county", "election_presidential_votes_by_county", election.county_application),
    )
    jobs = [job for job in jobs if job[0] in available]
    if not jobs:
        return []
    data = election.read_returns()
    return [grouped_application("Elections", item, dataset, load(data)[0]) for item, dataset, load in jobs]


def network_panels(available) -> list[Panel]:
    from applications.acemoglu.panel import DERIVED as ACEMOGLU_DERIVED
    from applications.atalay import run_atalay_epsilon as atalay
    from applications.foerster import run_foerster_epsilon as foerster
    from applications.herskovic import run_herskovic_firm_network as herskovic
    import run_sector_output_baseline as baseline
    from applications.stella import run_stella_firm_network as stella
    from applications.welburn import welburn_network as welburn

    panels: list[Panel] = []

    if "No I/O network or lags" in available:
        tfp, weights, _ = baseline.load_baseline()
        m_baseline = rank_test_m(len(weights), tfp.shape[1])
        buckets, _ = lpt_buckets(weights**2, m_baseline)
        grouped = tfp.to_numpy(float).T @ baseline.grouping_matrix(weights, buckets).T
        panels.append(Panel("Sector networks", "No I/O network or lags", f"bea_bls_no_network_rank_M{m_baseline}", grouped, len(weights)))

    if "Foerster et al. (2011)" in available:
        f = foerster.load_foerster_epsilon_panel(
            foerster.DEFAULT_EPSILON_CSV, foerster.DEFAULT_WEIGHTS_CSV,
            foerster.DEFAULT_COLUMNS_CSV, 0,
        )
        foerster_panel = grouped_application("Sector networks", "Foerster et al. (2011)", "foerster_net", f, None)
        foerster_panel.dataset = f"foerster_net_M{foerster_panel.m}"
        panels.append(foerster_panel)

    if "Acemoglu et al. (2012)" in available:
        a_panel = pd.read_csv(ACEMOGLU_DERIVED / "bea1992_common_shocks.csv")
        primitive = a_panel.pivot(index="component", columns="year", values="primitive_productivity_shock").sort_index()
        influence = a_panel.groupby("component")["fixed_influence_weight"].first().reindex(primitive.index)
        m_ace = rank_test_m(primitive.shape[0], primitive.shape[1])
        x, _, _, _ = build_lpt_grouped_data(primitive.to_numpy(float), (influence / influence.sum()).to_numpy(float), m_ace)
        panels.append(Panel("Sector networks", "Acemoglu et al. (2012)", f"acemoglu2012_M{m_ace}", x, len(primitive)))


    if "Carvalho–Gabaix (2013)" in available:
        from applications.carvalho_gabaix.run_original import load_original_panel
        primitive, influence = load_original_panel()
        m_cg = rank_test_m(primitive.shape[0], primitive.shape[1])
        x, _, _, _ = build_lpt_grouped_data(primitive.to_numpy(float), (influence / influence.sum()).to_numpy(float), m_cg)
        panels.append(Panel("Sector networks", "Carvalho–Gabaix (2013)", f"carvalho_gabaix_M{m_cg}", x, len(primitive)))

    if "Atalay (2017)" in available:
        a, _ = atalay.load_atalay_panel(atalay.DEFAULT_SHOCKS_CSV, atalay.DEFAULT_NETWORK_V_CSV, 5)
        atalay_panel = grouped_application("Sector networks", "Atalay (2017)", "atalay", a, None)
        atalay_panel.dataset = f"atalay_M{atalay_panel.m}"
        panels.append(atalay_panel)

    for item, calibration, stem in STELLA_VARIANTS:
        if item not in available:
            continue
        ids = stella.load_firm_ids(calibration)
        _, full_shocks, _, _, network_v = stella.load_dynamic_panel(calibration, ids)
        shocks = full_shocks[2:]
        exposures = np.sqrt(np.maximum(np.diag(network_v), 0))
        m_stella = rank_test_m(len(ids), len(shocks))
        x, _, _, _ = build_lpt_grouped_data(shocks.T, exposures / exposures.sum(), m_stella)
        variant = item.rsplit(": ", 1)[-1].lower()
        panels.append(Panel(
            "Firm networks", item,
            f"stella_revtq_{variant}_dynamic_rank_M{m_stella}", x, len(ids),
        ))

    if "Welburn et al. (2020)" in available:
        w_inputs = welburn.build_welburn_inputs()
        m_welburn = rank_test_m(len(w_inputs.ids), len(w_inputs.dates))
        x, _, _, _ = build_lpt_grouped_data(
            w_inputs.outcomes.T, w_inputs.shares, m_welburn,
        )
        panels.append(Panel(
            "Firm networks", "Welburn et al. (2020)",
            f"welburn_cutoff_0135pct_rank_M{m_welburn}", x, len(w_inputs.ids),
        ))

    if "Herskovic et al. (2020)" in available:
        h_inputs = herskovic.build_herskovic_inputs()
        m_herskovic = rank_test_m(len(h_inputs.ids), len(h_inputs.dates))
        x, _, _, _ = build_lpt_grouped_data(
            h_inputs.outcomes.T, h_inputs.shares, m_herskovic,
        )
        panels.append(Panel(
            "Firm networks", "Herskovic et al. (2020)",
            f"herskovic_rank_M{m_herskovic}", x, len(h_inputs.ids),
        ))

    return panels

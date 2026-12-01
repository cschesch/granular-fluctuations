"""Reconstruct sector TFP and Domar weights from BEA–BLS KLEMS accounts."""

import numpy as np
import pandas as pd

from project_paths import ROOT


BEA_DIR = ROOT / "data" / "bea_klems"
BEA_UNDERLYING = BEA_DIR / "KLEMS-Research-Tables-Underlying-Data_0.xlsx"
BEA_TABLES = (
    BEA_DIR
    / "KLEMS-Research-Tables-BEA-BLS-Integrated-Industry-Level-Production-Account-1947-2016_0.xlsx"
)


NOMINAL_QUANTITY_PAIRS = (
    ("ii.", "iiqi.", "intermediate"),
    ("vkit.", "qkit.", "capital_it"),
    ("vksoft.", "qks.", "capital_software"),
    ("vkRD.", "qkrd.", "capital_rd"),
    ("vkart.", "qka.", "capital_art"),
    ("vkoth.", "qko.", "capital_other"),
    ("vlcol.", "qlindexcol_merge.", "labor_college"),
    ("vln.", "qlindexn_merge.", "labor_noncollege"),
)
CAPITAL_COMPONENTS = tuple(x[2] for x in NOMINAL_QUANTITY_PAIRS if x[2].startswith("capital_"))
LABOR_COMPONENTS = tuple(x[2] for x in NOMINAL_QUANTITY_PAIRS if x[2].startswith("labor_"))
# The accounts combine market real estate with imputed owner-occupied housing.
# Exclude the combined series along with the two government sectors.
NON_MARKET_INDUSTRIES = frozenset({"Federal", "State and local", "Real estate"})


def load_bea_panel(include_non_market: bool = False) -> pd.DataFrame:
    """Read and validate the balanced detailed BEA--BLS 1963--2016 panel."""
    d = pd.read_excel(BEA_UNDERLYING, sheet_name="1963-2016", header=1)
    expected = {"yr", "indnum", "Description", "go.", "ii.", "goqi."}
    expected.update(x for pair in NOMINAL_QUANTITY_PAIRS for x in pair[:2])
    missing = sorted(expected.difference(d.columns))
    if missing:
        raise ValueError(f"BEA workbook is missing columns: {missing}")

    numeric = ["yr", "indnum", "go.", "goqi."] + [x for p in NOMINAL_QUANTITY_PAIRS for x in p[:2]]
    for column in dict.fromkeys(numeric):
        d[column] = pd.to_numeric(d[column], errors="raise")
    d["yr"] = d["yr"].astype(int)
    d["indnum"] = d["indnum"].astype(int)
    d = d.sort_values(["indnum", "yr"]).reset_index(drop=True)

    counts = d.groupby("yr", sort=True)["indnum"].nunique()
    if list(counts.index) != list(range(1963, 2017)) or not counts.eq(63).all():
        raise ValueError("Expected a balanced 63-industry panel for every year 1963--2016.")
    if d.duplicated(["yr", "indnum"]).any():
        raise ValueError("Duplicate BEA year-industry rows.")
    quantity_columns = ["goqi."] + [p[1] for p in NOMINAL_QUANTITY_PAIRS]
    if not np.isfinite(d[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite BEA input value.")
    if (d[quantity_columns] <= 0).any(axis=None):
        raise ValueError("KLEMS quantity indexes must be strictly positive.")
    if (d[["go.", "ii."]] <= 0).any(axis=None):
        raise ValueError("Gross output and intermediate inputs must be strictly positive.")

    nominal_inputs = [p[0] for p in NOMINAL_QUANTITY_PAIRS]
    d["nominal_input_sum"] = d[nominal_inputs].sum(axis=1)
    d["nominal_balance_error"] = d["nominal_input_sum"] - d["go."]
    d["nominal_balance_rel_error"] = d["nominal_balance_error"] / d["go."]
    if d["nominal_balance_rel_error"].abs().max() > 2e-6:
        raise ValueError("KLEMS nominal inputs do not reconcile to nominal gross output.")

    d["value_added"] = d["go."] - d["ii."]
    if (d["value_added"] <= 0).any():
        raise ValueError("Industry value added must be positive.")

    if not include_non_market:
        d = d.loc[~d["Description"].astype(str).isin(NON_MARKET_INDUSTRIES)].copy()
        if d["indnum"].nunique() != 60:
            raise ValueError(f"Expected 60 market industries, found {d['indnum'].nunique()}.")
    return d


def reconstruct_tfp(d: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct annual log TFP growth using two-period average cost shares."""
    d = d.sort_values(["indnum", "yr"]).copy()
    group = d.groupby("indnum", sort=False)
    d["output_growth"] = group["goqi."].transform(lambda x: np.log(x).diff())

    contribution_columns: list[str] = []
    for nominal, quantity, label in NOMINAL_QUANTITY_PAIRS:
        share = d[nominal] / d["go."]
        average_share = 0.5 * (share + share.groupby(d["indnum"]).shift(1))
        quantity_growth = group[quantity].transform(lambda x: np.log(x).diff())
        column = f"contribution_{label}"
        d[column] = average_share * quantity_growth
        contribution_columns.append(column)

    d["capital_contribution"] = d[[f"contribution_{x}" for x in CAPITAL_COMPONENTS]].sum(axis=1)
    d["labor_contribution"] = d[[f"contribution_{x}" for x in LABOR_COMPONENTS]].sum(axis=1)
    d["intermediate_contribution"] = d["contribution_intermediate"]
    d["input_contribution"] = d[contribution_columns].sum(axis=1)
    d["tfp_growth"] = d["output_growth"] - d["input_contribution"]

    private_gdp = d.groupby("yr", sort=True)["value_added"].sum()
    d["private_gdp"] = d["yr"].map(private_gdp)
    d["domar_weight"] = d["go."] / d["private_gdp"]
    if (d["domar_weight"] <= 0).any():
        raise ValueError("Domar weights must be positive.")

    growth = d.loc[d["yr"] > d["yr"].min(), "tfp_growth"]
    if growth.isna().any() or not np.isfinite(growth.to_numpy()).all():
        raise ValueError("The balanced panel did not produce complete TFP growth.")
    return d


def validate_against_table_11_1(d_all: pd.DataFrame) -> dict[str, float]:
    """Reconcile reconstructed 1963--2016 average growth with BEA Table 11.1."""
    raw = pd.read_excel(BEA_TABLES, sheet_name="Table11.1", header=None)
    official = raw.iloc[5 : 5 + 63, [0, 1, 3, 4, 5, 6]].copy()
    official.columns = [
        "Description",
        "output_growth",
        "capital_contribution",
        "labor_contribution",
        "intermediate_contribution",
        "tfp_growth",
    ]
    for column in official.columns[1:]:
        official[column] = pd.to_numeric(official[column], errors="raise")

    calculated = (
        d_all.loc[d_all["yr"] > 1963]
        .groupby(["indnum", "Description"], sort=True)[official.columns[1:].tolist()]
        .mean()
        .mul(100.0)
        .reset_index()
    )
    if calculated["Description"].tolist() != official["Description"].tolist():
        raise ValueError("Industry labels do not align with BEA Table 11.1.")
    differences = calculated[official.columns[1:]].to_numpy() - official[official.columns[1:]].to_numpy()
    max_abs = np.max(np.abs(differences), axis=0)
    checks = {f"table11_1_max_abs_{c}": float(v) for c, v in zip(official.columns[1:], max_abs)}
    if max(checks.values()) > 7e-4:
        raise ValueError(f"TFP reconstruction does not reconcile to BEA Table 11.1: {checks}")
    return checks


def build_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Return processed long data, unit-by-time TFP, year-by-unit weights, checks."""
    all_sectors = reconstruct_tfp(load_bea_panel(include_non_market=True))
    checks = validate_against_table_11_1(all_sectors)
    private = reconstruct_tfp(load_bea_panel(include_non_market=False))
    checks["nominal_balance_max_abs_relative"] = float(private["nominal_balance_rel_error"].abs().max())

    tfp = (
        private.loc[private["yr"] >= 1964]
        .pivot(index="indnum", columns="yr", values="tfp_growth")
        .sort_index()
    )
    weights = private.pivot(index="yr", columns="indnum", values="domar_weight").sort_index()
    if tfp.shape != (60, 53) or weights.shape != (54, 60):
        raise ValueError(f"Unexpected private-panel shapes: TFP {tfp.shape}, weights {weights.shape}")
    if not tfp.index.equals(weights.columns):
        raise ValueError("TFP industries and Domar-weight industries do not align.")
    return private, tfp, weights, checks


def grouping_matrix(weights: np.ndarray, buckets: list[list[int]]) -> np.ndarray:
    g = np.zeros((len(buckets), weights.size), dtype=float)
    for bucket_id, bucket in enumerate(buckets):
        g[bucket_id, bucket] = weights[bucket]
    return g

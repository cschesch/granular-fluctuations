"""Reproduce the aggregate-fit statistics quoted for the empirical panels."""

import numpy as np
import pandas as pd

from applications.comtrade.panel import RAW as TRADE_RAW, load_trade
from applications.fdic.panel import FDIC, load_banks
from applications.maddison.panel import MADDISON_GDP, load_countries
from mgp_core import OUTPUT_DIR


EXPORTS = TRADE_RAW / "un_comtrade_us_exports_hs2_1995_2024.csv"
PUBLIC_INPUTS = (FDIC, EXPORTS, MADDISON_GDP)


def fixed_weight_growth(panel):
    weights = panel.sizes.reindex(panel.y.index)
    return panel.y.mul(weights / weights.sum(), axis=0).sum(axis=0)


def public_comparisons():
    banks = load_banks()
    loans = pd.read_csv(FDIC, usecols=["CERT", "REPDTE", "LNLSNET"], dtype={"CERT": str, "REPDTE": str})
    loans["quarter"] = pd.PeriodIndex(pd.to_datetime(loans.REPDTE), freq="Q")
    total_loans = loans.groupby("quarter").LNLSNET.sum()
    survivor_loans = loans[loans.CERT.isin(banks.y.index)].groupby("quarter").LNLSNET.sum()
    loan_coverage = survivor_loans / total_loans
    loan_correlation = fixed_weight_growth(banks).corr(np.log(total_loans).diff())

    products = load_trade("exports", "hs2")
    exports = pd.read_csv(EXPORTS, usecols=["year", "primaryValue"]).groupby("year").primaryValue.sum()
    export_correlation = fixed_weight_growth(products).corr(np.log(exports).diff())

    countries = load_countries()
    gdp = pd.read_csv(MADDISON_GDP, usecols=["Code", "Year", "GDP"])
    # The denominator sums individual countries and excludes aggregate series.
    country_gdp = gdp[gdp.Code.str.len().eq(3)]
    total_gdp = country_gdp.groupby("Year").GDP.sum()
    cohort_gdp = country_gdp[country_gdp.Code.isin(countries.y.index)].groupby("Year").GDP.sum()
    gdp_coverage = cohort_gdp / total_gdp
    gdp_correlation = fixed_weight_growth(countries).corr(np.log(total_gdp).diff())

    return [
        "Fixed-weight growth and growth of the corresponding raw totals",
        f"FDIC bank lending correlation, 2000Q1–2025Q4: {loan_correlation:.8f}",
        f"Continuously observed banks' share of loans, 1999Q4: {loan_coverage.loc['1999Q4']:.6%}",
        f"Continuously observed banks' share of loans, 2025Q4: {loan_coverage.loc['2025Q4']:.6%}",
        f"US exports by HS2 product correlation, 1996–2024: {export_correlation:.8f}",
        f"World GDP correlation, 1951–2022: {gdp_correlation:.8f}",
        f"Balanced cohort share of world GDP, 1950: {gdp_coverage.loc[1950]:.6%}",
        f"Balanced cohort share of world GDP, 2022: {gdp_coverage.loc[2022]:.6%}",
    ]


def report_forbes_comparison(panel):
    """Write the Forbes result while the existing estimation job has the panel."""
    aggregate = fixed_weight_growth(panel)
    # With an intercept, the R-squared of each simple regression is its
    # squared correlation. Include each person in the aggregate as in the MGP.
    correlations = panel.y.T.corrwith(aggregate)
    lines = [
        f"Forbes wealth, {panel.start_date}–{panel.last_date}",
        f"Mean share of individual return variance explained by fixed-weight wealth growth: "
        f"{correlations.pow(2).mean():.6%}",
        f"Individuals with a defined correlation: {correlations.count()} of {len(panel.y)}",
    ]
    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "forbes_aggregate_comparison.txt").write_text(report)
    print(report, end="")


def main():
    report = "\n".join(public_comparisons()) + "\n"
    (OUTPUT_DIR / "aggregate_growth_comparisons.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()

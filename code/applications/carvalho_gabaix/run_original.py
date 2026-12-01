"""Carvalho--Gabaix original 77-sector deposit, 1961--2005 innovations."""
from io import BytesIO
from zipfile import ZipFile
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.io import loadmat

from gradient_bootstrap import bootstrap_family
from mgp_core import (
    ANALYSIS_BOOTSTRAP_DRAWS,
    OUTPUT_DIR, ROOT, RUN_OUTPUT_CACHE, build_lpt_grouped_data, make_panel_rng, mgp_share,
)

SOURCE = ROOT / 'data/carvalho_gabaix2013/source.zip'
SECTION_II = 'Carvalho_Gabaix_AER_Final_Codes/Section II/'
STEM = 'carvalho_gabaix_original_primitive_M10'
SAMPLE_YEARS = np.arange(1961, 2006)
DOMAR_YEARS = np.arange(1960, 2009)


@dataclass(frozen=True)
class Calibration:
    """Exact one-shot calibration in Carvalho--Gabaix's online-appendix Table 5.

    Field names follow that table's own labels: ``b`` is *one minus* the share of
    intermediate inputs, i.e. the primary-factor (value-added) share of gross
    output, not the intermediate share itself.  The derived properties below
    reproduce the table's reported "Resulting Values" -- micro-level productivity
    multiplier beta = 2.7, aggregate multiplier mu = 4.5, elasticity Phi = 0.3 --
    and the appendix's c_A = 1.19, which is what pins the implementation.
    """

    alpha: float = 2.0 / 3.0
    value_added_share_b: float = 0.5
    labor_supply_phi: float = 2.0
    product_differentiation_psi: float = 1.2
    variable_labor_share_nu: float = 0.5
    mismeasurement_theta: float = 0.43

    @property
    def beta(self) -> float:
        return 1.0 / (
            self.product_differentiation_psi
            - 1.0
            + self.value_added_share_b * self.alpha * (1.0 - self.variable_labor_share_nu)
        )

    @property
    def phi_capital(self) -> float:
        return self.beta * self.value_added_share_b * self.alpha / (1.0 + self.labor_supply_phi)

    @property
    def gdp_multiplier_mu(self) -> float:
        return (1.0 + self.labor_supply_phi) / self.alpha

    @property
    def measured_tfp_own_loading(self) -> float:
        return (
            1.0
            + self.mismeasurement_theta
            * self.value_added_share_b
            * self.alpha
            * self.variable_labor_share_nu
            * self.beta
        )

    @property
    def measured_tfp_aggregate_loading(self) -> float:
        return (
            self.mismeasurement_theta
            * self.value_added_share_b
            * self.alpha
            * (
                self.labor_supply_phi / (1.0 + self.labor_supply_phi)
                - self.variable_labor_share_nu * self.phi_capital
            )
        )


def recover_primitive_tfp(measured, domar, calibration=Calibration()):
    """Invert equation (33) using one vector of Domar weights."""
    measured = np.asarray(measured, dtype=float)
    domar = np.asarray(domar, dtype=float)
    if measured.ndim != 2 or domar.shape != (measured.shape[0],):
        raise ValueError('Expected sector-by-year TFP and one Domar weight per sector.')
    a = calibration.measured_tfp_own_loading
    k = calibration.measured_tfp_aggregate_loading * calibration.gdp_multiplier_mu
    primitive = (measured - k * (domar @ measured) / (a + k * domar.sum())) / a
    np.testing.assert_allclose(a * primitive + k * (domar @ primitive), measured, atol=1e-12)
    return primitive


def recover_annual_shocks(measured, domar, years, calibration=Calibration()):
    """Recover every deposited TFP observation with its year's Domar weights."""
    tfp = np.isin(years, SAMPLE_YEARS)
    if measured.ndim != 2 or measured.shape != (domar.shape[0], int(tfp.sum())):
        raise ValueError('Measured TFP and Domar weights must align on the deposited sample.')
    return np.column_stack([
        recover_primitive_tfp(measured[:, i:i + 1], weights, calibration)
        for i, weights in enumerate(domar[:, tfp].T)
    ])


def load_tfp():
    with ZipFile(SOURCE) as archive:
        return loadmat(BytesIO(archive.read(SECTION_II + 'allUSdata.mat')))


def initial_weight_panel(data):
    ids = pd.Index(
        [i for i in range(1, 89) if i not in {8, 60, 62, *range(81, 89)}],
        name='industry_code',
    )
    sizes = pd.Series(data['dweight'][:, 0], index=ids)
    measured = pd.DataFrame(data['stfp'][:, 1:], index=ids, columns=SAMPLE_YEARS)
    return measured, sizes


def load_original_panel():
    """Return recovered TFP shocks and initial Domar weights from the deposit."""
    measured, sizes = initial_weight_panel(load_tfp())
    primitive = recover_primitive_tfp(measured, sizes.to_numpy())
    return pd.DataFrame(primitive, index=sizes.index, columns=SAMPLE_YEARS), sizes


def estimate_ceiling(shocks, sizes, stem, rng_stem):
    weights = sizes.to_numpy() / sizes.sum()
    grouped, _, loads, _ = build_lpt_grouped_data(shocks, weights, 10)
    point = mgp_share(grouped, 'CLARABEL')
    intervals = bootstrap_family(
        grouped, b=ANALYSIS_BOOTSTRAP_DRAWS, block_length=4, rng=make_panel_rng(12345, rng_stem), solver='CLARABEL',
    )
    return dict(
        dataset=stem, N=len(shocks), T=shocks.shape[1], M=10, start_date='1961', last_date='2005',
        weight_date='1960', frequency='annual', weight_timing='pre_sample_initial_domar_v1',
        bootstrap_b=ANALYSIS_BOOTSTRAP_DRAWS, block_length=4, HHI=float(weights @ weights),
        sigma_x=float(shocks.std(axis=1, ddof=1).mean()),
        sigma_y=float(np.sqrt(point['aggregate_variance'])),
        initial_domar_sum=float(sizes.sum()), bucket_load_cv=float(loads.std() / loads.mean()),
        moving_block_gradient_bootstrap_p05=intervals['block_gradient_low'],
        moving_block_gradient_bootstrap_p95=intervals['block_gradient_high'],
        notes='Original 77-sector deposit.',
        **point,
    )


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_tfp()
    measured, sizes = initial_weight_panel(data)
    measured = measured.to_numpy()
    fixed = recover_primitive_tfp(measured, sizes.to_numpy())
    annual = recover_annual_shocks(measured, data['dweightalt'], DOMAR_YEARS)
    measured_stem = 'carvalho_gabaix_original_measured_tfp_M10'
    # Pair bootstrap draws across the two shock recovery methods.
    specifications = (
        ('Primitive shocks, 1960 recovery weights', fixed, STEM, STEM),
        ('Primitive shocks, annual recovery weights', annual,
         'carvalho_gabaix_original_annual_recovery_M10', STEM),
        ('Measured TFP', measured, measured_stem, measured_stem),
    )
    lines = [
        'Carvalho–Gabaix (2013) aggregate variance ceilings',
        '77 sectors, 1961–2005, 10 groups, 1960 aggregation weights.',
        f'95% upper limits use {ANALYSIS_BOOTSTRAP_DRAWS:,} derivative bootstrap draws in four-year blocks.',
        '',
    ]
    for label, shocks, stem, rng_stem in specifications:
        record = estimate_ceiling(shocks, sizes, stem, rng_stem)
        pd.DataFrame([record]).to_pickle(RUN_OUTPUT_CACHE / f'{stem}_summary.pkl')
        lines.append(
            f"{label}: {record['mgp_share']:.1%} "
            f"(95% UCL: {record['moving_block_gradient_bootstrap_p95']:.1%})."
        )
    report = '\n'.join(lines) + '\n'
    (OUTPUT_DIR / 'carvalho_gabaix_levels.txt').write_text(report, encoding='utf-8')
    print(report, end='')


if __name__ == '__main__':
    main()

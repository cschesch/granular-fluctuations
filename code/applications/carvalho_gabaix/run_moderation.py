"""Bound the granular contribution to the Great Moderation in Carvalho and Gabaix."""
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.io import loadmat

from applications.carvalho_gabaix.run_original import (
    DOMAR_YEARS,
    SECTION_II,
    SOURCE,
    Calibration,
    recover_annual_shocks,
)
from gradient_bootstrap import ShareDirectionalDerivative, _ci
from mgp_core import (
    ANALYSIS_BOOTSTRAP_DRAWS,
    OUTPUT_DIR,
    RUN_OUTPUT_CACHE,
    build_lpt_grouped_data,
    make_panel_rng,
    moving_block_indices,
    sample_cov,
)

STEM = 'carvalho_gabaix_moderation'
PERIODS = ((1970, 1984), (1985, 2000))
GROUPS = 10
BLOCK_LENGTH = 4


def transformed_weights(weights, years, periods=PERIODS):
    masks = [(years >= first) & (years <= last) for first, last in periods]
    pre, post = [np.mean(weights[:, mask] ** 2, axis=1) for mask in masks]
    return np.sqrt(np.maximum(pre - post, 0)), masks


def load_deposit():
    with ZipFile(SOURCE) as archive:
        data = loadmat(BytesIO(archive.read(SECTION_II + 'allUSdata.mat')))
        gdp = loadmat(BytesIO(archive.read(SECTION_II + 'GDPvol_SigmaF.mat')))['GDPvol_SigmaF']
    np.testing.assert_array_equal(DOMAR_YEARS, gdp[:, 0])
    return data['stfp'][:, 1:], data['dweightalt'], DOMAR_YEARS, gdp


def main(b=ANALYSIS_BOOTSTRAP_DRAWS):
    OUTPUT_DIR.mkdir(exist_ok=True)
    measured, weights, years, gdp = load_deposit()
    calibration = Calibration()
    primitive = recover_annual_shocks(measured, weights, years, calibration)
    sizes, (pre, post) = transformed_weights(weights, years)
    multiplier_squared = calibration.gdp_multiplier_mu ** 2

    # Hold the shock covariance fixed while the sector weights change.
    covariance = sample_cov(primitive.T)
    model_variance = multiplier_squared * np.sum(weights * (covariance @ weights), axis=0)
    model_decline = model_variance[pre].mean() - model_variance[post].mean()
    gdp_var_pre = np.mean(gdp[pre, 1] ** 2)
    gdp_var_post = np.mean(gdp[post, 1] ** 2)
    observed_decline = gdp_var_pre - gdp_var_post

    # Declining sectors can contribute positively to the variance reduction.
    # Grouping their transformed weights gives an upper bound on that reduction.
    active = sizes > 0
    grouped, _, _, _ = build_lpt_grouped_data(primitive[active], sizes[active], GROUPS)
    n_obs = len(grouped)
    derivative = ShareDirectionalDerivative(sample_cov(grouped), 'CLARABEL', n_obs)
    rng = make_panel_rng(12345, STEM + f'_M{GROUPS}')
    directions = np.empty((b, GROUPS, GROUPS))
    for draw in range(b):
        idx = moving_block_indices(n_obs, BLOCK_LENGTH, rng)
        directions[draw] = np.sqrt(n_obs) * (sample_cov(grouped[idx]) - derivative.sigma)

    bound = derivative.gamma_bar
    _, high = _ci(bound, derivative.levels(directions), n_obs)
    result = dict(
        M=GROUPS, N=len(primitive), T=n_obs, B=b, block_length=BLOCK_LENGTH,
        declining_sectors=int(active.sum()), pre='1970-1984', post='1985-2000',
        covariance_sample='1961-2005', recovery_weights='annual_domar',
        aggregation_weights='annual_domar', gdp_multiplier=calibration.gdp_multiplier_mu,
        observed_gdp_variance_pre=gdp_var_pre, observed_gdp_variance_post=gdp_var_post,
        observed_gdp_variance_decline=observed_decline, model_gdp_variance_decline=model_decline,
        gdp_granular_bound=multiplier_squared * bound,
        gdp_granular_bound_ucl95=multiplier_squared * high,
        share_observed=multiplier_squared * bound / observed_decline,
        share_fixed_covariance=multiplier_squared * bound / model_decline,
    )
    pd.DataFrame([result]).to_pickle(RUN_OUTPUT_CACHE / f'{STEM}_primitive_summary.pkl')
    # The paper reports a root-mean-square volatility for each period. The
    # period means of volatility reproduce the authors' reported GDP decline.
    original_sd_decline = gdp[pre, 1].mean() - gdp[post, 1].mean()
    lines = [
        'Carvalho–Gabaix (2013) Great Moderation',
        '1970–1984 versus 1985–2000; shock covariance pooled over 1961–2005.',
        'Annual Domar weights used for shock recovery and aggregation.',
        f'{GROUPS} groups, {b:,} derivative bootstrap draws, {BLOCK_LENGTH}-year blocks.',
        '',
        f'Observed GDP volatility (RMS): {np.sqrt(gdp_var_pre):.2%} to {np.sqrt(gdp_var_post):.2%}.',
        f'RMS volatility decline: {100 * (np.sqrt(gdp_var_pre) - np.sqrt(gdp_var_post)):.2f} pp.',
        f'Decline in mean rolling GDP volatility (original comparison): {100 * original_sd_decline:.2f} pp.',
        '',
        'Declines in GDP variance, in squared percentage points',
        f'Observed: {1e4 * observed_decline:.6f}',
        f'Model-implied: {1e4 * model_decline:.6f}',
        f'Granular ceiling: {1e4 * result["gdp_granular_bound"]:.6f}',
        f'Granular ceiling, 95% upper limit: {1e4 * result["gdp_granular_bound_ucl95"]:.6f}',
        f'Ceiling as a share of the observed decline: {result["share_observed"]:.1%}.',
        f'Ceiling as a share of the model-implied decline: {result["share_fixed_covariance"]:.1%}.',
    ]
    report = '\n'.join(lines) + '\n'
    (OUTPUT_DIR / f'{STEM}.txt').write_text(report, encoding='utf-8')
    print(report, end='')


if __name__ == '__main__':
    main()

"""Independent numerical checks for the three factor-count tests."""
import unittest

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.optimize import approx_fprime
from factor_rank import factor_jacobian, fit_rank, profile_fit, residual_metric, statistics, trace_estimates
from factor_rank import summarize


def check_ml_hayakawa():
    rng = np.random.default_rng(20261125)
    loading = rng.normal(0,.3,(5,2))
    sigma = loading @ loading.T + np.diag(rng.uniform(.3,.8,5))
    psi = np.full(5,.4)
    np.testing.assert_allclose(profile_fit(sigma,psi,2)[1],
        approx_fprime(psi,lambda p:profile_fit(sigma,p,2)[0],1e-7),atol=3e-6)
    fitted,_,_,_ = fit_rank(sigma,2,starts=6)
    np.testing.assert_allclose(fitted,sigma,atol=3e-7)
    b,w,diagnostic = residual_metric(sigma,loading,2)
    u = b @ b.T
    g = factor_jacobian(loading)
    _,_,pivot = qr(g,pivoting=True,mode='economic')
    identified = g[:,pivot[:diagnostic['tangent_rank']]]
    direct = w-w@identified@np.linalg.solve(identified.T@w@identified,identified.T@w)
    np.testing.assert_allclose(u,direct,atol=1e-11)
    omega = np.linalg.inv(w)
    np.testing.assert_allclose([np.trace(u@omega),np.trace(u@omega@u@omega)],[1,1],atol=1e-10)
    rotation,_ = np.linalg.qr(rng.normal(size=(2,2)))
    rotated,_,_ = residual_metric(sigma,loading@rotation,2)
    np.testing.assert_allclose(rotated@rotated.T,u,atol=1e-11)
    scale = rng.uniform(.2,3,5)
    diagonal = np.diag(np.diag(sigma))
    np.testing.assert_allclose(statistics(sigma,diagonal,100),
        statistics(sigma*np.outer(scale,scale),diagonal*np.outer(scale,scale),100),atol=1e-10)

    # Independent matrix evaluation catches whitening/order errors and the
    # off-diagonal factor of two in the quadratic discrepancy.
    inv = np.linalg.inv(diagonal)
    difference = sigma - diagonal
    direct_lr = 100 * (np.linalg.slogdet(diagonal)[1] - np.linalg.slogdet(sigma)[1]
                       + np.trace(inv @ sigma) - len(sigma))
    direct_rls = 50 * np.trace(difference @ inv @ difference @ inv)
    np.testing.assert_allclose(statistics(sigma,diagonal,100),[direct_lr,direct_rls],atol=1e-10)
    # The 2019 Wishart multiplier is N-1, whereas the survey convention is N.
    np.testing.assert_allclose(statistics(sigma,diagonal,99),
                               .99*np.asarray(statistics(sigma,diagonal,100)),atol=1e-12)

    # Independently compute the covariance of unrescaled outer products.
    # Its N-1 denominator and the 2019 trace correction must agree exactly;
    # neither the fourth moments nor their projection may acquire N/(N-1).
    x = rng.standard_t(9,size=(80,5)) @ np.linalg.cholesky(sigma).T
    x -= x.mean(axis=0)
    tri = np.triu_indices(5)
    moments = x[:,tri[0]] * x[:,tri[1]]
    omega_empirical = np.cov(moments,rowvar=False,ddof=1)
    traces = trace_estimates(moments @ b)
    np.testing.assert_allclose(traces['a1'],np.trace(u @ omega_empirical),rtol=1e-12)
    np.testing.assert_allclose(traces['a2'],np.trace(u @ omega_empirical @ u @ omega_empirical),rtol=1e-12)
    centered_moments = moments-moments.mean(axis=0)
    gram = centered_moments @ u @ centered_moments.T
    n = len(x)
    tr_h = sum(gram[i,i] for i in range(n))
    tr_h2 = sum(gram[i,j]**2 for i in range(n) for j in range(n))
    tr_d2 = sum(gram[i,i]**2 for i in range(n))
    independent_a2c = ((n-2)*(n-1)*tr_h2-n*(n-1)*tr_d2+tr_h**2)/(n*(n-1)*(n-2)*(n-3))
    np.testing.assert_allclose(traces['a2c'],independent_a2c,rtol=1e-12)
    # The whole correction, not just its statistic, is invariant to units.
    scaled_b,_,_ = residual_metric(sigma*np.outer(scale,scale),loading*scale[:,None],2)
    scaled_x = x*scale
    scaled_moments = scaled_x[:,tri[0]]*scaled_x[:,tri[1]]
    scaled_traces = trace_estimates(scaled_moments @ scaled_b)
    np.testing.assert_allclose(list(traces.values()),list(scaled_traces.values()),rtol=1e-11)
    data = pd.DataFrame({'r':range(6),'pvalue_gaussian_lr':[.06,.01,.2,.3,.4,.5]})
    summary = summarize({'M':10},data,'gaussian_lr')
    assert summary['factor_count']==0 and summary['nonmonotone']
    data['pvalue_gaussian_lr']=.01
    summary=summarize({'M':10},data,'gaussian_lr')
    assert summary['factor_count']==6 and summary['all_ranks_rejected']
    data['pvalue_gaussian_lr']=[.01,np.nan,.2,.3,.4,.5]
    summary=summarize({'M':10},data,'gaussian_lr')
    assert np.isnan(summary['factor_count']) and summary['status']=='unavailable_lower_rank'
    print('Passed: profile gradient/exact fit, independent LR/RLS formulas, N versus N-1 normalization, outer-product trace estimators, identified tangent/Gaussian limit, rotations, unit scaling, censored/nonmonotone/missing summaries.')



from factor_rank import adf_jacobian, adf_residual, fit_adf_grid, scaled_problem


def finite_difference_jacobian(function, theta, step=1e-6):
    columns = []
    for j in range(len(theta)):
        delta = np.zeros_like(theta)
        delta[j] = step
        columns.append((function(theta+delta)-function(theta-delta))/(2*step))
    return np.column_stack(columns)


def make_fits(sigma, loading, psi):
    return {
        0: {'loading': np.empty((len(psi),0)), 'uniqueness': np.diag(sigma).copy(),
            'fitted_covariance': np.diag(np.diag(sigma))},
        1: {'loading': loading.copy(), 'uniqueness': psi.copy(), 'fitted_covariance': sigma.copy()},
    }


def check_adf():
    rng = np.random.default_rng(20261126)
    m, r = 5, 2
    q = m*(m+1)//2
    a = rng.normal(size=(q,q))
    omega = a@a.T + np.eye(q)
    whitener = np.linalg.inv(np.linalg.cholesky(omega))
    loading = rng.normal(0,.3,(m,r))
    psi = rng.uniform(.4,.9,m)
    sigma = loading@loading.T + np.diag(psi)
    theta = np.r_[loading.ravel(),psi]
    response = sigma + .1*np.eye(m)
    numerical = finite_difference_jacobian(lambda v: adf_residual(v,response,whitener,r),theta)
    analytic = adf_jacobian(theta,response,whitener,r)
    np.testing.assert_allclose(analytic,numerical,atol=1e-8,rtol=1e-7)
    residual = (response-sigma)[np.triu_indices(m)]
    projected = adf_residual(theta,response,whitener,r)
    np.testing.assert_allclose(projected@projected,residual@np.linalg.solve(omega,residual),atol=1e-12)

    # Deterministic observations whose sample covariance is an exact one-factor
    # covariance, but whose empirical second-moment covariance is nonsingular.
    # This tests fit recovery without relying on a random approximate null.
    n, m = 160, 4
    loading = np.array([[.3],[.4],[.2],[.5]])
    psi = np.array([.4,.7,.5,.8])
    sigma = loading@loading.T + np.diag(psi)
    z = rng.normal(size=(n,m)); z -= z.mean(axis=0)
    basis,_ = np.linalg.qr(z)
    x = basis@np.linalg.cholesky(sigma).T*np.sqrt(n-1)
    np.testing.assert_allclose(np.cov(x,rowvar=False,ddof=1),sigma,atol=1e-14)
    problem = scaled_problem(x)
    table,fits = fit_adf_grid(x,make_fits(sigma,loading,psi),starts=4,max_nfev=2000)

    # At rank zero the objective is a convex quadratic in the diagonal. Solve
    # its normal equations independently; for this case its minimizer is
    # strictly positive, so no active-bound ambiguity is involved.
    tri = np.triu_indices(m)
    design = np.zeros((len(tri[0]),m))
    for k,(i,j) in enumerate(zip(*tri)):
        if i==j: design[k,i]=1
    w = np.linalg.inv(problem['omega'])
    empirical = problem['s'][tri]
    exact_psi = np.linalg.solve(design.T@w@design,design.T@w@empirical)
    assert exact_psi.min()>0
    difference = empirical-design@exact_psi
    exact_j = n*difference@w@difference
    np.testing.assert_allclose(table.loc[table.r==0,'J'].iloc[0],exact_j,atol=1e-8,rtol=1e-10)
    np.testing.assert_allclose(fits[0]['uniqueness']/problem['scale']**2,exact_psi,atol=1e-8)
    assert table.loc[table.r==1,'J'].iloc[0]<1e-12
    np.testing.assert_allclose(fits[1]['fitted_covariance'],sigma,atol=1e-7)

    # Rescale units drastically. The original-unit covariance and its fourth-
    # moment inverse change; the resulting ADF statistics must not.
    units = np.array([.03,7.,.4,30.])
    scaled_sigma = sigma*np.outer(units,units)
    scaled_table,scaled_fits = fit_adf_grid(x*units,
        make_fits(scaled_sigma,loading*units[:,None],psi*units**2),starts=4,max_nfev=2000)
    np.testing.assert_allclose(table['J'],scaled_table['J'],rtol=1e-9,atol=1e-8)
    np.testing.assert_allclose(scaled_fits[1]['fitted_covariance']/np.outer(units,units),sigma,atol=1e-7)
    # Unavailable moments must stay unavailable at the requested M. Neither
    # reducing M nor silently repairing an inverse is an admissible fallback.
    try:
        scaled_problem(rng.normal(size=(30,10)))
    except ValueError as error:
        assert 'T-1' in str(error)
    else:
        raise AssertionError('A 29-rank sample moment covariance cannot estimate 55 moments.')
    singular_x = rng.normal(size=(80,4)); singular_x[:,3] = singular_x[:,0]
    try:
        scaled_problem(singular_x)
    except np.linalg.LinAlgError as error:
        assert 'rank deficient' in str(error)
    else:
        raise AssertionError('Duplicated grouped series must not be repaired by a ridge/pseudoinverse.')
    print('Passed: ADF residual/Jacobian, independent whitened metric, exact rank-zero convex optimum, exact factor fit, unit rescaling, and unavailable-moment handling.')



class FactorRankNumericsTest(unittest.TestCase):
    def test_ml_hayakawa(self):
        check_ml_hayakawa()
    def test_adf(self):
        check_adf()
    def test_short_panel_keeps_m10_and_available_tests(self):
        from factor_rank import factor_rank_tests
        x=np.random.default_rng(833).normal(size=(24,10))
        table,summary=factor_rank_tests(x,ml_starts=6,adf_starts=4)
        self.assertTrue(table.pvalue_gaussian_lr.notna().all())
        self.assertTrue(table.pvalue_adf_j.isna().all())
        self.assertTrue(summary['tests']['adf_j']['status'].startswith('unavailable'))
        self.assertEqual(summary['N_rank_test'],10)

if __name__=='__main__':
    unittest.main()

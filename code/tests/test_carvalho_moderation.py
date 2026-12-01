"""Signed variance-change objective and period averaging."""
import unittest
import numpy as np
import cvxpy as cp
from applications.carvalho_gabaix.run_moderation import (
    load_deposit, transformed_weights,
)
from applications.carvalho_gabaix.run_original import Calibration, recover_annual_shocks

TEST_GROUP = 'integration'

class ModerationTest(unittest.TestCase):
    def test_matches_original_deposited_fundamental_volatility(self):
        y,w,years,gdp=load_deposit()
        sigma=np.cov(y)
        replicated=np.sqrt(np.sum(w**2*np.diag(sigma)[:,None],axis=0))
        np.testing.assert_allclose(replicated,gdp[:,3],rtol=1e-12,atol=1e-14)
        np.testing.assert_array_equal(years,gdp[:,0])

    def test_averages_squares_not_square_of_means(self):
        w=np.array([[1.,3.,2.,2.],[1.,1.,2.,2.]])
        s,_=transformed_weights(w,np.array([1970,1984,1985,2000]))
        np.testing.assert_allclose(s,[1.,0.])

    def test_recovery_uses_each_years_weights_for_the_full_sample(self):
        years = np.arange(1960, 2009)
        domar = np.stack([years - 1959, 2010 - years]) / 50
        shocks = np.random.default_rng(42).standard_normal((2, 45))
        cal = Calibration()
        measured = cal.measured_tfp_own_loading * shocks + (
            cal.measured_tfp_aggregate_loading * cal.gdp_multiplier_mu
            * np.sum(domar[:, 1:46] * shocks, axis=0)
        )
        actual_shocks = recover_annual_shocks(measured, domar, years)
        np.testing.assert_allclose(actual_shocks, shocks, atol=1e-14)

    def test_signed_objective_equals_positive_part_on_same_full_covariance(self):
        sigma=np.array([[2.,.5,.2],[.5,1.,.3],[.2,.3,1.5]])
        q=np.array([.7,-.4,0.])
        def solve(weights):
            d=cp.Variable(3,nonneg=True)
            p=cp.Problem(cp.Maximize(weights@d),[sigma-cp.diag(d)>>0])
            p.solve(solver='CLARABEL')
            return p.value
        self.assertAlmostEqual(solve(q),solve(np.maximum(q,0)),places=7)

if __name__=='__main__':
    unittest.main()

"""Original-source measurement inversion and fixed aggregation weights."""
from io import BytesIO
import unittest
from unittest.mock import patch
import numpy as np
from scipy.io import savemat
from applications.carvalho_gabaix.run_original import load_original_panel, Calibration


class OriginalCarvalhoPanelTest(unittest.TestCase):
    def test_recovers_shocks_using_initial_original_sizes(self):
        rng = np.random.default_rng(3)
        primitive = rng.normal(size=(77,45))*.01
        original = rng.uniform(.01,.04,size=(77,46))
        domar = original[:,0]
        c = Calibration()
        k = c.measured_tfp_aggregate_loading*c.gdp_multiplier_mu
        measured = c.measured_tfp_own_loading*primitive+k*(domar@primitive)
        stream=BytesIO()
        savemat(stream,dict(stfp=np.column_stack([np.zeros(77),measured]),dweight=original))
        with patch('applications.carvalho_gabaix.run_original.ZipFile') as archive:
            archive.return_value.__enter__.return_value.read.return_value=stream.getvalue()
            y,sizes=load_original_panel()
        np.testing.assert_allclose(y,primitive,atol=1e-14)
        np.testing.assert_array_equal(sizes,original[:,0])
        self.assertEqual(list(y.columns),list(range(1961,2006)))
        self.assertEqual(y.shape,(77,45))
        self.assertNotIn(60,y.index)


if __name__=='__main__': unittest.main()

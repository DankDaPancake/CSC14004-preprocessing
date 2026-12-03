import unittest

import numpy as np

from src.stationarity import phillips_perron


class PhillipsPerronTests(unittest.TestCase):
    def test_statistic_with_constant_matches_reference_fixture(self):
        rng = np.random.default_rng(123)
        noise = rng.normal(size=120)
        series = np.cumsum(noise) + 0.3 * noise
        # Reference: PP Z-t, trend=c, bandwidth=4 (arch 9.0.0).
        stat, pvalue, lags = phillips_perron(series, lags=4)
        self.assertAlmostEqual(stat, -2.552583220072359, places=8)
        # statsmodels and the comparison library use different response-surface fits.
        self.assertAlmostEqual(pvalue, 0.10312527046998404, delta=1e-4)
        self.assertEqual(lags, 4)

    def test_rejects_constant_series(self):
        with self.assertRaises(ValueError):
            phillips_perron(np.ones(50))

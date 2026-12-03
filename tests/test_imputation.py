import unittest

import numpy as np
import pandas as pd

from src.imputation import create_mask, evaluate_imputations, impute_methods


class ImputationTests(unittest.TestCase):
    def test_mask_is_repeatable_and_never_masks_missing(self):
        values = pd.Series([np.nan] + list(range(1, 101)))
        first = create_mask(values, 0.05, seed=42)
        pd.testing.assert_series_equal(first, create_mask(values, 0.05, seed=42))
        self.assertEqual(int(first.sum()), 5)
        self.assertFalse(first.iloc[0])

    def test_scores_use_common_positions_and_report_coverage(self):
        actual = pd.Series([1., 2., 3., 4.])
        mask = pd.Series([False, True, True, False])
        predictions = {"a": pd.Series([1., 2., 5., 4.]),
                       "b": pd.Series([1., np.nan, 4., 4.])}
        result = evaluate_imputations(actual, mask, predictions)
        self.assertEqual(result.loc["a", "n_common"], 1)
        self.assertEqual(result.loc["a", "mae"], 2.)
        self.assertEqual(result.loc["b", "mae"], 1.)
        self.assertEqual(result.loc["b", "coverage"], 0.5)

    def test_disallows_non_observed_mask_positions(self):
        with self.assertRaises(ValueError):
            evaluate_imputations(pd.Series([1., np.nan]), pd.Series([False, True]),
                                 {"a": pd.Series([1., 1.])})

    def test_rejects_empty_common_scoring_set(self):
        actual = pd.Series([1., 2.])
        mask = pd.Series([True, True])
        predictions = {"a": pd.Series([1., np.nan]), "b": pd.Series([np.nan, 2.])}
        with self.assertRaisesRegex(ValueError, "chung"):
            evaluate_imputations(actual, mask, predictions)

    def test_interpolation_respects_mask_and_uses_no_other_series(self):
        series = pd.Series([0., 1., 2., 3., 4., 5., 6., 7.])
        mask = pd.Series([False, False, False, True, False, False, False, False])
        results = impute_methods(series, mask)
        self.assertEqual(set(results), {"ffill", "linear", "polynomial_2", "polynomial_3", "spline_3"})
        self.assertAlmostEqual(results["linear"].iloc[3], 3.)
        self.assertAlmostEqual(results["spline_3"].iloc[3], 3.)
        self.assertAlmostEqual(results["ffill"].iloc[3], 2.)
        for result in results.values():
            np.testing.assert_allclose(result[~mask], series[~mask])

    def test_boundary_values_are_counted_as_failed_when_unavailable(self):
        series = pd.Series([0., 1., 2., 3., 4., 5., 6., 7., 8., 9.])
        mask = pd.Series([True, False, False, False, True, False, False, False, False, True])
        estimates = impute_methods(series, mask)
        scores = evaluate_imputations(series, mask, estimates)
        self.assertTrue(np.isnan(estimates["linear"].iloc[0]))
        self.assertTrue(np.isnan(estimates["linear"].iloc[-1]))
        self.assertEqual(scores.loc["linear", "n_common"], 1)
        self.assertEqual(scores.loc["linear", "n_failed"], 2)

    def test_cubic_polynomial_uses_four_local_points_and_differs_from_spline(self):
        values = pd.Series(np.arange(9, dtype=float) ** 4)
        mask = values.index.to_series().eq(4)
        results = impute_methods(values, mask)
        self.assertAlmostEqual(results["polynomial_3"].iloc[4], 252.)
        self.assertNotAlmostEqual(results["polynomial_3"].iloc[4], results["spline_3"].iloc[4])


if __name__ == "__main__":
    unittest.main()

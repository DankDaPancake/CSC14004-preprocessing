import unittest

import numpy as np
import pandas as pd

from src.forecasting import build_features, chronological_split


class ForecastFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.y = pd.Series(np.arange(1., 181.), index=pd.date_range("2020-01-01", periods=180))

    def test_target_and_rolling_are_available_at_origin(self):
        x, target = build_features(self.y, lags=(1, 7), windows=(7, 30))
        day = self.y.index[100]
        self.assertEqual(target.loc[day], self.y.loc[day + pd.Timedelta(days=1)])
        self.assertEqual(x.loc[day, "lag_1"], self.y.loc[day])
        self.assertAlmostEqual(x.loc[day, "rolling_mean_7"], self.y.iloc[94:101].mean())

    def test_future_change_does_not_change_origin_features(self):
        modified = self.y.copy()
        modified.iloc[101:] += 100000
        a, _ = build_features(self.y, lags=(1, 7), windows=(7, 30))
        b, _ = build_features(modified, lags=(1, 7), windows=(7, 30))
        pd.testing.assert_series_equal(a.iloc[100], b.iloc[100])

    def test_split_uses_target_date_not_origin(self):
        _, target = build_features(self.y, lags=(1,), windows=(7,))
        train, validation, test = chronological_split(target.index,
            "2020-03-01", "2020-04-01", "2020-05-01")
        self.assertTrue(train[pd.Timestamp("2020-02-28")])
        self.assertFalse(train[pd.Timestamp("2020-02-29")])
        self.assertTrue(validation[pd.Timestamp("2020-02-29")])
        self.assertTrue(test[pd.Timestamp("2020-03-31")])


if __name__ == "__main__":
    unittest.main()

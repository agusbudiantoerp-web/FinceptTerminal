import unittest

import numpy as np
import pandas as pd

from advanced_factor_screener import calculate_factor_scores


class AdvancedFactorScreenerTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "Ticker": ["AAA", "BBB", "CCC"],
            "12M Momentum %": [30.0, 20.0, 10.0],
            "Earnings Yield %": [5.0, 10.0, 15.0],
            "ROE %": [20.0, 15.0, 10.0],
            "Annualized Volatility %": [10.0, 20.0, 30.0],
        })

    def test_default_equal_weight_score_and_rank(self):
        result = calculate_factor_scores(self.frame)
        self.assertEqual(result.iloc[0]["Ticker"], "AAA")
        self.assertEqual(result["Available Factors"].tolist(), [4, 4, 4])
        self.assertTrue(result["Composite Factor Score"].between(0, 100).all())

    def test_custom_weights_change_composite_ranking(self):
        weights = {"Momentum": 0, "Value": 100, "Quality": 0, "Low Volatility": 0}
        result = calculate_factor_scores(self.frame, weights=weights)
        self.assertEqual(result.iloc[0]["Ticker"], "CCC")
        self.assertAlmostEqual(result.iloc[0]["Composite Factor Score"], 100.0)

    def test_missing_factor_is_not_imputed_and_minimum_is_applied(self):
        frame = self.frame.copy()
        frame.loc[0, "ROE %"] = np.nan
        frame.loc[1, ["Earnings Yield %", "ROE %", "Annualized Volatility %"]] = np.nan
        result = calculate_factor_scores(frame, min_factors=3)
        self.assertTrue(np.isnan(result.loc[result["Ticker"] == "BBB", "Composite Factor Score"].iloc[0]))
        self.assertTrue(np.isfinite(result.loc[result["Ticker"] == "AAA", "Composite Factor Score"].iloc[0]))

    def test_rejects_invalid_weights_and_minimum(self):
        for weights in (
            {"Momentum": True},
            {"Momentum": -1},
            {"Momentum": float("inf")},
            {"Unknown": 1},
            {"Momentum": 0, "Value": 0, "Quality": 0, "Low Volatility": 0},
        ):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                calculate_factor_scores(self.frame, weights=weights)
        for minimum in (True, 0, 5, 1.5):
            with self.subTest(minimum=minimum), self.assertRaises(ValueError):
                calculate_factor_scores(self.frame, min_factors=minimum)

    def test_rejects_duplicate_input_columns(self):
        frame = pd.concat([self.frame, self.frame[["Ticker"]]], axis=1)
        with self.assertRaisesRegex(ValueError, "unique"):
            calculate_factor_scores(frame)

    def test_rejects_missing_or_duplicate_tickers(self):
        with self.assertRaisesRegex(ValueError, "Ticker"):
            calculate_factor_scores(self.frame.drop(columns=["Ticker"]))
        duplicate = self.frame.copy()
        duplicate.loc[1, "Ticker"] = "AAA"
        with self.assertRaisesRegex(ValueError, "unique"):
            calculate_factor_scores(duplicate)


if __name__ == "__main__":
    unittest.main()

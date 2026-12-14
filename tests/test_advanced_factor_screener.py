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


class SectorRelativeFactorTests(unittest.TestCase):
    def test_sector_relative_rank_compares_only_within_sector(self):
        frame = pd.DataFrame({
            "Ticker": ["A", "B", "C", "D"],
            "Sector": ["Banks", "Banks", "Energy", "Energy"],
            "12M Momentum %": [20, 10, 5, 15],
            "Earnings Yield %": [8, 4, 3, 6],
            "ROE %": [18, 9, 7, 12],
            "Annualized Volatility %": [15, 25, 30, 20],
        })
        result = calculate_factor_scores(frame, min_factors=4).set_index("Ticker")
        self.assertGreater(result.loc["A", "Sector Relative Composite Score"],
                           result.loc["B", "Sector Relative Composite Score"])
        self.assertGreater(result.loc["D", "Sector Relative Composite Score"],
                           result.loc["C", "Sector Relative Composite Score"])
        self.assertEqual(result.loc["A", "Sector Relative Rank"], 1)
        self.assertEqual(result.loc["B", "Sector Relative Rank"], 2)
        self.assertEqual(result.loc["C", "Sector Relative Rank"], 2)
        self.assertEqual(result.loc["D", "Sector Relative Rank"], 1)

    def test_global_and_sector_scores_are_distinct_comparisons(self):
        frame = pd.DataFrame({
            "Ticker": ["A", "B", "C", "D"],
            "Sector": ["Banks", "Banks", "Energy", "Energy"],
            "12M Momentum %": [100, 90, 10, 5],
            "Earnings Yield %": [20, 18, 2, 1],
            "ROE %": [30, 25, 5, 3],
            "Annualized Volatility %": [5, 7, 30, 35],
        })
        result = calculate_factor_scores(frame, min_factors=4)
        self.assertTrue(result["Composite Factor Score"].notna().all())
        self.assertTrue(result["Sector Relative Composite Score"].notna().all())
        self.assertAlmostEqual(result["Sector Relative Composite Score"].max(), 100.0)
        self.assertAlmostEqual(result["Sector Relative Composite Score"].min(), 50.0)

    def test_sector_with_one_company_has_no_relative_rank(self):
        frame = pd.DataFrame({
            "Ticker": ["A", "B", "C"],
            "Sector": ["Banks", "Banks", "Utilities"],
            "12M Momentum %": [10, 5, 20],
            "Earnings Yield %": [5, 3, 8],
            "ROE %": [12, 8, 15],
            "Annualized Volatility %": [20, 25, 18],
        })
        result = calculate_factor_scores(frame, min_factors=2).set_index("Ticker")
        self.assertTrue(np.isfinite(result.loc["A", "Sector Relative Composite Score"]))
        self.assertTrue(np.isfinite(result.loc["B", "Sector Relative Composite Score"]))
        self.assertTrue(np.isnan(result.loc["C", "Sector Relative Composite Score"]))
        self.assertTrue(np.isnan(result.loc["C", "Sector Relative Rank"]))

    def test_missing_sector_is_not_grouped_or_imputed(self):
        frame = pd.DataFrame({
            "Ticker": ["A", "B", "C"],
            "Sector": ["Banks", None, "Banks"],
            "12M Momentum %": [10, 50, 5],
            "Earnings Yield %": [5, 10, 3],
            "ROE %": [12, 20, 8],
            "Annualized Volatility %": [20, 10, 25],
        })
        result = calculate_factor_scores(frame, min_factors=2).set_index("Ticker")
        self.assertTrue(np.isnan(result.loc["B", "Sector Relative Composite Score"]))
        self.assertTrue(np.isfinite(result.loc["A", "Sector Relative Composite Score"]))
        self.assertTrue(np.isfinite(result.loc["C", "Sector Relative Composite Score"]))


    def test_weighted_factor_contributions_reconcile_to_composite_scores(self):
        frame = pd.DataFrame({
            "Ticker": ["A", "B", "C", "D"],
            "Sector": ["Banks", "Banks", "Energy", "Energy"],
            "12M Momentum %": [20, 10, 5, 15],
            "Earnings Yield %": [8, 4, 3, 6],
            "ROE %": [18, 9, 7, 12],
            "Annualized Volatility %": [15, 25, 30, 20],
        })
        frame.loc[1, "ROE %"] = np.nan
        weights = {"Momentum": 40, "Value": 30, "Quality": 20, "Low Volatility": 10}
        result = calculate_factor_scores(frame, weights=weights, min_factors=2)
        global_contributions = [
            "Momentum Weighted Contribution", "Value Weighted Contribution",
            "Quality Weighted Contribution", "Low Volatility Weighted Contribution",
        ]
        sector_contributions = [
            "Sector Relative Momentum Weighted Contribution",
            "Sector Relative Value Weighted Contribution",
            "Sector Relative Quality Weighted Contribution",
            "Sector Relative Low Volatility Weighted Contribution",
        ]
        np.testing.assert_allclose(
            result[global_contributions].sum(axis=1, min_count=1),
            result["Composite Factor Score"], rtol=1e-10, atol=1e-10,
        )
        np.testing.assert_allclose(
            result[sector_contributions].sum(axis=1, min_count=1),
            result["Sector Relative Composite Score"], rtol=1e-10, atol=1e-10,
        )

import unittest

import numpy as np
import pandas as pd

from advanced_factor_screener import calculate_factor_scores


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


if __name__ == "__main__":
    unittest.main()

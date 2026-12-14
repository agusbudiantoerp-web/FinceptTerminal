import unittest

import numpy as np
import pandas as pd

from streamlit_app.advanced_factor_screener import calculate_factor_scores


class FactorContributionReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "Ticker": ["AAA", "BBB", "CCC", "DDD"],
            "Sector": ["Tech", "Tech", "Finance", "Finance"],
            "12M Momentum %": [20.0, 10.0, 5.0, np.nan],
            "Earnings Yield %": [8.0, 6.0, np.nan, 4.0],
            "ROE %": [18.0, 12.0, 9.0, 7.0],
            "Annualized Volatility %": [25.0, 30.0, 20.0, 35.0],
        })

    def test_global_weighted_contributions_reconcile_to_composite(self):
        result = calculate_factor_scores(self.frame, {
            "Momentum": 40, "Value": 30, "Quality": 20, "Low Volatility": 10,
        }, min_factors=2)
        ranked = result.dropna(subset=["Composite Factor Score"])
        self.assertTrue(np.allclose(
            ranked["Weighted Contribution Total"],
            ranked["Composite Factor Score"],
            atol=1e-10,
        ))
        self.assertTrue((ranked["Contribution Reconciliation Difference"].abs() < 1e-10).all())

    def test_sector_weighted_contributions_reconcile_where_sector_comparable(self):
        result = calculate_factor_scores(self.frame, min_factors=2)
        ranked = result.dropna(subset=["Sector Relative Composite Score"])
        self.assertGreater(len(ranked), 0)
        self.assertTrue(np.allclose(
            ranked["Sector Relative Weighted Contribution Total"],
            ranked["Sector Relative Composite Score"],
            atol=1e-10,
        ))
        self.assertTrue((ranked["Sector Relative Contribution Reconciliation Difference"].abs() < 1e-10).all())

    def test_missing_factor_is_not_imputed_and_insufficient_coverage_stays_unranked(self):
        frame = self.frame.copy()
        frame.loc[frame["Ticker"].eq("DDD"), ["12M Momentum %", "Earnings Yield %", "ROE %"]] = np.nan
        result = calculate_factor_scores(frame, min_factors=2)
        ddd = result.loc[result["Ticker"].eq("DDD")].iloc[0]
        self.assertEqual(ddd["Available Factors"], 1)
        self.assertTrue(pd.isna(ddd["Composite Factor Score"]))
        self.assertTrue(pd.isna(ddd["Factor Rank"]))

    def test_all_zero_weights_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "At least one factor weight must be positive"):
            calculate_factor_scores(self.frame, {
                "Momentum": 0, "Value": 0, "Quality": 0, "Low Volatility": 0,
            })

    def test_zero_weight_factor_has_zero_contribution(self):
        result = calculate_factor_scores(self.frame, {
            "Momentum": 100, "Value": 0, "Quality": 0, "Low Volatility": 0,
        }, min_factors=1)
        self.assertTrue((result["Value Weighted Contribution"].fillna(0) == 0).all())
        self.assertTrue(np.allclose(
            result["Weighted Contribution Total"].dropna(),
            result["Composite Factor Score"].dropna(),
        ))


    def test_factor_dispersion_and_balance_score_are_transparent(self):
        result = calculate_factor_scores(self.frame, {
            "Momentum": 25, "Value": 25, "Quality": 25, "Low Volatility": 25,
        }, min_factors=2)
        row = result.loc[result["Ticker"].eq("AAA")].iloc[0]
        scores = row[["Momentum Score", "Value Score", "Quality Score", "Low Volatility Score"]].astype(float)
        self.assertAlmostEqual(row["Factor Score Dispersion"], scores.std(ddof=0))
        self.assertAlmostEqual(row["Factor Score Range"], scores.max() - scores.min())
        self.assertAlmostEqual(
            row["Factor Balance Score"],
            max(0.0, min(100.0, row["Composite Factor Score"] - 0.5 * row["Factor Score Dispersion"])),
        )
        self.assertEqual(row["Strongest Factor"], scores.idxmax().replace(" Score", ""))
        self.assertEqual(row["Weakest Factor"], scores.idxmin().replace(" Score", ""))

    def test_factor_disagreement_does_not_impute_missing_factor_scores(self):
        frame = self.frame.copy()
        frame.loc[frame["Ticker"].eq("DDD"), ["12M Momentum %", "Earnings Yield %", "ROE %"]] = np.nan
        result = calculate_factor_scores(frame, min_factors=2)
        row = result.loc[result["Ticker"].eq("DDD")].iloc[0]
        self.assertTrue(pd.isna(row["Factor Score Dispersion"]))
        self.assertTrue(pd.isna(row["Factor Balance Score"]))
        self.assertTrue(pd.isna(row["Strongest Factor"]))
        self.assertTrue(pd.isna(row["Weakest Factor"]))

    def test_duplicate_tickers_and_invalid_weights_are_rejected(self):
        duplicate = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            calculate_factor_scores(duplicate)
        for invalid in (True, -1, np.inf, "bad"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    calculate_factor_scores(self.frame, {"Momentum": invalid})


if __name__ == "__main__":
    unittest.main()

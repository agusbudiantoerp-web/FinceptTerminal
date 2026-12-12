from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_data_hub import build_close_matrix, calculate_cross_asset_risk, normalize_performance


class CrossAssetAnalyticsTests(unittest.TestCase):
    def test_close_matrix_normalizes_symbols_and_deduplicates_date_symbol(self):
        bars = pd.DataFrame([
            {"Date": "2026-01-01", "Symbol": "bbca.jk", "Close": 100},
            {"Date": "2026-01-01", "Symbol": "BBCA.JK", "Close": 101},
            {"Date": "2026-01-02", "Symbol": "aapl", "Close": 200},
        ])
        matrix = build_close_matrix(bars)
        self.assertEqual(matrix.loc[pd.Timestamp("2026-01-01"), "BBCA.JK"], 101)
        self.assertTrue(pd.isna(matrix.loc[pd.Timestamp("2026-01-01"), "AAPL"]))

    def test_performance_rebases_each_asset_at_first_observation_without_lookahead(self):
        matrix = pd.DataFrame({
            "EARLY": [100.0, 110.0, 121.0],
            "LATE": [np.nan, 50.0, 55.0],
        }, index=pd.date_range("2026-01-01", periods=3))
        normalized = normalize_performance(matrix)
        self.assertEqual(normalized.loc[matrix.index[0], "EARLY"], 100.0)
        self.assertTrue(pd.isna(normalized.loc[matrix.index[0], "LATE"]))
        self.assertEqual(normalized.loc[matrix.index[1], "LATE"], 100.0)
        self.assertAlmostEqual(normalized.loc[matrix.index[2], "LATE"], 110.0)

    def test_risk_uses_observed_returns_and_includes_initial_capital_in_drawdown(self):
        matrix = pd.DataFrame({
            "LOSS": [100.0, 90.0, 99.0],
            "SPARSE": [np.nan, 50.0, 55.0],
        }, index=pd.date_range("2026-01-01", periods=3))
        risk = calculate_cross_asset_risk(matrix).set_index("Symbol")
        self.assertAlmostEqual(risk.loc["LOSS", "Maximum drawdown %"], -10.0)
        self.assertEqual(risk.loc["LOSS", "Observations"], 2)
        self.assertNotIn("SPARSE", risk.index)

    def test_rejects_nonpositive_annualization(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            calculate_cross_asset_risk(pd.DataFrame({"A": [100, 101]}), annualization=0)

    def test_empty_inputs_return_empty_frames(self):
        self.assertTrue(build_close_matrix(pd.DataFrame()).empty)
        self.assertTrue(normalize_performance(pd.DataFrame()).empty)
        self.assertTrue(calculate_cross_asset_risk(pd.DataFrame()).empty)


if __name__ == "__main__":
    unittest.main()

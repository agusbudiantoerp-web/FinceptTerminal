from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from streamlit_app.watchlist_center import build_watchlist_performance


class WatchlistPerformanceTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2025-01-01", periods=280)

    def test_calculates_trailing_returns_volatility_drawdown_and_trend(self):
        prices = pd.Series(np.linspace(100.0, 200.0, 280), index=self.index)
        result = build_watchlist_performance({"bbca.jk": prices})
        row = result.iloc[0]
        self.assertEqual(row["Symbol"], "BBCA.JK")
        self.assertGreater(row["1M Return %"], 0)
        self.assertGreater(row["3M Return %"], 0)
        self.assertGreater(row["Annualized Volatility %"], 0)
        self.assertAlmostEqual(row["Maximum Drawdown %"], 0.0)
        self.assertTrue(bool(row["Above MA20"]))
        self.assertTrue(bool(row["Above MA50"]))
        self.assertEqual(int(row["Observations"]), 280)

    def test_drawdown_detects_peak_to_trough_loss(self):
        values = np.concatenate([np.linspace(100.0, 200.0, 140), np.linspace(200.0, 120.0, 140)])
        result = build_watchlist_performance({"TEST": pd.Series(values, index=self.index)})
        self.assertLess(result.iloc[0]["Maximum Drawdown %"], -35.0)

    def test_requires_full_history_for_one_year_high(self):
        short_index = self.index[:100]
        prices = pd.Series(np.linspace(100.0, 120.0, 100), index=short_index)
        result = build_watchlist_performance({"SHORT": prices})
        self.assertTrue(np.isnan(result.iloc[0]["Distance to 1Y High %"]))
        self.assertIsNone(result.iloc[0]["Above MA50"])
        self.assertTrue(np.isnan(result.iloc[0]["1M Return %"]))

    def test_relative_return_uses_aligned_benchmark_observations(self):
        asset = pd.Series(np.linspace(100.0, 130.0, 80), index=self.index[:80])
        benchmark = pd.Series(np.linspace(100.0, 110.0, 80), index=self.index[:80])
        result = build_watchlist_performance({"ASSET": asset}, benchmark)
        self.assertGreater(result.iloc[0]["Relative Return vs Benchmark %"], 0)

    def test_invalid_or_empty_histories_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            build_watchlist_performance({})
        with self.assertRaisesRegex(ValueError, "No symbols"):
            build_watchlist_performance({"BAD": pd.Series([0.0, np.nan])})

    def test_invalid_prices_are_filtered_and_symbols_rank_by_one_month_return(self):
        index = pd.date_range("2026-01-01", periods=30)
        rising = pd.Series(np.linspace(100.0, 130.0, 30), index=index)
        rising.iloc[10] = np.inf
        falling = pd.Series(np.linspace(130.0, 90.0, 30), index=index)
        result = build_watchlist_performance({"DOWN": falling, "UP": rising})
        self.assertEqual(result.iloc[0]["Symbol"], "UP")
        self.assertEqual(int(result.loc[result["Symbol"] == "UP", "Observations"].iloc[0]), 3)


if __name__ == "__main__":
    unittest.main()

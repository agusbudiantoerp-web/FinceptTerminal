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
        short_index = self.index[:20]
        prices = pd.Series(np.linspace(100.0, 120.0, 20), index=short_index)
        result = build_watchlist_performance({"SHORT": prices})
        self.assertTrue(np.isnan(result.iloc[0]["Distance to 1Y High %"]))
        self.assertIsNone(result.iloc[0]["Above MA50"])
        self.assertTrue(np.isnan(result.iloc[0]["1M Return %"]))

    def test_relative_return_uses_aligned_benchmark_observations(self):
        asset = pd.Series(np.linspace(100.0, 130.0, 80), index=self.index[:80])
        benchmark = pd.Series(np.linspace(100.0, 110.0, 80), index=self.index[:80])
        result = build_watchlist_performance({"ASSET": asset}, benchmark)
        self.assertGreater(result.iloc[0]["Relative Return vs Benchmark %"], 0)

    def test_relative_one_month_return_requires_22_aligned_closes(self):
        index = self.index[:10]
        asset = pd.Series(np.linspace(100.0, 120.0, len(index)), index=index)
        benchmark = pd.Series(np.linspace(100.0, 105.0, len(index)), index=index)
        result = build_watchlist_performance({"ASSET": asset}, benchmark)
        self.assertTrue(np.isnan(result.iloc[0]["Relative Return vs Benchmark %"]))

    def test_risk_adjusted_and_benchmark_metrics_are_available(self):
        rng = np.random.default_rng(42)
        asset_returns = rng.normal(0.0008, 0.012, 280)
        benchmark_returns = rng.normal(0.0004, 0.008, 280)
        asset = pd.Series(100 * np.cumprod(1 + asset_returns), index=self.index)
        benchmark = pd.Series(100 * np.cumprod(1 + benchmark_returns), index=self.index)
        result = build_watchlist_performance({"ASSET": asset}, benchmark)
        row = result.iloc[0]
        for field in (
            "Sharpe Ratio (Rf=0)", "Sortino Ratio (Rf=0)", "Calmar Ratio",
            "Beta vs Benchmark", "Annualized Alpha vs Benchmark %",
            "Tracking Error %", "Information Ratio", "Return Correlation vs Benchmark",
        ):
            self.assertIn(field, result.columns)
        self.assertTrue(np.isfinite(row["Sharpe Ratio (Rf=0)"]))
        self.assertTrue(np.isfinite(row["Sortino Ratio (Rf=0)"]))
        self.assertTrue(np.isfinite(row["Beta vs Benchmark"]))
        self.assertTrue(np.isfinite(row["Tracking Error %"]))
        self.assertTrue(np.isfinite(row["Return Correlation vs Benchmark"]))
        self.assertGreaterEqual(row["Tracking Error %"], 0)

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
        self.assertEqual(int(result.loc[result["Symbol"] == "UP", "Observations"].iloc[0]), 29)


    def test_rejects_symbol_collisions_after_normalization(self):
        prices = pd.Series(np.linspace(100.0, 120.0, 30), index=self.index[:30])
        with self.assertRaisesRegex(ValueError, "Duplicate symbol after normalization"):
            build_watchlist_performance({"abc": prices, " ABC ": prices})

    def test_rejects_non_series_benchmark_prices(self):
        prices = pd.Series(np.linspace(100.0, 120.0, 30), index=self.index[:30])
        with self.assertRaisesRegex(ValueError, "Benchmark prices must be supplied as a pandas Series"):
            build_watchlist_performance({"ASSET": prices}, [100.0, 101.0])


if __name__ == "__main__":
    unittest.main()

    def test_rejects_symbol_collisions_after_normalization(self):
        prices = pd.Series(np.linspace(100.0, 120.0, 30), index=self.index[:30])
        with self.assertRaisesRegex(ValueError, "Duplicate symbol after normalization"):
            build_watchlist_performance({"abc": prices, " ABC ": prices})

    def test_rejects_non_series_benchmark_prices(self):
        prices = pd.Series(np.linspace(100.0, 120.0, 30), index=self.index[:30])
        with self.assertRaisesRegex(ValueError, "Benchmark prices must be supplied as a pandas Series"):
            build_watchlist_performance({"ASSET": prices}, [100.0, 101.0])

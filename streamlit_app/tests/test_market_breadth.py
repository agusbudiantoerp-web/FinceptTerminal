from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_breadth import trailing_period_return, calculate_breadth_row


class TrailingPeriodReturnTests(unittest.TestCase):
    def test_uses_same_trailing_observation_window(self):
        close = pd.Series([100.0, 110.0, 120.0, 130.0])
        self.assertAlmostEqual(trailing_period_return(close, 3), (130.0 / 110.0 - 1) * 100)

    def test_uses_available_history_when_shorter_than_window(self):
        close = pd.Series([100.0, 105.0, 110.0])
        self.assertAlmostEqual(trailing_period_return(close, 64), 10.0)

    def test_ignores_missing_values(self):
        close = pd.Series([100.0, np.nan, 125.0])
        self.assertAlmostEqual(trailing_period_return(close, 64), 25.0)

    def test_returns_nan_for_invalid_inputs(self):
        self.assertTrue(np.isnan(trailing_period_return(pd.Series([100.0]), 64)))
        self.assertTrue(np.isnan(trailing_period_return(pd.Series([0.0, 100.0]), 64)))
        self.assertTrue(np.isnan(trailing_period_return(pd.Series([100.0, 110.0]), 1)))


class BreadthRowTests(unittest.TestCase):
    def test_short_history_does_not_count_missing_moving_averages_as_bearish(self):
        row = calculate_breadth_row(pd.Series([100.0, 101.0, 102.0, 103.0]), "bbca.jk")
        self.assertEqual(row["Ticker"], "BBCA.JK")
        self.assertTrue(np.isnan(row["Above MA20"]))
        self.assertTrue(np.isnan(row["Above MA50"]))
        self.assertTrue(np.isnan(row["Above MA200"]))

    def test_one_sided_and_flat_price_paths_have_defined_rsi(self):
        rising = calculate_breadth_row(pd.Series(np.arange(100.0, 125.0)), "UP")
        flat = calculate_breadth_row(pd.Series([100.0] * 25), "FLAT")
        self.assertEqual(rising["RSI 14"], 100.0)
        self.assertEqual(flat["RSI 14"], 50.0)

    def test_invalid_prices_are_excluded_and_insufficient_data_returns_none(self):
        row = calculate_breadth_row(pd.Series([100.0, np.inf, 0.0, 105.0]), "TEST")
        self.assertEqual(row["Observations"], 2)
        self.assertIsNone(calculate_breadth_row(pd.Series([np.nan, 0.0]), "EMPTY"))

    def test_short_history_does_not_claim_52_week_high_or_low(self):
        row = calculate_breadth_row(pd.Series(np.linspace(100.0, 150.0, 120)), "SHORT")
        self.assertTrue(np.isnan(row["Distance to 52W High %"]))
        self.assertTrue(np.isnan(row["Distance to 52W Low %"]))

    def test_full_trading_year_calculates_52_week_high_and_low(self):
        prices = pd.Series(np.linspace(100.0, 150.0, 252))
        row = calculate_breadth_row(prices, "FULL")
        self.assertAlmostEqual(row["Distance to 52W High %"], 0.0)
        self.assertGreater(row["Distance to 52W Low %"], 0.0)


if __name__ == "__main__":
    unittest.main()

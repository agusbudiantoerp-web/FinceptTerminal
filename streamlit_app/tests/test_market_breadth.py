from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_breadth import trailing_period_return, calculate_breadth_row, calculate_breadth_timeseries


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

    def test_normalizes_unsorted_and_duplicate_timestamps(self):
        index = pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-02"])
        close = pd.Series([130.0, 100.0, 105.0, 110.0], index=index)
        self.assertAlmostEqual(trailing_period_return(close, 3), 30.0)

    def test_rejects_boolean_or_noninteger_observation_window(self):
        close = pd.Series([100.0, 110.0, 120.0])
        self.assertTrue(np.isnan(trailing_period_return(close, True)))
        self.assertTrue(np.isnan(trailing_period_return(close, 2.5)))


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

    def test_unsorted_dates_and_duplicate_timestamps_are_normalized(self):
        index = pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-02"])
        close = pd.Series([130.0, 100.0, 105.0, 110.0], index=index)
        row = calculate_breadth_row(close, "ORDERED")
        # Duplicate 2026-01-02 keeps its last supplied value (110), then dates sort.
        self.assertEqual(row["Observations"], 3)
        self.assertAlmostEqual(row["Daily Return %"], (130.0 / 110.0 - 1) * 100)

    def test_short_history_does_not_claim_52_week_high_or_low(self):
        row = calculate_breadth_row(pd.Series(np.linspace(100.0, 150.0, 120)), "SHORT")
        self.assertTrue(np.isnan(row["Distance to 52W High %"]))
        self.assertTrue(np.isnan(row["Distance to 52W Low %"]))

    def test_full_trading_year_calculates_52_week_high_and_low(self):
        prices = pd.Series(np.linspace(100.0, 150.0, 252))
        row = calculate_breadth_row(prices, "FULL")
        self.assertAlmostEqual(row["Distance to 52W High %"], 0.0)
        self.assertGreater(row["Distance to 52W Low %"], 0.0)


class BreadthTimeSeriesTests(unittest.TestCase):
    def test_calculates_advances_declines_ad_line_and_mcclellan(self):
        index = pd.date_range("2026-01-01", periods=5, freq="B")
        histories = {
            "UP": pd.Series([100, 101, 102, 103, 104], index=index, dtype=float),
            "DOWN": pd.Series([100, 99, 98, 97, 96], index=index, dtype=float),
            "FLAT": pd.Series([100, 100, 100, 100, 100], index=index, dtype=float),
        }
        result = calculate_breadth_timeseries(histories, min_coverage=2)
        self.assertEqual(int(result.iloc[-1]["Advancers"]), 1)
        self.assertEqual(int(result.iloc[-1]["Decliners"]), 1)
        self.assertAlmostEqual(float(result.iloc[-1]["Net Advances"]), 0.0)
        self.assertIn("Advance-Decline Line", result.columns)
        self.assertIn("McClellan Oscillator", result.columns)
        self.assertEqual(int(result.iloc[-1]["Coverage"]), 3)

    def test_mcclellan_summation_and_ten_session_breadth_thrust(self):
        index = pd.date_range("2026-01-01", periods=11, freq="B")
        histories = {
            "UP1": pd.Series(np.arange(100.0, 111.0), index=index),
            "UP2": pd.Series(np.arange(200.0, 211.0), index=index),
            "DOWN": pd.Series(np.arange(300.0, 289.0, -1.0), index=index),
        }
        result = calculate_breadth_timeseries(histories, min_coverage=3)
        last = result.iloc[-1]
        self.assertAlmostEqual(last["10D Breadth Thrust %"], 200.0 / 300.0 * 100.0)
        expected_sum = result["McClellan Oscillator"].fillna(0.0).cumsum().iloc[-1]
        self.assertAlmostEqual(last["McClellan Summation Index"], expected_sum)
        self.assertTrue(result["10D Breadth Thrust %"].iloc[:9].isna().all())

    def test_moving_average_participation_requires_full_window(self):
        index = pd.date_range("2025-01-01", periods=60, freq="B")
        prices = pd.Series(np.linspace(100, 120, 60), index=index)
        result = calculate_breadth_timeseries({"A": prices, "B": prices * 1.1}, min_coverage=2)
        self.assertTrue(np.isnan(result.iloc[0]["% Above MA50"]))
        self.assertTrue(np.isfinite(result.iloc[-1]["% Above MA50"]))
        self.assertTrue(np.isnan(result.iloc[-1]["% Above MA200"]))

    def test_new_52_week_high_requires_252_prior_observations(self):
        index = pd.date_range("2024-01-01", periods=253, freq="B")
        prices = pd.Series(np.arange(100.0, 353.0), index=index)
        result = calculate_breadth_timeseries({"A": prices, "B": prices * 2}, min_coverage=2)
        self.assertEqual(int(result.iloc[-1]["New 52W Highs"]), 2)
        self.assertEqual(int(result.iloc[-1]["New 52W Lows"]), 0)

    def test_adds_daily_participation_percentages_and_advance_decline_ratio(self):
        index = pd.date_range("2026-01-01", periods=3, freq="B")
        histories = {
            "UP1": pd.Series([100, 101, 102], index=index, dtype=float),
            "UP2": pd.Series([100, 102, 104], index=index, dtype=float),
            "DOWN": pd.Series([100, 99, 98], index=index, dtype=float),
            "FLAT": pd.Series([100, 100, 100], index=index, dtype=float),
        }
        result = calculate_breadth_timeseries(histories, min_coverage=4)
        last = result.iloc[-1]
        self.assertAlmostEqual(last["% Advancers"], 50.0)
        self.assertAlmostEqual(last["% Decliners"], 25.0)
        self.assertAlmostEqual(last["% Unchanged"], 25.0)
        self.assertAlmostEqual(last["Advance-Decline Ratio"], 2.0)
        self.assertEqual(int(last["Return Coverage"]), 4)
        self.assertAlmostEqual(last["% Return Coverage"], 100.0)
        self.assertAlmostEqual(last["Equal-Weight Daily Return %"], np.mean([
            102 / 101 - 1, 104 / 102 - 1, 98 / 99 - 1, 0.0
        ]) * 100)
        self.assertTrue(np.isfinite(last["Equal-Weight Index (100)"]))
        self.assertAlmostEqual(last["Median Cross-Section Return %"], np.median([
            102 / 101 - 1, 104 / 102 - 1, 98 / 99 - 1, 0.0
        ]) * 100)

    def test_calculates_new_high_low_differential_index_and_smoothing(self):
        index = pd.date_range("2024-01-01", periods=262, freq="B")
        rising = pd.Series(np.arange(100.0, 362.0), index=index)
        falling = pd.Series(np.arange(362.0, 100.0, -1.0), index=index)
        result = calculate_breadth_timeseries({"UP": rising, "DOWN": falling}, min_coverage=2)
        last = result.iloc[-1]
        self.assertEqual(float(last["New High-Low Differential"]), 0.0)
        self.assertTrue(np.isnan(result.iloc[0]["10D Avg High-Low Differential"]))
        self.assertTrue(np.isfinite(last["10D Avg High-Low Differential"]))
        self.assertTrue(np.isnan(last["New High-Low Index %"]) or 0.0 <= last["New High-Low Index %"] <= 100.0)

    def test_high_low_index_is_missing_when_no_full_year_is_available(self):
        index = pd.date_range("2026-01-01", periods=40, freq="B")
        prices = pd.Series(np.arange(100.0, 140.0), index=index)
        result = calculate_breadth_timeseries({"A": prices, "B": prices * 1.1}, min_coverage=2)
        self.assertTrue(result["New 52W Highs"].isna().all())
        self.assertTrue(result["New 52W Lows"].isna().all())
        self.assertTrue(result["New High-Low Index %"].isna().all())

    def test_rejects_tickers_that_collide_after_normalization(self):
        with self.assertRaisesRegex(ValueError, "Duplicate ticker after normalization: ABC"):
            calculate_breadth_timeseries({
                "abc": pd.Series([100.0, 101.0]),
                " ABC ": pd.Series([200.0, 201.0]),
            })

    def test_rejects_invalid_coverage_and_empty_histories(self):
        with self.assertRaisesRegex(ValueError, "positive whole number"):
            calculate_breadth_timeseries({"A": pd.Series([1, 2])}, min_coverage=True)
        with self.assertRaisesRegex(ValueError, "No valid positive"):
            calculate_breadth_timeseries({"A": pd.Series([0, np.nan])})


if __name__ == "__main__":
    unittest.main()

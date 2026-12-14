from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from streamlit_app.earnings_intelligence import build_earnings_event_study


class EarningsEventStudyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.dates = pd.bdate_range("2024-01-02", periods=320)
        market_returns = rng.normal(0.0003, 0.008, len(self.dates) - 1)
        asset_returns = 0.0002 + 1.15 * market_returns + rng.normal(0, 0.002, len(market_returns))
        asset_returns[169] += 0.02
        benchmark = 100 * np.r_[1.0, np.cumprod(1 + market_returns)]
        asset = 50 * np.r_[1.0, np.cumprod(1 + asset_returns)]
        self.prices = pd.concat([
            pd.DataFrame({"Date": self.dates, "Symbol": "ABC", "Close": asset}),
            pd.DataFrame({"Date": self.dates, "Symbol": "^JKSE", "Close": benchmark}),
        ], ignore_index=True)
        self.events = pd.DataFrame([{
            "Date": self.dates[170], "Symbol": "ABC", "Status": "Reported",
            "EPS surprise %": 12.5,
        }])

    def test_market_model_event_study_returns_car_beta_and_window(self):
        result = build_earnings_event_study(self.events, self.prices, "^JKSE")
        self.assertEqual(len(result), 1)
        row = result.iloc[0]
        self.assertEqual(row["Symbol"], "ABC")
        self.assertEqual(row["Estimation observations"], 120)
        self.assertEqual(row["Event window observations"], 11)
        self.assertAlmostEqual(row["Market beta"], 1.15, delta=0.15)
        self.assertGreater(row["CAR %"], 0)
        self.assertEqual(row["Event window"], "[-5, +5]")

    def test_excludes_estimate_only_events(self):
        events = self.events.copy()
        events["Status"] = "Estimate / scheduled"
        result = build_earnings_event_study(events, self.prices, "^JKSE")
        self.assertTrue(result.empty)

    def test_rejects_duplicate_prices_and_missing_benchmark(self):
        duplicate = pd.concat([self.prices, self.prices.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_earnings_event_study(self.events, duplicate, "^JKSE")
        with self.assertRaisesRegex(ValueError, "missing"):
            build_earnings_event_study(self.events, self.prices[self.prices["Symbol"] == "ABC"], "^JKSE")

    def test_rejects_invalid_prices_and_windows(self):
        invalid = self.prices.copy()
        invalid.loc[0, "Close"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            build_earnings_event_study(self.events, invalid, "^JKSE")
        with self.assertRaises(ValueError):
            build_earnings_event_study(self.events, self.prices, "^JKSE", estimation_window=20)

    def test_returns_empty_when_event_has_insufficient_history(self):
        events = pd.DataFrame([{"Date": self.dates[5], "Symbol": "ABC", "Status": "Reported"}])
        result = build_earnings_event_study(events, self.prices, "^JKSE")
        self.assertTrue(result.empty)


if __name__ == "__main__":
    unittest.main()

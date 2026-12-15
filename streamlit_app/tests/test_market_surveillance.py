from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_surveillance import detect_market_anomalies, summarize_anomaly_episodes


def flat_market_with_shock() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=12, freq="B", tz="UTC")
    close = [100.0] * 11 + [80.0]
    return pd.DataFrame({
        "Date": dates,
        "Symbol": "TEST",
        "Open": close,
        "High": [value * 1.01 for value in close],
        "Low": [value * 0.99 for value in close],
        "Close": close,
        "Volume": [1000.0] * 12,
    })


class MarketSurveillanceSeverityTests(unittest.TestCase):
    def test_zero_dispersion_baseline_shock_is_critical(self):
        result = detect_market_anomalies(flat_market_with_shock(), lookback=10, min_history=8)
        shock = result.iloc[-1]
        self.assertIn("PRICE_RETURN_ANOMALY", shock["Alert"])
        self.assertEqual(shock["Severity Tier"], "CRITICAL")
        self.assertEqual(shock["Anomaly Severity Score"], 100.0)
        self.assertEqual(shock["Maximum Threshold Multiple"], 1000.0)
        self.assertTrue(np.isfinite(shock["Maximum Threshold Multiple"]))
        self.assertEqual(shock["Dominant Anomaly"], "Price")

    def test_episode_register_preserves_peak_shock_severity(self):
        result = detect_market_anomalies(flat_market_with_shock(), lookback=10, min_history=8)
        episodes = summarize_anomaly_episodes(result)
        price_episode = episodes[episodes["Anomaly Type"] == "PRICE_RETURN_ANOMALY"]
        self.assertEqual(len(price_episode), 1)
        self.assertEqual(price_episode.iloc[0]["Observed Sessions"], 1)
        self.assertEqual(price_episode.iloc[0]["Peak Severity Score"], 100.0)

    def test_episode_register_rejects_duplicate_symbol_dates(self):
        result = detect_market_anomalies(flat_market_with_shock(), lookback=10, min_history=8)
        duplicated = pd.concat([result, result.iloc[[-1]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique symbol/date"):
            summarize_anomaly_episodes(duplicated)

    def test_symbol_scorecard_reconciles_alerts_and_episode_counts(self):
        result = detect_market_anomalies(flat_market_with_shock(), lookback=10, min_history=8)
        episodes = summarize_anomaly_episodes(result)
        from market_surveillance import summarize_surveillance_by_symbol
        scorecard = summarize_surveillance_by_symbol(result, episodes)
        row = scorecard.iloc[0]
        self.assertEqual(row["Symbol"], "TEST")
        self.assertEqual(row["Observations"], 12)
        self.assertEqual(row["Alert Sessions"], 1)
        self.assertEqual(row["Price Return Alerts"], 1)
        self.assertEqual(row["Episodes"], len(episodes))
        self.assertEqual(row["Peak Severity Score"], 100.0)
        self.assertAlmostEqual(row["Alert Rate (%)"], 100.0 / 12, places=12)

    def test_symbol_scorecard_rejects_duplicate_symbol_dates(self):
        result = detect_market_anomalies(flat_market_with_shock(), lookback=10, min_history=8)
        duplicated = pd.concat([result, result.iloc[[-1]]], ignore_index=True)
        from market_surveillance import summarize_surveillance_by_symbol
        with self.assertRaisesRegex(ValueError, "unique symbol/date"):
            summarize_surveillance_by_symbol(duplicated)


if __name__ == "__main__":
    unittest.main()

import unittest

import pandas as pd

from streamlit_app.market_surveillance import detect_market_anomalies, normalize_ohlcv


def sample_frame(n=35):
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    rows = []
    for i, day in enumerate(dates):
        close = 100.0 + i * 0.1
        volume = 1000.0
        high, low = close * 1.01, close * 0.99
        open_price = close
        if i == n - 1:
            open_price = close * 1.15
            close = close * 1.2
            high = close * 1.01
            low = open_price * 0.99
            volume = 100000.0
        rows.append({"Date": day, "Symbol": "ABC", "Open": open_price, "High": high,
                     "Low": low, "Close": close, "Volume": volume})
    return pd.DataFrame(rows)


class MarketSurveillanceTests(unittest.TestCase):
    def test_normalizes_and_deduplicates(self):
        frame = sample_frame(12)
        frame = pd.concat([frame, frame.iloc[[-1]]], ignore_index=True)
        normalized = normalize_ohlcv(frame)
        self.assertEqual(len(normalized), 12)
        self.assertEqual(normalized.iloc[0]["Symbol"], "ABC")

    def test_detects_price_volume_range_and_gap_events(self):
        result = detect_market_anomalies(sample_frame(), lookback=20, min_history=8)
        last = result.iloc[-1]
        for flag in ("PRICE_RETURN_ANOMALY", "VOLUME_ANOMALY", "RANGE_ANOMALY", "LARGE_GAP"):
            self.assertIn(flag, last["Alert"])

    def test_no_lookahead_for_initial_history(self):
        result = detect_market_anomalies(sample_frame(10), lookback=20, min_history=8)
        self.assertEqual(result.iloc[0]["Alert"], "NORMAL")
        self.assertTrue(pd.isna(result.iloc[0]["Volume Robust Z"]))

    def test_rejects_invalid_ohlcv(self):
        frame = sample_frame(10)
        frame.loc[0, "High"] = 1
        normalized = normalize_ohlcv(frame)
        self.assertEqual(len(normalized), 9)

    def test_rejects_invalid_settings(self):
        with self.assertRaises(ValueError):
            detect_market_anomalies(sample_frame(), lookback=5, min_history=8)


if __name__ == "__main__":
    unittest.main()

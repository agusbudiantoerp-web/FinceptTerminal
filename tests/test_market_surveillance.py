import unittest

import pandas as pd

from streamlit_app.market_surveillance import detect_market_anomalies, normalize_ohlcv, summarize_anomaly_episodes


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

    def test_calculates_transparent_severity_and_dominant_signal(self):
        result = detect_market_anomalies(sample_frame(), lookback=20, min_history=8)
        last = result.iloc[-1]
        self.assertGreaterEqual(last["Maximum Threshold Multiple"], 1.0)
        self.assertEqual(last["Anomaly Severity Score"],
                         min(100.0, last["Maximum Threshold Multiple"] * 40))
        self.assertIn(last["Severity Tier"], ("ELEVATED", "HIGH", "CRITICAL"))
        self.assertIn(last["Dominant Anomaly"], ("Price", "Volume", "Range", "Gap"))

    def test_normal_rows_have_zero_severity(self):
        result = detect_market_anomalies(sample_frame(20), lookback=20, min_history=8)
        normal = result[result["Alert"] == "NORMAL"]
        self.assertTrue((normal["Anomaly Severity Score"] < 40).all())
        self.assertTrue((normal["Severity Tier"] == "NORMAL").all())
        self.assertTrue((normal["Maximum Threshold Multiple"] < 1).all())

    def test_rejects_nonfinite_zero_and_boolean_thresholds(self):
        for threshold in (float("nan"), float("inf"), 0, -1, True):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    detect_market_anomalies(
                        sample_frame(), lookback=20, min_history=8,
                        price_z_threshold=threshold,
                    )

    def test_rejects_non_integer_lookback_settings(self):
        with self.assertRaises(ValueError):
            detect_market_anomalies(sample_frame(), lookback=20.5, min_history=8)

    def test_rejects_invalid_settings(self):
        with self.assertRaises(ValueError):
            detect_market_anomalies(sample_frame(), lookback=5, min_history=8)

    def test_episode_register_groups_consecutive_flags_and_splits_gaps(self):
        result = pd.DataFrame([
            {"Date": "2026-01-01", "Symbol": "ABC", "Alert": "VOLUME_ANOMALY|LARGE_GAP",
             "Anomaly Severity Score": 45.0, "Maximum Threshold Multiple": 1.2,
             "Return (%) Robust Z": 1.0, "Volume Robust Z": 4.2, "Range (%) Robust Z": 0.5},
            {"Date": "2026-01-02", "Symbol": "ABC", "Alert": "VOLUME_ANOMALY",
             "Anomaly Severity Score": 60.0, "Maximum Threshold Multiple": 1.8,
             "Return (%) Robust Z": 0.2, "Volume Robust Z": 6.3, "Range (%) Robust Z": 0.8},
            {"Date": "2026-01-03", "Symbol": "ABC", "Alert": "NORMAL",
             "Anomaly Severity Score": 0.0, "Maximum Threshold Multiple": 0.0},
            {"Date": "2026-01-04", "Symbol": "ABC", "Alert": "VOLUME_ANOMALY",
             "Anomaly Severity Score": 90.0, "Maximum Threshold Multiple": 2.7,
             "Return (%) Robust Z": 0.1, "Volume Robust Z": 9.5, "Range (%) Robust Z": 0.6},
        ])
        episodes = summarize_anomaly_episodes(result)
        volume = episodes[episodes["Anomaly Type"] == "VOLUME_ANOMALY"]
        self.assertEqual(len(volume), 2)
        self.assertEqual(int(volume.iloc[0]["Observed Sessions"]), 1)
        self.assertEqual(int(volume.iloc[1]["Observed Sessions"]), 2)
        self.assertEqual(float(volume.iloc[1]["Peak Volume Z"]), 6.3)
        self.assertEqual(float(volume.iloc[1]["Peak Severity Score"]), 60.0)
        gap = episodes[episodes["Anomaly Type"] == "LARGE_GAP"].iloc[0]
        self.assertEqual(int(gap["Observed Sessions"]), 1)

    def test_episode_register_empty_and_validation(self):
        empty = pd.DataFrame(columns=["Date", "Symbol", "Alert", "Anomaly Severity Score", "Maximum Threshold Multiple"])
        self.assertTrue(summarize_anomaly_episodes(empty).empty)
        with self.assertRaises(TypeError):
            summarize_anomaly_episodes(None)
        with self.assertRaises(ValueError):
            summarize_anomaly_episodes(pd.DataFrame({"Date": ["2026-01-01"]}))
        bad = pd.DataFrame([{"Date": "bad", "Symbol": "ABC", "Alert": "NORMAL",
                             "Anomaly Severity Score": 0, "Maximum Threshold Multiple": 0}])
        with self.assertRaises(ValueError):
            summarize_anomaly_episodes(bad)


if __name__ == "__main__":
    unittest.main()

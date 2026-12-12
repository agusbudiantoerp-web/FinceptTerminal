import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
import pandas as pd
from streamlit_app.market_feed_engine import normalize_quote, validate_quote_frame, fetch_with_failover, compare_provider_quotes


class Adapter:
    def __init__(self, name, payload=None, error=None):
        self.name, self.payload, self.error = name, payload, error
    def fetch(self, symbol):
        if self.error:
            raise self.error
        return self.payload


class MarketFeedEngineTests(unittest.TestCase):
    def test_normalizes_quote_and_marks_fresh(self):
        now = datetime(2026, 12, 12, tzinfo=timezone.utc)
        quote = normalize_quote("aapl", "Mock", {"last": 210, "change": 2, "change_pct": 1}, now)
        self.assertEqual(quote["Symbol"], "AAPL")
        self.assertEqual(quote["Status"], "FRESH")
        self.assertEqual(quote["Last"], 210)

    def test_marks_old_quote_stale(self):
        now = datetime(2026, 12, 12, tzinfo=timezone.utc)
        old = now - timedelta(hours=2)
        quote = normalize_quote("BTCUSDT", "Mock", {"last": 100, "timestamp": old}, now)
        self.assertEqual(quote["Status"], "STALE")

    def test_rejects_non_positive_price(self):
        with self.assertRaises(ValueError):
            normalize_quote("AAPL", "Mock", {"last": 0})

    def test_csv_snapshot_validation(self):
        frame = pd.DataFrame([{"Symbol": "AAPL", "Last": 200, "Change %": 1.2}])
        result = validate_quote_frame(frame)
        self.assertEqual(result.iloc[0]["Symbol"], "AAPL")
        self.assertEqual(result.iloc[0]["Provider"], "CSV REPLAY")

    def test_csv_missing_columns_rejected(self):
        with self.assertRaises(ValueError):
            validate_quote_frame(pd.DataFrame([{"Name": "AAPL", "Value": 1}]))

    def test_failover_uses_next_provider(self):
        quote, attempts = fetch_with_failover("AAPL", [
            Adapter("Primary", error=RuntimeError("offline")),
            Adapter("Fallback", {"last": 100}),
        ])
        self.assertEqual(quote["Provider"], "Fallback")
        self.assertEqual([x["Status"] for x in attempts], ["FAILED", "SUCCESS"])

    def test_failover_reports_total_failure(self):
        quote, attempts = fetch_with_failover("AAPL", [Adapter("One", error=TimeoutError())])
        self.assertIsNone(quote)
        self.assertEqual(attempts[0]["Status"], "FAILED")


    def test_provider_comparison_reports_median_and_divergence(self):
        now = datetime(2026, 12, 12, tzinfo=timezone.utc)
        adapters = [
            Adapter("Provider A", {"last": 100, "timestamp": now}),
            Adapter("Provider B", {"last": 100.1, "timestamp": now}),
            Adapter("Provider C", {"last": 102, "timestamp": now - timedelta(minutes=2)}),
        ]
        frame, audit = compare_provider_quotes("ABC", adapters, now=now,
                                               price_tolerance_bps=50,
                                               max_timestamp_skew_seconds=60)
        self.assertEqual(len(frame), 3)
        self.assertAlmostEqual(frame["Consensus Median"].iloc[0], 100.1)
        self.assertEqual(frame["Consensus Status"].tolist(), [
            "WITHIN_TOLERANCE", "WITHIN_TOLERANCE", "PRICE_DIVERGENCE|TIMESTAMP_SKEW"
        ])
        self.assertEqual([x["Status"] for x in audit], ["SUCCESS", "SUCCESS", "SUCCESS"])

    def test_provider_comparison_keeps_success_when_another_provider_fails(self):
        now = datetime(2026, 12, 12, tzinfo=timezone.utc)
        frame, audit = compare_provider_quotes("ABC", [
            Adapter("Primary", {"last": 100, "timestamp": now}),
            Adapter("Backup", error=TimeoutError("offline")),
        ], now=now)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["Provider"], "Primary")
        self.assertEqual([x["Status"] for x in audit], ["SUCCESS", "FAILED"])

    def test_provider_comparison_rejects_negative_tolerance(self):
        with self.assertRaises(ValueError):
            compare_provider_quotes("ABC", [], price_tolerance_bps=-1)


if __name__ == "__main__":
    unittest.main()

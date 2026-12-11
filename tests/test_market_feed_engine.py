import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
import pandas as pd
from streamlit_app.market_feed_engine import normalize_quote, validate_quote_frame, fetch_with_failover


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


if __name__ == "__main__":
    unittest.main()

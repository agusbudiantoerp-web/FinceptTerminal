from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from market_feed_engine import (
    compare_provider_quotes,
    normalize_quote,
    validate_quote_frame,
    fetch_with_failover,
)


class StaticAdapter:
    def __init__(self, name, payload=None, error=None):
        self.name = name
        self.payload = payload or {}
        self.error = error

    def fetch(self, symbol):
        if self.error:
            raise self.error
        return self.payload


class MarketFeedEngineTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)

    def test_normalize_quote_preserves_provider_timestamp_and_computes_age(self):
        provider_time = self.now - timedelta(minutes=20)
        quote = normalize_quote(
            "bbca.jk",
            "TestFeed",
            {"last": "9250", "change": "50", "change_pct": "0.54",
             "volume": "1000", "timestamp": provider_time.isoformat()},
            timestamp=self.now,
        )
        self.assertEqual(quote["Symbol"], "BBCA.JK")
        self.assertEqual(quote["Timestamp UTC"], provider_time.isoformat())
        self.assertEqual(quote["Age seconds"], 1200.0)
        self.assertEqual(quote["Status"], "STALE")

    def test_normalize_quote_rejects_non_positive_prices(self):
        with self.assertRaises(ValueError):
            normalize_quote("AAPL", "TestFeed", {"last": 0}, timestamp=self.now)

    def test_normalize_quote_rejects_non_finite_change_and_negative_volume(self):
        with self.assertRaises(ValueError):
            normalize_quote("AAPL", "TestFeed", {"last": 100, "change": float("inf")}, timestamp=self.now)
        with self.assertRaises(ValueError):
            normalize_quote("AAPL", "TestFeed", {"last": 100, "volume": -1}, timestamp=self.now)

    def test_normalize_quote_rejects_boolean_numeric_fields(self):
        for payload in ({"last": True}, {"last": 100, "change": False}, {"last": 100, "volume": True}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "boolean"):
                normalize_quote("AAPL", "TestFeed", payload, timestamp=self.now)

    def test_normalize_quote_rejects_non_mapping_payload(self):
        with self.assertRaisesRegex(ValueError, "mapping"):
            normalize_quote("AAPL", "TestFeed", [], timestamp=self.now)

    def test_normalize_quote_flags_materially_future_timestamp(self):
        quote = normalize_quote(
            "AAPL", "TestFeed",
            {"last": 100, "timestamp": self.now + timedelta(minutes=2)},
            timestamp=self.now,
        )
        self.assertEqual(quote["Status"], "FUTURE_TIMESTAMP")
        self.assertEqual(quote["Age seconds"], 0.0)

    def test_normalize_quote_rejects_blank_or_whitespace_symbol(self):
        for symbol in ("", "AAPL MSFT"):
            with self.subTest(symbol=symbol), self.assertRaises(ValueError):
                normalize_quote(symbol, "TestFeed", {"last": 100}, timestamp=self.now)

    def test_quote_csv_normalization_rejects_bad_rows(self):
        raw = pd.DataFrame([
            {"Ticker": "aapl", "Price": "200", "Change": "1", "Timestamp": self.now.isoformat()},
            {"Ticker": "MSFT", "Price": "-1", "Change": "0", "Timestamp": self.now.isoformat()},
        ])
        normalized = validate_quote_frame(raw)
        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized.iloc[0]["Symbol"], "AAPL")
        self.assertEqual(normalized.iloc[0]["Provider"], "CSV REPLAY")

    def test_quote_csv_rejects_duplicate_normalized_columns(self):
        raw = pd.DataFrame([[ "AAPL", "200", "201" ]], columns=["Ticker", " ticker ", "Price"])
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_quote_frame(raw)

    def test_provider_comparison_flags_price_divergence(self):
        adapters = [
            StaticAdapter("Feed A", {"last": 100, "timestamp": self.now}),
            StaticAdapter("Feed B", {"last": 102, "timestamp": self.now}),
        ]
        frame, audit = compare_provider_quotes(
            "TEST", adapters, now=self.now, price_tolerance_bps=50,
        )
        self.assertEqual(len(frame), 2)
        self.assertTrue(frame["Consensus Status"].str.contains("PRICE_DIVERGENCE").all())
        self.assertEqual(len(audit), 2)
        self.assertTrue((frame["Age seconds"] == 0).all())

    def test_provider_comparison_returns_audit_when_provider_fails(self):
        adapters = [
            StaticAdapter("Unavailable", error=RuntimeError("offline")),
            StaticAdapter("Healthy", {"last": 50, "timestamp": self.now}),
        ]
        frame, audit = compare_provider_quotes("TEST", adapters, now=self.now)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["Provider"], "Healthy")
        self.assertEqual(audit[0]["Status"], "FAILED")
        self.assertEqual(audit[1]["Status"], "SUCCESS")

    def test_failover_skips_stale_quote_and_uses_fresh_provider(self):
        adapters = [
            StaticAdapter("Stale", {"last": 100, "timestamp": self.now - timedelta(hours=2)}),
            StaticAdapter("Fresh", {"last": 101, "timestamp": self.now}),
        ]
        quote, audit = fetch_with_failover("TEST", adapters, now=self.now)
        self.assertEqual(quote["Provider"], "Fresh")
        self.assertEqual(quote["Status"], "FRESH")
        self.assertEqual(audit[0]["Status"], "FAILED")
        self.assertIn("STALE", audit[0]["Message"])
        self.assertEqual(audit[1]["Status"], "SUCCESS")

    def test_failover_returns_none_when_all_quotes_are_stale_or_future(self):
        adapters = [
            StaticAdapter("Stale", {"last": 100, "timestamp": self.now - timedelta(hours=1)}),
            StaticAdapter("Future", {"last": 101, "timestamp": self.now + timedelta(minutes=5)}),
        ]
        quote, audit = fetch_with_failover("TEST", adapters, now=self.now)
        self.assertIsNone(quote)
        self.assertEqual([x["Status"] for x in audit], ["FAILED", "FAILED"])

    def test_comparison_rejects_non_finite_or_boolean_tolerances(self):
        for tolerance in (float("nan"), float("inf"), -1):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                compare_provider_quotes("TEST", [], now=self.now, price_tolerance_bps=tolerance)
        with self.assertRaises(ValueError):
            compare_provider_quotes("TEST", [], now=self.now, max_timestamp_skew_seconds=True)

    def test_comparison_flags_future_timestamp(self):
        adapters = [StaticAdapter("Future", {
            "last": 100, "timestamp": self.now + timedelta(minutes=5)
        })]
        frame, _ = compare_provider_quotes("TEST", adapters, now=self.now)
        self.assertIn("FUTURE_TIMESTAMP", frame.iloc[0]["Consensus Status"])


if __name__ == "__main__":
    unittest.main()

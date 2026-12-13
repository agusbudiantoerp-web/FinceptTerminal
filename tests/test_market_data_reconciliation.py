import unittest
from datetime import date, datetime, time, timezone

import pandas as pd

from streamlit_app.market_data_reconciliation import (
    build_session_calendar,
    normalize_provider_quotes,
    reconcile_quotes,
)


class MarketDataReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.quotes = pd.DataFrame({
            "Symbol": ["ABC", "ABC", "ABC"],
            "Provider": ["A", "B", "C"],
            "Last": [100.0, 100.2, 105.0],
            "Timestamp": ["2026-01-05T09:00:00Z", "2026-01-05T09:01:00Z", "2026-01-05T10:00:00Z"],
        })

    def test_normalizes_aliases_and_optional_columns(self):
        frame = pd.DataFrame({"ticker": ["abc"], "source": ["feed"], "price": ["10"], "time": ["2026-01-01T00:00:00Z"]})
        result = normalize_provider_quotes(frame)
        self.assertEqual(result.iloc[0]["Symbol"], "ABC")
        self.assertTrue(pd.isna(result.iloc[0]["Bid"]))

    def test_flags_price_outlier_and_timestamp_skew(self):
        result = reconcile_quotes(self.quotes, 100, 600, 7200, datetime(2026, 1, 5, 10, 1, tzinfo=timezone.utc))
        row = result[result["Provider"] == "C"].iloc[0]
        self.assertIn("PRICE_OUTLIER", row["Quality"])
        self.assertIn("TIMESTAMP_SKEW", row["Quality"])

    def test_flags_stale_quote(self):
        result = reconcile_quotes(self.quotes.iloc[:2], 100, 600, 300, datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc))
        self.assertTrue(result["Quality"].str.contains("STALE").all())

    def test_rejects_invalid_quotes(self):
        with self.assertRaises(ValueError):
            normalize_provider_quotes(pd.DataFrame({"Symbol": ["A"], "Provider": ["X"], "Last": [0], "Timestamp": ["bad"]}))

    def test_rejects_duplicate_provider_quote_observation(self):
        duplicate = pd.concat([self.quotes.iloc[[0]], self.quotes.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate symbol/provider/timestamp"):
            normalize_provider_quotes(duplicate)

    def test_rejects_malformed_quote_row_instead_of_silently_dropping(self):
        mixed = pd.concat([
            self.quotes.iloc[[0]],
            pd.DataFrame({"Symbol": ["BAD"], "Provider": ["X"], "Last": [float("inf")],
                          "Timestamp": ["2026-01-05T09:00:00Z"]}),
        ], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            normalize_provider_quotes(mixed)

    def test_rejects_malformed_optional_provider_price(self):
        malformed = self.quotes.iloc[[0]].copy()
        malformed["Bid"] = ["not-a-price"]
        with self.assertRaisesRegex(ValueError, "Bid contains"):
            normalize_provider_quotes(malformed)

    def test_rejects_invalid_or_duplicate_holiday_dates(self):
        with self.assertRaisesRegex(ValueError, "valid date"):
            build_session_calendar(
                date(2026, 1, 5), date(2026, 1, 7),
                holidays=pd.DataFrame({"Date": ["not-a-date"]}),
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            build_session_calendar(
                date(2026, 1, 5), date(2026, 1, 7),
                holidays=pd.DataFrame({"Date": ["2026-01-06", "2026-01-06"]}),
            )

    def test_rejects_empty_calendar_label(self):
        with self.assertRaisesRegex(ValueError, "Calendar name"):
            build_session_calendar(date(2026, 1, 5), date(2026, 1, 7), calendar_name=" ")

    def test_builds_timezone_aware_sessions_and_holidays(self):
        holidays = pd.DataFrame({"Date": ["2026-01-06"], "Description": ["Local holiday"]})
        result = build_session_calendar(
            date(2026, 1, 5), date(2026, 1, 7), "Asia/Jakarta",
            time(9, 0), time(16, 0), (0, 1, 2, 3, 4), holidays,
        )
        self.assertEqual(len(result), 3)
        self.assertEqual(result.loc[1, "Status"], "HOLIDAY")
        self.assertTrue(result.loc[0, "Open UTC"].endswith("+00:00"))

    def test_rejects_overnight_session_and_unknown_timezone(self):
        with self.assertRaises(ValueError):
            build_session_calendar(date(2026, 1, 1), date(2026, 1, 2), open_time=time(16), close_time=time(9))
        with self.assertRaises(ValueError):
            build_session_calendar(date(2026, 1, 1), date(2026, 1, 2), timezone_name="Unknown/Zone")


if __name__ == "__main__":
    unittest.main()

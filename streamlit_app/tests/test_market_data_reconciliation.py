import unittest
from datetime import date, datetime, time, timezone

import pandas as pd

from streamlit_app.market_data_reconciliation import (
    build_session_calendar, normalize_provider_quotes, reconcile_quotes, summarize_provider_reliability,
)


class ProviderReconciliationTests(unittest.TestCase):
    def quotes(self):
        return pd.DataFrame([
            {"Symbol": "AAPL", "Provider": "Feed A", "Last": 100.0, "Timestamp": "2026-01-01T10:00:00Z", "Bid": 99.9, "Ask": 100.1, "Volume": 1000},
            {"Symbol": "AAPL", "Provider": "Feed B", "Last": 101.0, "Timestamp": "2026-01-01T10:02:00Z", "Bid": 100.9, "Ask": 101.1, "Volume": 900},
        ])

    def test_normalizes_provider_quotes_and_optional_depth(self):
        result = normalize_provider_quotes(self.quotes())
        self.assertEqual(result["Symbol"].unique().tolist(), ["AAPL"])
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(float(result.iloc[0]["Bid"]), 99.9)

    def test_rejects_nonfinite_last_price_and_blank_identity_rows(self):
        frame = self.quotes()
        frame.loc[0, "Last"] = float("inf")
        frame.loc[1, "Provider"] = " "
        with self.assertRaisesRegex(ValueError, "Last contains non-numeric or non-finite"):
            normalize_provider_quotes(frame)

    def test_rejects_crossed_optional_bid_ask(self):
        frame = self.quotes()
        frame.loc[0, "Bid"] = 101.0
        frame.loc[0, "Ask"] = 100.0
        with self.assertRaisesRegex(ValueError, "One or more quote rows are invalid"):
            normalize_provider_quotes(frame)

    def test_reconciliation_flags_price_skew_and_stale(self):
        frame = self.quotes()
        frame.loc[1, "Timestamp"] = "2026-01-01T10:30:00Z"
        result = reconcile_quotes(
            frame,
            price_tolerance_bps=10,
            max_timestamp_skew_seconds=300,
            stale_after_seconds=60,
            as_of=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        )
        self.assertTrue(result["Quality"].str.contains("PRICE_OUTLIER").any())
        self.assertTrue(result["Quality"].str.contains("TIMESTAMP_SKEW").all())
        self.assertTrue(result["Quality"].str.contains("STALE").all())


    def test_quote_normalization_handles_optional_numeric_fields(self):
        frame = self.quotes()
        frame.loc[0, "Volume"] = float("nan")
        result = normalize_provider_quotes(frame)
        self.assertEqual(len(result), 2)
        self.assertTrue(result["Volume"].isna().iloc[0])
        self.assertAlmostEqual(float(result.loc[1, "Volume"]), 900.0)

    def test_rejects_nonfinite_supplied_optional_volume(self):
        frame = self.quotes()
        frame.loc[0, "Volume"] = float("inf")
        with self.assertRaisesRegex(ValueError, "Volume contains non-numeric or non-finite"):
            normalize_provider_quotes(frame)

    def test_rejects_negative_optional_volume(self):
        frame = self.quotes()
        frame.loc[0, "Volume"] = -1
        with self.assertRaisesRegex(ValueError, "One or more quote rows are invalid"):
            normalize_provider_quotes(frame)

    def test_session_calendar_rejects_invalid_weekdays(self):
        with self.assertRaisesRegex(ValueError, "Weekdays"):
            build_session_calendar(date(2026, 1, 1), date(2026, 1, 2), weekdays=(0, 0))

    def test_session_calendar_rejects_oversized_date_range(self):
        with self.assertRaisesRegex(ValueError, "10 years"):
            build_session_calendar(date(2000, 1, 1), date(2026, 1, 1))

    def test_session_calendar_generates_timezone_aware_sessions(self):
        result = build_session_calendar(
            date(2026, 1, 5), date(2026, 1, 5),
            timezone_name="Asia/Jakarta", open_time=time(9, 0), close_time=time(16, 0),
        )
        self.assertEqual(len(result), 1)
        self.assertIn("+07:00", result.iloc[0]["Open Local"])
        self.assertIn("02:00:00+00:00", result.iloc[0]["Open UTC"])

    def test_rejects_nonfinite_tolerances(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            reconcile_quotes(self.quotes(), price_tolerance_bps=float("nan"))

    def test_rejects_boolean_tolerances(self):
        with self.assertRaisesRegex(ValueError, "not boolean"):
            reconcile_quotes(self.quotes(), price_tolerance_bps=True)
        with self.assertRaisesRegex(ValueError, "not boolean"):
            reconcile_quotes(self.quotes(), max_timestamp_skew_seconds=True)

    def test_normalization_rejects_duplicate_normalized_columns(self):
        frame = self.quotes()
        frame[" last "] = frame["Last"]
        with self.assertRaisesRegex(ValueError, "Duplicate columns"):
            normalize_provider_quotes(frame)

    def test_normalization_rejects_boolean_price_fields(self):
        frame = self.quotes()
        frame["Last"] = [True, 101.0]
        with self.assertRaisesRegex(ValueError, "cannot be boolean"):
            normalize_provider_quotes(frame)

    def test_reconciliation_flags_future_provider_timestamps(self):
        frame = self.quotes()
        frame.loc[0, "Timestamp"] = "2026-01-01T12:01:00Z"
        result = reconcile_quotes(
            frame,
            as_of=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        )
        self.assertTrue(result["Quality"].str.contains("FUTURE_TIMESTAMP").any())
        self.assertTrue((result["Age (sec)"] >= 0).all())


class ProviderReliabilitySummaryTests(unittest.TestCase):
    def test_summarizes_provider_quality_coverage_and_flags(self):
        frame = pd.DataFrame([
            {"Symbol": "AAPL", "Provider": "Feed A", "Divergence (bps)": 2.0, "Age (sec)": 10.0, "Quality": "OK"},
            {"Symbol": "MSFT", "Provider": "Feed A", "Divergence (bps)": 4.0, "Age (sec)": 20.0, "Quality": "OK"},
            {"Symbol": "AAPL", "Provider": "Feed B", "Divergence (bps)": 80.0, "Age (sec)": 4000.0, "Quality": "PRICE_OUTLIER|STALE|TIMESTAMP_SKEW"},
            {"Symbol": "MSFT", "Provider": "Feed B", "Divergence (bps)": 10.0, "Age (sec)": 0.0, "Quality": "FUTURE_TIMESTAMP"},
        ])
        result = summarize_provider_reliability(frame).set_index("Provider")
        self.assertEqual(result.loc["Feed A", "Symbol_Coverage"], 2)
        self.assertEqual(result.loc["Feed A", "Clean_Rate_Pct"], 100.0)
        self.assertEqual(result.loc["Feed B", "Flagged_Rows"], 2)
        self.assertEqual(result.loc["Feed B", "Price_Outlier_Rows"], 1)
        self.assertEqual(result.loc["Feed B", "Stale_Rows"], 1)
        self.assertEqual(result.loc["Feed B", "Future_Timestamp_Rows"], 1)
        self.assertEqual(result.loc["Feed B", "Timestamp_Skew_Rows"], 1)
        self.assertEqual(result.index.tolist(), ["Feed A", "Feed B"])

    def test_provider_summary_rejects_empty_missing_and_nonfinite_data(self):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            summarize_provider_reliability(pd.DataFrame())
        with self.assertRaisesRegex(ValueError, "missing"):
            summarize_provider_reliability(pd.DataFrame([{"Provider": "A"}]))
        invalid = pd.DataFrame([{
            "Symbol": "AAPL", "Provider": "Feed A",
            "Divergence (bps)": float("inf"), "Age (sec)": 1.0, "Quality": "OK",
        }])
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            summarize_provider_reliability(invalid)

    def test_provider_summary_rejects_boolean_and_negative_age(self):
        base = {"Symbol": "AAPL", "Provider": "Feed A", "Divergence (bps)": 1.0, "Age (sec)": 1.0, "Quality": "OK"}
        boolean = pd.DataFrame([{**base, "Age (sec)": True}])
        with self.assertRaisesRegex(ValueError, "boolean"):
            summarize_provider_reliability(boolean)
        negative = pd.DataFrame([{**base, "Age (sec)": -1.0}])
        with self.assertRaisesRegex(ValueError, "negative"):
            summarize_provider_reliability(negative)


if __name__ == "__main__":
    unittest.main()

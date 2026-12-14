import unittest
from unittest.mock import Mock, patch
from datetime import date

import pandas as pd

from streamlit_app.ulil_economic_calendar import (
    filter_calendar,
    normalize_calendar_csv,
    normalize_release_dates,
)


class EconomicCalendarTests(unittest.TestCase):
    def test_normalize_calendar_csv_aliases_and_defaults(self):
        payload = b"release_date,title,country,importance,forecast\n2026-12-15,US CPI,United States,high,2.8%"
        frame = normalize_calendar_csv(payload)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["Event"], "US CPI")
        self.assertEqual(frame.iloc[0]["Impact"], "HIGH")
        self.assertEqual(frame.iloc[0]["Source"], "User import")
        self.assertEqual(frame.iloc[0]["Currency"], "")

    def test_normalize_calendar_csv_rejects_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "Date and Event"):
            normalize_calendar_csv(b"date,country\n2026-12-15,US")

    def test_normalize_calendar_csv_rejects_invalid_dates_and_blank_events(self):
        with self.assertRaisesRegex(ValueError, "tanggal"):
            normalize_calendar_csv(b"date,event\nnot-a-date,CPI")
        with self.assertRaisesRegex(ValueError, "Event"):
            normalize_calendar_csv(b"date,event\n2026-12-15, ")

    def test_normalize_calendar_csv_rejects_invalid_impact_and_duplicate_aliases(self):
        with self.assertRaisesRegex(ValueError, "Impact"):
            normalize_calendar_csv(b"date,event,impact\n2026-12-15,CPI,urgent")
        with self.assertRaisesRegex(ValueError, "duplikat"):
            normalize_calendar_csv(b"date,release_date,event\n2026-12-15,2026-12-15,CPI")

    def test_normalize_calendar_csv_enforces_bytes_and_row_limits(self):
        with self.assertRaisesRegex(ValueError, "bytes"):
            normalize_calendar_csv("date,event")
        with self.assertRaisesRegex(ValueError, "Batas baris"):
            normalize_calendar_csv(b"date,event\n2026-12-15,CPI", max_rows=True)
        with self.assertRaisesRegex(ValueError, "melebihi batas"):
            normalize_calendar_csv(b"date,event\n2026-12-15,CPI\n2026-12-16,PPI", max_rows=1)

    def test_normalize_calendar_csv_deduplicates_and_sorts(self):
        frame = normalize_calendar_csv(
            b"date,event,impact\n2026-12-16,PPI,LOW\n2026-12-15,CPI,HIGH\n2026-12-15,CPI,HIGH"
        )
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.iloc[0]["Event"], "CPI")

    def test_normalize_calendar_csv_sorts_by_impact_priority(self):
        frame = normalize_calendar_csv(
            b"date,event,impact\n2026-12-15,Low event,LOW\n2026-12-15,Unknown event,UNKNOWN\n2026-12-15,Medium event,MEDIUM\n2026-12-15,High event,HIGH"
        )
        self.assertEqual(
            frame["Impact"].tolist(),
            ["HIGH", "MEDIUM", "LOW", "UNKNOWN"],
        )

    def test_filter_calendar_applies_date_impact_and_country(self):
        frame = normalize_calendar_csv(
            b"date,event,country,impact\n2026-12-15,CPI,US,HIGH\n2026-12-16,PPI,US,LOW\n2026-12-17,BI,Indonesia,HIGH"
        )
        result = filter_calendar(frame, date(2026, 12, 15), date(2026, 12, 16), ["HIGH"], ["US"])
        self.assertEqual(result["Event"].tolist(), ["CPI"])

    def test_filter_calendar_rejects_reversed_range(self):
        frame = normalize_calendar_csv(b"date,event\n2026-12-15,CPI")
        with self.assertRaisesRegex(ValueError, "on or before"):
            filter_calendar(frame, date(2026, 12, 16), date(2026, 12, 15))

    def test_normalize_release_dates_keeps_only_provider_events(self):
        frame = normalize_release_dates({"release_dates": [
            {"date": "2026-12-15", "release_name": "CPI", "release_id": 10},
            {"date": "bad", "release_name": "Invalid"},
            {"date": "2026-12-16", "release_name": "PPI", "release_id": 11},
        ]})
        self.assertEqual(frame["Event"].tolist(), ["CPI", "PPI"])
        self.assertTrue((frame["Impact"] == "UNKNOWN").all())
        self.assertTrue((frame["Source"] == "FRED").all())

    def test_calendar_surprise_calculates_actual_minus_consensus(self):
        from streamlit_app.ulil_economic_calendar import calculate_calendar_surprises
        frame = pd.DataFrame([
            {"Date": "2026-12-15", "Event": "CPI", "Forecast": "2.8%", "Actual": "3.0%"},
            {"Date": "2026-12-16", "Event": "PPI", "Forecast": "100", "Actual": "98"},
            {"Date": "2026-12-17", "Event": "Retail Sales", "Forecast": "0", "Actual": "1"},
            {"Date": "2026-12-18", "Event": "Jobs", "Forecast": "--", "Actual": "50"},
        ])
        result = calculate_calendar_surprises(frame)
        self.assertAlmostEqual(result.iloc[0]["Surprise"], 0.2)
        self.assertAlmostEqual(result.iloc[0]["Surprise % of consensus"], (0.2 / 2.8) * 100)
        self.assertEqual(result.iloc[0]["Surprise status"], "ABOVE CONSENSUS")
        self.assertEqual(result.iloc[1]["Surprise status"], "BELOW CONSENSUS")
        self.assertTrue(pd.isna(result.iloc[2]["Surprise % of consensus"]))
        self.assertEqual(result.iloc[3]["Surprise status"], "PENDING / UNAVAILABLE")

    def test_historical_surprise_zscore_uses_prior_observations_only(self):
        from streamlit_app.ulil_economic_calendar import calculate_surprise_history
        rows = []
        for i, actual in enumerate([1, 2, 1, 2, 1, 2, 5]):
            rows.append({
                "Date": f"2026-01-{i + 1:02d}", "Event": "CPI",
                "Country": "US", "Currency": "USD",
                "Forecast": "0", "Actual": str(actual),
            })
        result = calculate_surprise_history(pd.DataFrame(rows), lookback=5, min_history=5)
        self.assertTrue(result["Historical surprise z-score"].iloc[:5].isna().all())
        self.assertTrue(pd.notna(result["Historical surprise z-score"].iloc[5]))
        self.assertEqual(result["Historical surprise signal"].iloc[5], "NORMAL RANGE")
        # The seventh observation is not allowed to influence its own baseline.
        self.assertGreater(result["Historical surprise z-score"].iloc[6], 1.0)

    def test_historical_surprise_does_not_use_same_day_observations_as_prior_history(self):
        from streamlit_app.ulil_economic_calendar import calculate_surprise_history
        rows = [{
            "Date": f"2026-01-{i + 1:02d}", "Event": "CPI",
            "Country": "US", "Currency": "USD", "Forecast": "0", "Actual": str(value),
        } for i, value in enumerate([1, 2, 1, 2, 1])]
        rows.extend([
            {"Date": "2026-01-06", "Event": "CPI", "Country": "US", "Currency": "USD", "Forecast": "0", "Actual": "2"},
            {"Date": "2026-01-06", "Event": "CPI", "Country": "US", "Currency": "USD", "Forecast": "0", "Actual": "100"},
            {"Date": "2026-01-07", "Event": "CPI", "Country": "US", "Currency": "USD", "Forecast": "0", "Actual": "2"},
        ])
        result = calculate_surprise_history(pd.DataFrame(rows), lookback=5, min_history=5)
        self.assertAlmostEqual(result.iloc[5]["Prior surprise mean"], 1.4)
        self.assertAlmostEqual(result.iloc[6]["Prior surprise mean"], 1.4)
        self.assertAlmostEqual(result.iloc[7]["Prior surprise mean"], 21.2)

    def test_historical_surprise_rejects_invalid_dates_and_blank_events(self):
        from streamlit_app.ulil_economic_calendar import calculate_surprise_history
        base = {
            "Date": "2026-01-01", "Event": "CPI", "Country": "US",
            "Currency": "USD", "Forecast": "0", "Actual": "1",
        }
        invalid_date = pd.DataFrame([{**base, "Date": "not-a-date"}])
        blank_event = pd.DataFrame([{**base, "Event": "  "}])
        with self.assertRaisesRegex(ValueError, "invalid or missing dates"):
            calculate_surprise_history(invalid_date)
        with self.assertRaisesRegex(ValueError, "blank event"):
            calculate_surprise_history(blank_event)

    def test_historical_surprise_groups_events_and_rejects_invalid_windows(self):
        from streamlit_app.ulil_economic_calendar import calculate_surprise_history
        rows = [{
            "Date": f"2026-01-{i + 1:02d}", "Event": "CPI",
            "Country": "US", "Currency": "USD", "Forecast": "0", "Actual": str(i + 1),
        } for i in range(5)]
        rows.append({
            "Date": "2026-01-06", "Event": "PPI", "Country": "US",
            "Currency": "USD", "Forecast": "0", "Actual": "100",
        })
        result = calculate_surprise_history(pd.DataFrame(rows), lookback=5, min_history=5)
        self.assertTrue(pd.isna(result.iloc[-1]["Historical surprise z-score"]))
        with self.assertRaisesRegex(ValueError, "Lookback"):
            calculate_surprise_history(pd.DataFrame(rows), lookback=True)
        with self.assertRaisesRegex(ValueError, "Minimum history"):
            calculate_surprise_history(pd.DataFrame(rows), lookback=5, min_history=6)


    def test_historical_surprise_baseline_includes_observations_before_display_window(self):
        from streamlit_app.ulil_economic_calendar import calculate_surprise_history
        rows = [{
            "Date": f"2026-01-{i + 1:02d}", "Event": "CPI",
            "Country": "US", "Currency": "USD",
            "Forecast": "0", "Actual": str(value),
            "Impact": "HIGH",
        } for i, value in enumerate([1, 2, 1, 2, 1, 2, 5])]
        full_history = calculate_surprise_history(pd.DataFrame(rows), lookback=5, min_history=5)
        visible = full_history[pd.to_datetime(full_history["Date"]).dt.date >= date(2026, 1, 7)]
        self.assertEqual(len(visible), 1)
        self.assertTrue(pd.notna(visible.iloc[0]["Historical surprise z-score"]))
        self.assertGreater(visible.iloc[0]["Historical surprise z-score"], 1.0)


    @patch("streamlit_app.ulil_economic_calendar.requests.get")
    def test_fred_release_dates_fetches_multiple_pages(self, mocked_get):
        first_records = [
            {"date": f"2026-01-{(i % 28) + 1:02d}", "release_name": f"Release {i}", "release_id": i}
            for i in range(1000)
        ]
        second_records = [
            {"date": "2026-02-01", "release_name": "Final release", "release_id": 1001}
        ]
        first = Mock(status_code=200)
        first.json.return_value = {"release_dates": first_records}
        second = Mock(status_code=200)
        second.json.return_value = {"release_dates": second_records}
        mocked_get.side_effect = [first, second]
        from streamlit_app.ulil_economic_calendar import fetch_fred_release_dates
        fetch_fred_release_dates.clear()
        result = fetch_fred_release_dates("test-key", "2026-01-01", "2026-12-31")
        self.assertEqual(len(result), 1001)
        self.assertEqual(mocked_get.call_count, 2)
        self.assertEqual(mocked_get.call_args_list[0].kwargs["params"]["offset"], 0)
        self.assertEqual(mocked_get.call_args_list[1].kwargs["params"]["offset"], 1000)
        fetch_fred_release_dates.clear()

    @patch("streamlit_app.ulil_economic_calendar.requests.get")
    def test_fred_release_dates_stops_after_short_page(self, mocked_get):
        response = Mock(status_code=200)
        response.json.return_value = {"release_dates": [
            {"date": "2026-01-01", "release_name": "CPI", "release_id": 1}
        ]}
        mocked_get.return_value = response
        from streamlit_app.ulil_economic_calendar import fetch_fred_release_dates
        fetch_fred_release_dates.clear()
        result = fetch_fred_release_dates("test-key", "2026-01-01", "2026-12-31")
        self.assertEqual(len(result), 1)
        self.assertEqual(mocked_get.call_count, 1)
        fetch_fred_release_dates.clear()

    def test_calendar_surprise_requires_expected_columns(self):
        from streamlit_app.ulil_economic_calendar import calculate_calendar_surprises
        with self.assertRaisesRegex(ValueError, "Forecast and Actual"):
            calculate_calendar_surprises(pd.DataFrame({"Date": [], "Event": []}))

if __name__ == "__main__":
    unittest.main()

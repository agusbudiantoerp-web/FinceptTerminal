from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from streamlit_app.dbnomics_data import (
    get_dbnomics_series,
    enrich_dbnomics_series,
    normalize_dbnomics_series,
    search_dbnomics,
)



class DBnomicsSeriesEnrichmentTests(unittest.TestCase):
    def test_monthly_series_adds_period_and_seasonal_changes(self):
        frame = pd.DataFrame({"Period": [f"2025-{month:02d}" for month in range(1, 14)], "Value": list(range(100, 113))})
        result = enrich_dbnomics_series(frame, frequency="Monthly")
        self.assertAlmostEqual(result.iloc[1]["Change"], 1.0)
        self.assertAlmostEqual(result.iloc[12]["YoY / Seasonal Change"], 12.0)
        self.assertAlmostEqual(result.iloc[12]["YoY / Seasonal Change %"], 12.0)
        self.assertAlmostEqual(result.iloc[2]["Rolling Mean"], 101.0)
        self.assertTrue(pd.isna(result.iloc[0]["Rolling Mean"]))

    def test_quarterly_and_annual_frequency_lags(self):
        quarterly = enrich_dbnomics_series(pd.DataFrame({"Period": [str(i) for i in range(5)], "Value": [10, 11, 12, 13, 15]}), "Quarterly")
        annual = enrich_dbnomics_series(pd.DataFrame({"Period": ["2020", "2021", "2022"], "Value": [10, 12, 15]}), "Annual")
        self.assertEqual(quarterly.iloc[4]["YoY / Seasonal Change"], 5.0)
        self.assertEqual(annual.iloc[2]["YoY / Seasonal Change"], 3.0)

    def test_zero_previous_value_preserves_missing_percent_change(self):
        result = enrich_dbnomics_series(pd.DataFrame({"Period": ["A", "B", "C"], "Value": [0.0, 2.0, 4.0]}))
        self.assertTrue(pd.isna(result.iloc[1]["Change %"]))
        self.assertEqual(result.iloc[2]["Change %"], 100.0)

    def test_rejects_duplicate_periods_nonfinite_values_and_bad_window(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            enrich_dbnomics_series(pd.DataFrame({"Period": ["A", "A"], "Value": [1.0, 2.0]}))
        with self.assertRaisesRegex(ValueError, "finite"):
            enrich_dbnomics_series(pd.DataFrame({"Period": ["A"], "Value": [float("inf")]}))
        with self.assertRaisesRegex(ValueError, "window"):
            enrich_dbnomics_series(pd.DataFrame({"Period": ["A"], "Value": [1.0]}), rolling_window=1)


class DBnomicsSeriesValidationTests(unittest.TestCase):
    def test_normalizes_values_drops_invalid_and_keeps_last_duplicate_period(self):
        frame = normalize_dbnomics_series(
            ["2024", "2022", "2023", "2023", "", "2025"],
            ["10", "8", "9", "9.5", "7", "inf"],
        )
        self.assertEqual(frame["Period"].tolist(), ["2022", "2023", "2024"])
        self.assertEqual(frame["Value"].tolist(), [8.0, 9.5, 10.0])

    def test_rejects_misaligned_or_non_array_observations(self):
        with self.assertRaisesRegex(ValueError, "different lengths"):
            normalize_dbnomics_series(["2024", "2025"], [1])
        with self.assertRaisesRegex(ValueError, "arrays"):
            normalize_dbnomics_series("2024", [1])

    def test_empty_series_returns_stable_schema(self):
        frame = normalize_dbnomics_series([], [])
        self.assertEqual(frame.columns.tolist(), ["Period", "Value"])
        self.assertTrue(frame.empty)

    def test_search_validates_query_and_limit_before_provider_call(self):
        with patch("streamlit_app.dbnomics_data._get_json") as mocked:
            with self.assertRaisesRegex(ValueError, "query"):
                search_dbnomics("   ")
            with self.assertRaisesRegex(ValueError, "limit"):
                search_dbnomics("GDP", True)
            with self.assertRaisesRegex(ValueError, "limit"):
                search_dbnomics("GDP", 101)
            mocked.assert_not_called()

    def test_search_filters_malformed_documents_and_strips_query(self):
        with patch("streamlit_app.dbnomics_data._get_json", return_value={
            "docs": {"docs": [{"series_code": "A"}, None, "bad", {"series_code": "B"}]}
        }) as mocked:
            result = search_dbnomics(" GDP ", 10)
        self.assertEqual(result, [{"series_code": "A"}, {"series_code": "B"}])
        self.assertEqual(mocked.call_args.args[1], {"q": "GDP", "limit": 10})

    def test_series_rejects_misaligned_provider_arrays(self):
        payload = {"series": {"docs": [{"period": ["2024", "2025"], "value": [1]}]}}
        with patch("streamlit_app.dbnomics_data._get_json", return_value=payload):
            with self.assertRaisesRegex(ValueError, "different lengths"):
                get_dbnomics_series("P", "D", "S")

    def test_series_identifier_is_required_and_url_encoded(self):
        with patch("streamlit_app.dbnomics_data._get_json", return_value={
            "series": {"docs": [{"period": ["2024"], "value": [1]}]}
        }) as mocked:
            with self.assertRaisesRegex(ValueError, "identifiers"):
                get_dbnomics_series("", "D", "S")
            frame = get_dbnomics_series("provider name", "D", "S")
        self.assertEqual(frame.iloc[0]["Value"], 1.0)
        self.assertIn("provider%20name", mocked.call_args.args[0])


if __name__ == "__main__":
    unittest.main()

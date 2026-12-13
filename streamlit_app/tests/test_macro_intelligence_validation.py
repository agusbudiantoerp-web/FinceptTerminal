from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import pandas as pd

from streamlit_app.macro_intelligence import (
    build_macro_regime_summary, fetch_world_bank_indicator, load_macro_panel, normalize_observations
)


class MacroIntelligenceValidationTests(unittest.TestCase):
    def test_normalizer_discards_infinite_observations(self):
        payload = [
            {"country": {"value": "Indonesia"}},
            [
                {"date": "2023", "value": 5.0, "countryiso3code": "IDN"},
                {"date": "2024", "value": float("inf"), "countryiso3code": "IDN"},
                {"date": "2025", "value": float("-inf"), "countryiso3code": "IDN"},
            ],
        ]
        result = normalize_observations(payload, "Indonesia", "GDP growth (%)")
        self.assertEqual(result["Year"].tolist(), [2023])
        self.assertEqual(result["Value"].tolist(), [5.0])

    def test_macro_regime_summary_calculates_change_and_trailing_zscore(self):
        panel = pd.DataFrame({
            "Country": ["Indonesia"] * 4,
            "Country code": ["IDN"] * 4,
            "Indicator": ["GDP growth (%)"] * 4,
            "Year": [2021, 2022, 2023, 2024],
            "Value": [2.0, 3.0, 4.0, 5.0],
            "Unit": ["%"] * 4,
        })
        result = build_macro_regime_summary(panel).iloc[0]
        self.assertEqual(result["Latest Year"], 2024)
        self.assertEqual(result["Annual Change"], 1.0)
        self.assertAlmostEqual(result["Trailing Z-Score"], 1.161895, places=5)
        self.assertEqual(result["Observations"], 4)

    def test_macro_regime_rejects_duplicate_years_and_boolean_values(self):
        panel = pd.DataFrame({
            "Country": ["Indonesia", "Indonesia"],
            "Indicator": ["Inflation (%)", "Inflation (%)"],
            "Year": [2023, 2023], "Value": [3.0, 4.0], "Unit": ["%", "%"],
        })
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_macro_regime_summary(panel)
        panel.loc[1, "Year"] = 2024
        panel["Value"] = panel["Value"].astype(object)
        panel.loc[1, "Value"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            build_macro_regime_summary(panel)

    def test_panel_rejects_reversed_year_range(self):
        with self.assertRaisesRegex(ValueError, "start_year"):
            load_macro_panel(["IDN"], ["GDP growth (%)"], 2025, 2020)

    def test_panel_rejects_unknown_country(self):
        with self.assertRaisesRegex(ValueError, "Unknown macro"):
            load_macro_panel(["XXX"], ["GDP growth (%)"], 2020, 2025)

    def test_panel_rejects_unknown_indicator(self):
        with self.assertRaisesRegex(ValueError, "Unknown macro"):
            load_macro_panel(["IDN"], ["Made-up indicator"], 2020, 2025)


    def test_normalizer_discards_boolean_observations(self):
        payload = [
            {"country": {"value": "Indonesia"}},
            [
                {"date": "2023", "value": 5.0, "countryiso3code": "IDN"},
                {"date": "2024", "value": True, "countryiso3code": "IDN"},
            ],
        ]
        result = normalize_observations(payload, "Indonesia", "GDP growth (%)")
        self.assertEqual(result["Year"].tolist(), [2023])
        self.assertEqual(result["Value"].tolist(), [5.0])

    def test_panel_rejects_boolean_start_year(self):
        with self.assertRaisesRegex(ValueError, "integers"):
            load_macro_panel(["IDN"], ["GDP growth (%)"], True, 2025)

    def test_panel_rejects_boolean_end_year(self):
        with self.assertRaisesRegex(ValueError, "integers"):
            load_macro_panel(["IDN"], ["GDP growth (%)"], 2020, True)


    def test_panel_rejects_scalar_country_or_indicator_inputs(self):
        with self.assertRaisesRegex(ValueError, "Country codes"):
            load_macro_panel("IDN", ["GDP growth (%)"], 2020, 2025)
        with self.assertRaisesRegex(ValueError, "Indicator names"):
            load_macro_panel(["IDN"], "GDP growth (%)", 2020, 2025)

    def test_panel_rejects_empty_selection_and_deduplicates_valid_lists(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            load_macro_panel([], ["GDP growth (%)"], 2020, 2025)
        with patch("streamlit_app.macro_intelligence.fetch_world_bank_indicator", return_value=pd.DataFrame()) as fetch:
            load_macro_panel(["IDN", "IDN"], ["GDP growth (%)"], 2020, 2025)
        self.assertEqual(fetch.call_count, 1)

    def test_direct_world_bank_fetch_rejects_untrusted_path_values_before_network(self):
        with patch("streamlit_app.macro_intelligence.requests.get") as get:
            with self.assertRaisesRegex(ValueError, "country code"):
                fetch_world_bank_indicator("../IDN", "NY.GDP.MKTP.KD.ZG", 2020, 2025)
            with self.assertRaisesRegex(ValueError, "indicator code"):
                fetch_world_bank_indicator("IDN", "../indicator", 2020, 2025)
            get.assert_not_called()

    def test_direct_world_bank_fetch_rejects_invalid_year_types_before_network(self):
        with patch("streamlit_app.macro_intelligence.requests.get") as get:
            with self.assertRaisesRegex(ValueError, "integers"):
                fetch_world_bank_indicator("IDN", "NY.GDP.MKTP.KD.ZG", True, 2025)
            get.assert_not_called()

    def test_direct_world_bank_fetch_rejects_invalid_json_payload(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.side_effect = ValueError("invalid json")
        with patch("streamlit_app.macro_intelligence.requests.get", return_value=response):
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                fetch_world_bank_indicator("IDN", "NY.GDP.MKTP.KD.ZG", 2020, 2025)


if __name__ == "__main__":
    unittest.main()

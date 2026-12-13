from __future__ import annotations

import unittest

from streamlit_app.macro_intelligence import load_macro_panel, normalize_observations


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


if __name__ == "__main__":
    unittest.main()

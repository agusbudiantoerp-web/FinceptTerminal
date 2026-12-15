import unittest

import pandas as pd

from streamlit_app.sovereign_risk_intelligence import build_sovereign_macro_diagnostics


class SovereignMacroDiagnosticsTests(unittest.TestCase):
    def test_adjacent_yoy_and_exact_three_year_change(self):
        history = pd.DataFrame({"Year":[2020, 2021, 2022, 2023, 2024], "Value":[10, 12, 15, 14, 20]})
        result = build_sovereign_macro_diagnostics(history)
        latest = result.iloc[-1]
        self.assertEqual(latest["YoY change"], 6)
        self.assertAlmostEqual(latest["YoY change (%)"], 6 / 14 * 100)
        self.assertEqual(latest["Three-year change"], 8)
        self.assertAlmostEqual(latest["Three-year change (%)"], 8 / 12 * 100)

    def test_calendar_gaps_do_not_create_yoy_or_three_year_values(self):
        history = pd.DataFrame({"Year":[2019, 2020, 2022, 2023, 2024], "Value":[5, 6, 9, 10, 12]})
        result = build_sovereign_macro_diagnostics(history).set_index("Year")
        self.assertTrue(pd.isna(result.loc[2022, "YoY change"]))
        self.assertTrue(pd.isna(result.loc[2024, "Three-year change"]))
        self.assertEqual(result.loc[2023, "YoY change"], 1)

    def test_five_year_volatility_requires_five_consecutive_annual_changes(self):
        history = pd.DataFrame({"Year":range(2010, 2017), "Value":[10, 11, 13, 12, 16, 18, 17]})
        result = build_sovereign_macro_diagnostics(history)
        self.assertTrue(result["Five-year change volatility"].iloc[:5].isna().all())
        self.assertTrue(pd.notna(result["Five-year change volatility"].iloc[-1]))

    def test_zero_prior_value_preserves_percentage_change_as_missing(self):
        history = pd.DataFrame({"Year":[2020, 2021], "Value":[0, 3]})
        result = build_sovereign_macro_diagnostics(history)
        self.assertEqual(result.iloc[-1]["YoY change"], 3)
        self.assertTrue(pd.isna(result.iloc[-1]["YoY change (%)"]))

    def test_rejects_duplicate_years_and_non_integer_years(self):
        with self.assertRaisesRegex(ValueError, "one observation"):
            build_sovereign_macro_diagnostics(pd.DataFrame({"Year":[2020, 2020], "Value":[1, 2]}))
        with self.assertRaisesRegex(ValueError, "whole calendar"):
            build_sovereign_macro_diagnostics(pd.DataFrame({"Year":[2020.5], "Value":[1]}))

    def test_rejects_boolean_and_non_finite_values(self):
        for value in (True, float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_sovereign_macro_diagnostics(pd.DataFrame({"Year":[2020], "Value":[value]}))

    def test_rejects_invalid_frame_and_empty_input(self):
        with self.assertRaises(TypeError):
            build_sovereign_macro_diagnostics([{"Year":2020, "Value":1}])
        with self.assertRaises(ValueError):
            build_sovereign_macro_diagnostics(pd.DataFrame(columns=["Year", "Value"]))


if __name__ == "__main__":
    unittest.main()

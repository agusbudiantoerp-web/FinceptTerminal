import unittest

import pandas as pd

from streamlit_app.fx_exposure_sensitivity import calculate_fx_exposure_sensitivity


class FXExposureSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.positions = pd.DataFrame({
            "Symbol": ["AAA", "BBB", "CCC"],
            "Currency": ["USD", "USD", "EUR"],
            "Market Value (Base)": [600.0, 400.0, 500.0],
        })

    def test_currency_and_position_impacts_reconcile(self):
        detail, currencies, summary = calculate_fx_exposure_sensitivity(
            self.positions, {"USD": -10, "EUR": 5}
        )
        self.assertAlmostEqual(summary["base_exposure"], 1500.0)
        self.assertAlmostEqual(summary["fx_pnl_impact"], -75.0)
        self.assertAlmostEqual(summary["stressed_market_value"], 1425.0)
        self.assertAlmostEqual(detail["FX P&L Impact (Base)"].sum(), -75.0)
        self.assertAlmostEqual(currencies["FX P&L Impact (Base)"].sum(), -75.0)

    def test_unspecified_currency_receives_zero_shock(self):
        detail, _, summary = calculate_fx_exposure_sensitivity(self.positions, {"USD": -10})
        self.assertAlmostEqual(summary["fx_pnl_impact"], -100.0)
        self.assertEqual(float(detail.loc[detail["Currency"] == "EUR", "FX Shock %"].iloc[0]), 0.0)

    def test_positive_and_negative_currency_shocks_offset(self):
        _, _, summary = calculate_fx_exposure_sensitivity(
            self.positions, {"USD": 10, "EUR": -20}
        )
        self.assertAlmostEqual(summary["fx_pnl_impact"], 0.0)

    def test_invalid_shocks_and_exposures_are_rejected(self):
        for shock in (True, float("nan"), float("inf"), -101, 101, "bad"):
            with self.subTest(shock=shock), self.assertRaises(ValueError):
                calculate_fx_exposure_sensitivity(self.positions, {"USD": shock})
        with self.assertRaises(ValueError):
            calculate_fx_exposure_sensitivity(self.positions, {"GBP": 5})
        with self.assertRaises(ValueError):
            calculate_fx_exposure_sensitivity(self.positions, {})
        bad = self.positions.copy()
        bad.loc[0, "Market Value (Base)"] = -1
        with self.assertRaises(ValueError):
            calculate_fx_exposure_sensitivity(bad, {"USD": 5})

    def test_missing_columns_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing columns"):
            calculate_fx_exposure_sensitivity(
                self.positions.drop(columns=["Currency"]), {"USD": 5}
            )


if __name__ == "__main__":
    unittest.main()

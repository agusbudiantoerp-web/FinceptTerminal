import unittest
import pandas as pd

from streamlit_app.sovereign_risk_intelligence import build_sovereign_creditor_concentration


class SovereignCreditorConcentrationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            {"Instrument": "A", "Currency": "IDR", "Principal": 60.0, "Maturity Date": "2028-01-01", "Coupon Type": "Fixed", "Creditor Type": "Domestic"},
            {"Instrument": "B", "Currency": "IDR", "Principal": 40.0, "Maturity Date": "2030-01-01", "Coupon Type": "Floating", "Creditor Type": "Foreign"},
            {"Instrument": "C", "Currency": "USD", "Principal": 25.0, "Maturity Date": "2027-01-01", "Coupon Type": "Fixed", "Creditor Type": "Foreign"},
        ])

    def test_shares_hhi_and_maturity_are_currency_specific(self):
        result = build_sovereign_creditor_concentration(self.frame, "2026-01-01")
        idr = result[result["Currency"] == "IDR"].set_index("Creditor Type")
        self.assertAlmostEqual(idr.loc["Domestic", "Creditor share (%)"], 60.0)
        self.assertAlmostEqual(idr.loc["Foreign", "Creditor share (%)"], 40.0)
        self.assertAlmostEqual(idr["Creditor concentration HHI"].iloc[0], 5200.0)
        self.assertAlmostEqual(idr.loc["Foreign", "Floating-rate share (%)"], 100.0)
        self.assertEqual(set(result["Currency"]), {"IDR", "USD"})
        self.assertAlmostEqual(result[result["Currency"] == "USD"]["Creditor share (%)"].sum(), 100.0)

    def test_rejects_missing_category_duplicate_and_invalid_principal(self):
        with self.assertRaises(ValueError):
            build_sovereign_creditor_concentration(self.frame.drop(columns=["Creditor Type"]), "2026-01-01")
        duplicate = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            build_sovereign_creditor_concentration(duplicate, "2026-01-01")
        invalid = self.frame.copy()
        invalid.loc[0, "Principal"] = float("inf")
        with self.assertRaises(ValueError):
            build_sovereign_creditor_concentration(invalid, "2026-01-01")

    def test_rejects_past_maturity_and_invalid_coupon(self):
        past = self.frame.copy()
        past.loc[0, "Maturity Date"] = "2025-12-31"
        with self.assertRaises(ValueError):
            build_sovereign_creditor_concentration(past, "2026-01-01")
        invalid = self.frame.copy()
        invalid.loc[0, "Coupon Type"] = "Unknown"
        with self.assertRaises(ValueError):
            build_sovereign_creditor_concentration(invalid, "2026-01-01")


if __name__ == "__main__":
    unittest.main()

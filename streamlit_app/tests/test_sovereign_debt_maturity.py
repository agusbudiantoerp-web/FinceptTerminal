import unittest
import pandas as pd

from streamlit_app.sovereign_risk_intelligence import build_sovereign_debt_maturity_profile


class SovereignDebtMaturityTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            {"Instrument": "A", "Currency": "IDR", "Principal": 100, "Maturity Date": "2027-01-01", "Coupon Type": "Floating", "Creditor Type": "Domestic"},
            {"Instrument": "B", "Currency": "USD", "Principal": 300, "Maturity Date": "2031-01-01", "Coupon Type": "Fixed", "Creditor Type": "External"},
            {"Instrument": "C", "Currency": "IDR", "Principal": 600, "Maturity Date": "2038-01-01", "Coupon Type": "Fixed", "Creditor Type": "Domestic"},
        ])

    def test_principal_and_currency_shares_reconcile(self):
        detail, ladder, summary = build_sovereign_debt_maturity_profile(self.frame, "2026-01-01")
        self.assertAlmostEqual(detail["Principal"].sum(), 1000)
        self.assertAlmostEqual(ladder["Principal share (%)"].sum(), 100)
        self.assertAlmostEqual(summary["currency_profile"]["Principal share (%)"].sum(), 100)

    def test_weighted_maturity_and_short_term_exposure(self):
        _, _, summary = build_sovereign_debt_maturity_profile(self.frame, "2026-01-01")
        self.assertGreater(summary["Weighted average maturity (days)"], 365)
        self.assertAlmostEqual(summary["Principal due within 1Y (%)"], 0)
        self.assertAlmostEqual(summary["Floating-rate principal share (%)"], 10)

    def test_rejects_duplicate_instruments_and_invalid_principal(self):
        duplicate = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            build_sovereign_debt_maturity_profile(duplicate, "2026-01-01")
        invalid = self.frame.copy()
        invalid.loc[0, "Principal"] = float("inf")
        with self.assertRaises(ValueError):
            build_sovereign_debt_maturity_profile(invalid, "2026-01-01")

    def test_rejects_past_maturity_and_missing_columns(self):
        past = self.frame.copy()
        past.loc[0, "Maturity Date"] = "2025-01-01"
        with self.assertRaises(ValueError):
            build_sovereign_debt_maturity_profile(past, "2026-01-01")
        with self.assertRaises(ValueError):
            build_sovereign_debt_maturity_profile(self.frame.drop(columns=["Currency"]), "2026-01-01")


if __name__ == "__main__":
    unittest.main()

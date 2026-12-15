import unittest
import pandas as pd

from streamlit_app.sovereign_risk_intelligence import build_sovereign_debt_redemption_wall


class SovereignDebtRedemptionWallTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            {"Instrument":"A","Currency":"IDR","Principal":100.0,"Maturity Date":"2027-06-30","Coupon Type":"Fixed"},
            {"Instrument":"B","Currency":"IDR","Principal":200.0,"Maturity Date":"2029-06-30","Coupon Type":"Floating"},
            {"Instrument":"C","Currency":"USD","Principal":50.0,"Maturity Date":"2028-06-30","Coupon Type":"Fixed"},
        ])

    def test_schedule_is_currency_separated_and_cumulative_shares_reconcile(self):
        schedule, summary = build_sovereign_debt_redemption_wall(self.frame, "2026-01-01")
        self.assertEqual(set(schedule["Currency"]), {"IDR", "USD"})
        idr = schedule[schedule["Currency"] == "IDR"]
        self.assertAlmostEqual(idr["Annual redemption share (%)"].sum(), 100.0)
        self.assertAlmostEqual(idr.iloc[-1]["Cumulative redemption share (%)"], 100.0)
        self.assertEqual(float(summary.loc[summary["Currency"] == "IDR", "Total principal"].iloc[0]), 300.0)

    def test_near_term_concentration_uses_day_horizons(self):
        _, summary = build_sovereign_debt_redemption_wall(self.frame, "2026-01-01")
        idr = summary[summary["Currency"] == "IDR"].iloc[0]
        self.assertGreater(idr["Due within 1Y (%)"], 0.0)
        self.assertEqual(idr["Due within 3Y (%)"], 100.0)

    def test_floating_rate_share_is_reported_per_maturity_year(self):
        schedule, _ = build_sovereign_debt_redemption_wall(self.frame, "2026-01-01")
        row = schedule[(schedule["Currency"] == "IDR") & (schedule["Maturity Year"] == 2029)].iloc[0]
        self.assertAlmostEqual(row["Floating-rate share (%)"], 100.0)

    def test_rejects_duplicate_instruments_invalid_principal_and_past_maturity(self):
        duplicate = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            build_sovereign_debt_redemption_wall(duplicate, "2026-01-01")
        bad = self.frame.copy()
        bad.loc[0, "Principal"] = -1
        with self.assertRaises(ValueError):
            build_sovereign_debt_redemption_wall(bad, "2026-01-01")
        past = self.frame.copy()
        past.loc[0, "Maturity Date"] = "2025-12-31"
        with self.assertRaises(ValueError):
            build_sovereign_debt_redemption_wall(past, "2026-01-01")


if __name__ == "__main__":
    unittest.main()

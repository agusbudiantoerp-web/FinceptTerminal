import unittest
import pandas as pd

from streamlit_app.sovereign_risk_intelligence import build_sovereign_refinancing_rate_sensitivity


class SovereignRefinancingRateSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            {"Instrument": "FIX26", "Currency": "IDR", "Principal": 100.0, "Maturity Date": "2026-07-01", "Coupon Type": "Fixed"},
            {"Instrument": "FIX28", "Currency": "IDR", "Principal": 200.0, "Maturity Date": "2028-07-01", "Coupon Type": "Fixed"},
            {"Instrument": "FLT30", "Currency": "IDR", "Principal": 50.0, "Maturity Date": "2030-07-01", "Coupon Type": "Floating"},
            {"Instrument": "USD27", "Currency": "USD", "Principal": 25.0, "Maturity Date": "2027-07-01", "Coupon Type": "Fixed"},
        ])

    def test_floating_reprices_immediately_and_fixed_only_after_maturity(self):
        result = build_sovereign_refinancing_rate_sensitivity(self.frame, "2026-01-01", 200, 4)
        idr = result[result["Currency"] == "IDR"].set_index("Horizon year")
        self.assertAlmostEqual(idr.loc[1, "Total repriced principal"], 150.0)
        self.assertAlmostEqual(idr.loc[2, "Total repriced principal"], 150.0)
        self.assertAlmostEqual(idr.loc[3, "Total repriced principal"], 350.0)
        self.assertAlmostEqual(idr.loc[3, "Incremental annual interest run-rate"], 7000000.0)

    def test_currency_exposure_is_never_combined(self):
        result = build_sovereign_refinancing_rate_sensitivity(self.frame, "2026-01-01", 100, 2)
        self.assertEqual(set(result["Currency"]), {"IDR", "USD"})
        self.assertEqual(len(result), 4)
        usd = result[result["Currency"] == "USD"].iloc[-1]
        self.assertAlmostEqual(usd["Total repriced principal"], 25.0)
        self.assertAlmostEqual(usd["Incremental annual interest run-rate"], 250000.0)

    def test_negative_shock_produces_negative_incremental_run_rate(self):
        result = build_sovereign_refinancing_rate_sensitivity(self.frame, "2026-01-01", -100, 1)
        self.assertTrue((result["Incremental annual interest run-rate"] <= 0).all())

    def test_rejects_invalid_coupon_type_shock_horizon_and_past_maturity(self):
        invalid = self.frame.copy()
        invalid.loc[0, "Coupon Type"] = "Unknown"
        with self.assertRaises(ValueError):
            build_sovereign_refinancing_rate_sensitivity(invalid, "2026-01-01", 100, 2)
        with self.assertRaises(ValueError):
            build_sovereign_refinancing_rate_sensitivity(self.frame, "2026-01-01", 3000, 2)
        with self.assertRaises(ValueError):
            build_sovereign_refinancing_rate_sensitivity(self.frame, "2026-01-01", 100, 0)
        past = self.frame.copy()
        past.loc[0, "Maturity Date"] = "2025-12-31"
        with self.assertRaises(ValueError):
            build_sovereign_refinancing_rate_sensitivity(past, "2026-01-01", 100, 2)


if __name__ == "__main__":
    unittest.main()

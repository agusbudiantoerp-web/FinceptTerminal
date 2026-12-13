import unittest

import pandas as pd

from streamlit_app.bond_ladder_ldi import (
    analyze_ldi_rate_scenarios,
    build_bond_cashflows,
    build_dated_cashflow_matching,
    validate_liabilities,
)


class BondLadderAdvancedTests(unittest.TestCase):
    def setUp(self):
        self.assets = pd.DataFrame([
            {"bond_id": "B1", "coupon_rate": 0.05, "maturity_date": "2027-12-31",
             "face_value": 1000, "quantity": 10, "frequency": 2},
            {"bond_id": "B2", "coupon_rate": 0.06, "maturity_date": "2029-12-31",
             "face_value": 1000, "quantity": 5, "frequency": 1},
        ])
        self.liabilities = pd.DataFrame([
            {"liability_id": "L1", "due_date": "2028-06-30", "amount": 4000},
            {"liability_id": "L2", "due_date": "2030-06-30", "amount": 3000},
        ])
        self.as_of = "2026-12-31"

    def test_dated_matching_detects_fully_covered_liabilities(self):
        assets = pd.DataFrame({
            "payment_date": pd.to_datetime(["2027-12-31", "2029-12-31"]),
            "cashflow": [5000.0, 5000.0],
        })
        liabilities = pd.DataFrame({
            "payment_date": pd.to_datetime(["2028-06-30", "2030-06-30"]),
            "cashflow": [4000.0, 3000.0],
        })
        ladder, metrics = build_dated_cashflow_matching(assets, liabilities)
        self.assertTrue(metrics["fully_cashflow_matched"])
        self.assertIsNone(metrics["first_funding_shortfall_date"])
        self.assertGreaterEqual(metrics["terminal_surplus"], 0)
        self.assertEqual(len(ladder), 4)

    def test_dated_matching_identifies_first_shortfall_date(self):
        assets = pd.DataFrame({
            "payment_date": pd.to_datetime(["2028-12-31"]),
            "cashflow": [1000.0],
        })
        liabilities = pd.DataFrame({
            "payment_date": pd.to_datetime(["2027-12-31", "2029-12-31"]),
            "cashflow": [2000.0, 1000.0],
        })
        _, metrics = build_dated_cashflow_matching(assets, liabilities)
        self.assertFalse(metrics["fully_cashflow_matched"])
        self.assertEqual(metrics["first_funding_shortfall_date"], "2027-12-31")
        self.assertLess(metrics["minimum_cumulative_surplus"], 0)

    def test_rejects_negative_asset_cashflow(self):
        assets = pd.DataFrame({"payment_date": ["2028-01-01"], "cashflow": [-1.0]})
        liabilities = pd.DataFrame({"payment_date": ["2028-02-01"], "cashflow": [1.0]})
        with self.assertRaisesRegex(ValueError, "non-negative"):
            build_dated_cashflow_matching(assets, liabilities)

    def test_rate_scenarios_reprice_assets_and_liabilities(self):
        result = analyze_ldi_rate_scenarios(
            self.assets, self.liabilities, self.as_of, 0.05,
            shocks_bps=(-100, 0, 100),
        )
        self.assertEqual(result["Shock (bps)"].tolist(), [-100.0, 0.0, 100.0])
        self.assertTrue((result["Asset PV"] > 0).all())
        self.assertTrue((result["Liability PV"] > 0).all())
        self.assertGreater(result.loc[result["Shock (bps)"] == -100, "Asset PV"].iloc[0],
                           result.loc[result["Shock (bps)"] == 100, "Asset PV"].iloc[0])

    def test_rejects_rate_scenario_below_minus_100_percent(self):
        with self.assertRaisesRegex(ValueError, "greater than -100"):
            analyze_ldi_rate_scenarios(
                self.assets, self.liabilities, self.as_of, 0.01,
                shocks_bps=(-20000,),
            )


if __name__ == "__main__":
    unittest.main()

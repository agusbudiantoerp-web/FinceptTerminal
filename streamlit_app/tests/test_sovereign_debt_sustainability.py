import unittest

import pandas as pd

from streamlit_app.sovereign_risk_intelligence import build_sovereign_debt_sustainability


class SovereignDebtSustainabilityTests(unittest.TestCase):
    def test_debt_stable_when_primary_balance_equals_stabilizing_balance(self):
        result = build_sovereign_debt_sustainability(60, 5, 5, 0, years=3)
        self.assertTrue((result["Closing debt (% GDP)"].round(10) == 60).all())
        self.assertTrue((result["Debt direction"] == "Stable").all())

    def test_primary_surplus_reduces_debt_and_deficit_increases_debt(self):
        surplus = build_sovereign_debt_sustainability(60, 5, 5, 2, years=2)
        deficit = build_sovereign_debt_sustainability(60, 5, 5, -2, years=2)
        self.assertLess(surplus["Closing debt (% GDP)"].iloc[-1], 60)
        self.assertGreater(deficit["Closing debt (% GDP)"].iloc[-1], 60)

    def test_debt_change_reconciles_snowball_and_primary_balance_effects(self):
        result = build_sovereign_debt_sustainability(60, 4, 6, 1.5, years=4)
        self.assertTrue(
            (result["Debt dynamics reconciliation (pp GDP)"] -
             result["Debt change (pp GDP)"]).abs().lt(1e-10).all()
        )
        self.assertTrue(
            (result["Snowball effect (pp GDP)"] -
             result["Stabilizing primary balance (% GDP)"]).abs().lt(1e-12).all()
        )
        self.assertTrue(
            (result["Primary balance contribution (pp GDP)"] == -1.5).all()
        )

    def test_shocks_are_applied_to_each_projection_year(self):
        base = build_sovereign_debt_sustainability(60, 5, 5, 0, years=1)
        shocked = build_sovereign_debt_sustainability(
            60, 5, 5, 0, years=1, growth_shock_pp=-2, interest_shock_pp=2
        )
        self.assertGreater(shocked["Closing debt (% GDP)"].iloc[0],
                           base["Closing debt (% GDP)"].iloc[0])
        self.assertEqual(shocked["Nominal GDP growth (%)"].iloc[0], 3)
        self.assertEqual(shocked["Effective interest rate (%)"].iloc[0], 7)

    def test_rejects_invalid_inputs(self):
        for kwargs in (
            {"initial_debt_pct_gdp": -1},
            {"nominal_gdp_growth_pct": -100},
            {"effective_interest_rate_pct": float("inf")},
            {"years": 0},
            {"years": 31},
        ):
            values = dict(initial_debt_pct_gdp=60, nominal_gdp_growth_pct=5,
                          effective_interest_rate_pct=5, primary_balance_pct_gdp=0)
            values.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_sovereign_debt_sustainability(**values)


if __name__ == "__main__":
    unittest.main()

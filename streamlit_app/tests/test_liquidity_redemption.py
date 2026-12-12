import unittest

import pandas as pd

from streamlit_app.liquidity_redemption import (
    analyze_liquidity,
    build_redemption_liquidation_plan,
)


class LiquidityRedemptionTests(unittest.TestCase):
    def setUp(self):
        self.holdings = pd.DataFrame([
            {"Symbol": "ILLIQ", "Market Value": 500000, "Average Daily Value": 100000,
             "Spread bps": 30, "Asset Class": "Equity"},
            {"Symbol": "LIQ", "Market Value": 1000000, "Average Daily Value": 1000000,
             "Spread bps": 4, "Asset Class": "Equity"},
            {"Symbol": "MID", "Market Value": 500000, "Average Daily Value": 300000,
             "Spread bps": 12, "Asset Class": "Bond"},
        ])

    def test_cost_aware_plan_uses_cheapest_capacity_first(self):
        result = analyze_liquidity(self.holdings, horizon_days=3)
        plan = build_redemption_liquidation_plan(result, 100000)
        first = plan["plan"].iloc[0]
        self.assertEqual(first["Symbol"], "LIQ")
        self.assertAlmostEqual(plan["allocated"], 100000)
        self.assertTrue(plan["fully_funded"])
        self.assertAlmostEqual(plan["funding_gap"], 0.0)

    def test_plan_reports_funding_gap_when_capacity_is_insufficient(self):
        result = analyze_liquidity(self.holdings, participation_rate=0.01,
                                   stressed_volume_factor=0.05, horizon_days=1)
        plan = build_redemption_liquidation_plan(result, 10000000)
        self.assertFalse(plan["fully_funded"])
        self.assertGreater(plan["funding_gap"], 0)
        self.assertAlmostEqual(plan["allocated"] + plan["funding_gap"], 10000000)

    def test_plan_cost_reconciles_to_allocations(self):
        result = analyze_liquidity(self.holdings, horizon_days=5)
        plan = build_redemption_liquidation_plan(result, 250000)
        expected = (plan["plan"]["Redemption Allocation"] *
                    plan["plan"]["Estimated Cost bps"] / 10000).sum()
        self.assertAlmostEqual(plan["estimated_execution_cost"], expected)

    def test_rejects_non_integer_horizon(self):
        with self.assertRaisesRegex(ValueError, "bilangan bulat"):
            analyze_liquidity(self.holdings, horizon_days=2.5)

    def test_rejects_duplicate_symbols_in_plan(self):
        result = analyze_liquidity(self.holdings, horizon_days=2)
        duplicated = pd.concat([result, result.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            build_redemption_liquidation_plan(duplicated, 1000)


if __name__ == "__main__":
    unittest.main()

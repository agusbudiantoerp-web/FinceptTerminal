import unittest

import pandas as pd

from streamlit_app.liquidity_redemption import (
    analyze_liquidity,
    build_redemption_liquidation_plan,
    calculate_liquidity_adjusted_var,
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


    def test_liquidity_adjusted_var_adds_cost_to_historical_var(self):
        dates = pd.date_range("2024-01-01", periods=90, freq="B")
        returns = pd.DataFrame({
            "Date": dates,
            "ILLIQ": [(-0.025 if i in (20, 45, 70) else 0.001) for i in range(90)],
            "LIQ": [(-0.012 if i in (20, 45, 70) else 0.0005) for i in range(90)],
            "MID": [(-0.018 if i in (20, 45, 70) else 0.0008) for i in range(90)],
        })
        result = calculate_liquidity_adjusted_var(returns, self.holdings, confidence=0.95)
        self.assertGreaterEqual(result["liquidity_adjusted_var_amount"], result["historical_var_amount"])
        self.assertGreaterEqual(result["liquidity_adjusted_es_amount"], result["historical_es_amount"])
        self.assertGreaterEqual(result["liquidation_cost_on_var"], 0)
        self.assertEqual(result["observations"], 90)

    def test_configurable_confidence_increases_historical_tail_risk(self):
        dates = pd.date_range("2024-01-01", periods=120, freq="B")
        shock = [-0.04, -0.03, -0.02, -0.015, -0.01]
        returns = pd.DataFrame({
            "Date": dates,
            "ILLIQ": [shock[i % len(shock)] if i < 10 else 0.001 for i in range(120)],
            "LIQ": [shock[i % len(shock)] * 0.5 if i < 10 else 0.0005 for i in range(120)],
            "MID": [shock[i % len(shock)] * 0.7 if i < 10 else 0.0008 for i in range(120)],
        })
        var90 = calculate_liquidity_adjusted_var(returns, self.holdings, confidence=0.90)
        var99 = calculate_liquidity_adjusted_var(returns, self.holdings, confidence=0.99)
        self.assertGreaterEqual(var99["historical_var_amount"], var90["historical_var_amount"])
        self.assertGreaterEqual(var99["historical_es_amount"], var90["historical_es_amount"])
        self.assertIn("es_liquidation_plan", var99)
        es_plan = var99["es_liquidation_plan"]
        self.assertAlmostEqual(
            float(es_plan["Redemption Allocation"].sum()) + var99["es_liquidation_funding_gap"],
            var99["historical_es_amount"]
        )
        self.assertGreaterEqual(var99["liquidity_adjusted_es_amount"], var99["historical_es_amount"])

    def test_lvar_rejects_missing_asset_return_columns(self):
        returns = pd.DataFrame({
            "Date": pd.date_range("2024-01-01", periods=40, freq="B"),
            "LIQ": [0.001] * 40,
        })
        with self.assertRaisesRegex(ValueError, "tidak memiliki kolom"):
            calculate_liquidity_adjusted_var(returns, self.holdings)

    def test_lvar_rejects_insufficient_history(self):
        returns = pd.DataFrame({
            "Date": pd.date_range("2024-01-01", periods=20, freq="B"),
            "ILLIQ": [0.001] * 20, "LIQ": [0.001] * 20, "MID": [0.001] * 20,
        })
        with self.assertRaisesRegex(ValueError, "Minimal 30"):
            calculate_liquidity_adjusted_var(returns, self.holdings)

    def test_rejects_duplicate_symbols_in_plan(self):
        result = analyze_liquidity(self.holdings, horizon_days=2)
        duplicated = pd.concat([result, result.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            build_redemption_liquidation_plan(duplicated, 1000)


if __name__ == "__main__":
    unittest.main()

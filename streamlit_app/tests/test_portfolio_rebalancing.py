from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio_rebalancing import calculate_rebalance


def holdings():
    return pd.DataFrame({
        "Ticker": ["AAA", "BBB"],
        "Current Value": [60_000.0, 40_000.0],
        "Target Weight": [0.5, 0.5],
    })


class PortfolioRebalancingValidationTests(unittest.TestCase):
    def test_reconciles_portfolio_targets_and_costs(self):
        result = calculate_rebalance(holdings(), transaction_cost_bps=10, cash_reserve_pct=10)
        summary = result["summary"]
        self.assertAlmostEqual(summary["portfolio_value"], 100_000)
        self.assertAlmostEqual(summary["investable_value"], 90_000)
        self.assertAlmostEqual(summary["cash_reserve"], 10_000)
        self.assertAlmostEqual(summary["buys"], 5_000)
        self.assertAlmostEqual(summary["sells"], 15_000)
        self.assertAlmostEqual(summary["gross_traded"], 20_000)
        self.assertAlmostEqual(summary["estimated_cost"], 20)
        self.assertAlmostEqual(result["trades"]["Target Value"].sum(), 90_000)

    def test_rejects_boolean_holdings(self):
        for column in ("Current Value", "Target Weight"):
            frame = holdings().astype({column: "object"})
            frame.loc[0, column] = True
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "boolean"):
                calculate_rebalance(frame)

    def test_rejects_boolean_parameters(self):
        for name in ("transaction_cost_bps", "min_trade_value", "drift_threshold_pct", "cash_reserve_pct"):
            with self.subTest(parameter=name), self.assertRaisesRegex(ValueError, "boolean"):
                calculate_rebalance(holdings(), **{name: True})

    def test_rejects_missing_and_duplicate_tickers(self):
        frame = holdings()
        frame.loc[0, "Ticker"] = None
        with self.assertRaisesRegex(ValueError, "Ticker"):
            calculate_rebalance(frame)
        frame = holdings()
        frame.loc[1, "Ticker"] = "aaa"
        with self.assertRaisesRegex(ValueError, "unique"):
            calculate_rebalance(frame)

    def test_rejects_duplicate_input_columns(self):
        frame = holdings()
        frame.columns = ["Ticker", "Current Value", "Current Value"]
        with self.assertRaisesRegex(ValueError, "columns must be unique"):
            calculate_rebalance(frame)

    def test_rejects_nonfinite_and_overflowed_inputs(self):
        frame = holdings()
        frame.loc[0, "Current Value"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_rebalance(frame)
        frame = pd.DataFrame({
            "Ticker": ["AAA", "BBB"],
            "Current Value": [1e308, 1e308],
            "Target Weight": [0.5, 0.5],
        })
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_rebalance(frame)

    def test_rejects_target_weights_that_do_not_sum_to_one(self):
        frame = holdings()
        frame["Target Weight"] = [0.6, 0.6]
        with self.assertRaisesRegex(ValueError, "sum to 100%"):
            calculate_rebalance(frame)



    def test_lot_aware_execution_plan_sizes_sells_then_cash_limited_buys(self):
        from portfolio_rebalancing import build_execution_plan
        trades = pd.DataFrame([
            {"Ticker": "AAA", "Trade Value": -3000.0, "Estimated Cost": 3.0},
            {"Ticker": "BBB", "Trade Value": 5000.0, "Estimated Cost": 5.0},
        ])
        inputs = pd.DataFrame([
            {"Ticker": "AAA", "Market Price": 100.0, "Current Quantity": 20, "Lot Size": 10},
            {"Ticker": "BBB", "Market Price": 100.0, "Current Quantity": 0, "Lot Size": 10},
        ])
        result = build_execution_plan(trades, inputs, cash_available=0)
        orders = result["orders"].set_index("Ticker")
        self.assertEqual(orders.loc["AAA", "Planned Quantity"], 20)
        self.assertEqual(orders.loc["AAA", "Executable Trade Value"], -2000)
        self.assertEqual(orders.loc["BBB", "Planned Quantity"], 10)
        self.assertEqual(orders.loc["BBB", "Executable Trade Value"], 1000)
        self.assertGreater(result["summary"]["unfilled_trade_value"], 0)
        self.assertGreaterEqual(result["summary"]["ending_cash"], -1e-8)

    def test_execution_plan_rejects_missing_price_or_insufficient_symbols(self):
        from portfolio_rebalancing import build_execution_plan
        trades = pd.DataFrame([{"Ticker": "AAA", "Trade Value": 1000.0, "Estimated Cost": 1.0}])
        with self.assertRaisesRegex(ValueError, "require Ticker"):
            build_execution_plan(trades, pd.DataFrame([{"Ticker": "AAA"}]))
        with self.assertRaisesRegex(ValueError, "match"):
            build_execution_plan(trades, pd.DataFrame([{"Ticker": "BBB", "Market Price": 10, "Current Quantity": 0}]))

    def test_execution_plan_caps_sells_at_available_quantity_and_respects_lot(self):
        from portfolio_rebalancing import build_execution_plan
        trades = pd.DataFrame([{"Ticker": "AAA", "Trade Value": -2500.0, "Estimated Cost": 2.5}])
        inputs = pd.DataFrame([{"Ticker": "AAA", "Market Price": 100, "Current Quantity": 15, "Lot Size": 10}])
        result = build_execution_plan(trades, inputs)
        order = result["orders"].iloc[0]
        self.assertEqual(order["Planned Quantity"], 10)
        self.assertEqual(order["Execution Status"], "READY")
        self.assertEqual(order["Residual Trade Value"], -1500)

    def test_execution_plan_estimates_tax_on_positive_realized_gains(self):
        from portfolio_rebalancing import build_execution_plan
        trades = pd.DataFrame([{"Ticker": "AAA", "Trade Value": -2000.0, "Estimated Cost": 2.0}])
        inputs = pd.DataFrame([{"Ticker": "AAA", "Market Price": 120.0, "Current Quantity": 20,
                                "Lot Size": 1, "Cost Basis": 100.0}])
        result = build_execution_plan(trades, inputs, cash_available=0, capital_gains_tax_rate=0.20)
        order = result["orders"].iloc[0]
        self.assertEqual(order["Planned Quantity"], 16)
        self.assertAlmostEqual(order["Estimated Realized Gain"], 320.0)
        self.assertAlmostEqual(order["Estimated Capital Gains Tax"], 64.0)
        self.assertAlmostEqual(result["summary"]["estimated_capital_gains_tax"], 64.0)
        self.assertAlmostEqual(result["summary"]["ending_cash"], 1854.08)

    def test_no_cost_basis_is_not_imputed_and_no_tax_is_assumed(self):
        from portfolio_rebalancing import build_execution_plan
        trades = pd.DataFrame([{"Ticker": "AAA", "Trade Value": -1000.0, "Estimated Cost": 1.0}])
        inputs = pd.DataFrame([{"Ticker": "AAA", "Market Price": 100.0, "Current Quantity": 20}])
        result = build_execution_plan(trades, inputs, capital_gains_tax_rate=0.25)
        order = result["orders"].iloc[0]
        self.assertTrue(pd.isna(order["Estimated Realized Gain"]))
        self.assertEqual(order["Estimated Capital Gains Tax"], 0.0)
        self.assertEqual(result["summary"]["sell_orders_with_cost_basis"], 0)

    def test_cost_basis_and_tax_rate_validation(self):
        from portfolio_rebalancing import build_execution_plan
        trades = pd.DataFrame([{"Ticker": "AAA", "Trade Value": -1000.0, "Estimated Cost": 1.0}])
        base = {"Ticker": "AAA", "Market Price": 100.0, "Current Quantity": 20}
        for basis in (True, 0.0, float("inf"), "bad"):
            inputs = pd.DataFrame([{**base, "Cost Basis": basis}])
            with self.subTest(basis=basis), self.assertRaises(ValueError):
                build_execution_plan(trades, inputs)
        inputs = pd.DataFrame([{**base, "Cost Basis": 90.0}])
        for rate in (True, -0.01, 1.01, float("nan")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                build_execution_plan(trades, inputs, capital_gains_tax_rate=rate)

    def test_optimizer_handoff_builds_exact_target_frame(self):
        from portfolio_rebalancing import build_optimizer_rebalance_input
        frame = build_optimizer_rebalance_input(
            {"bbca.jk": 0.6, "SPY": 0.4},
            {"BBCA.JK": 70_000, "SPY": 30_000},
        )
        self.assertEqual(frame["Ticker"].tolist(), ["BBCA.JK", "SPY"])
        self.assertEqual(frame["Current Value"].tolist(), [70_000, 30_000])
        self.assertEqual(frame["Target Weight"].tolist(), [0.6, 0.4])

    def test_optimizer_handoff_rejects_mismatched_symbols_and_weights(self):
        from portfolio_rebalancing import build_optimizer_rebalance_input
        with self.assertRaisesRegex(ValueError, "match"):
            build_optimizer_rebalance_input({"AAA": 1.0}, {"BBB": 100})
        with self.assertRaisesRegex(ValueError, "sum to 100"):
            build_optimizer_rebalance_input({"AAA": 0.6, "BBB": 0.6}, {"AAA": 50, "BBB": 50})

    def test_optimizer_handoff_rejects_nonfinite_or_boolean_values(self):
        from portfolio_rebalancing import build_optimizer_rebalance_input
        with self.assertRaisesRegex(ValueError, "boolean"):
            build_optimizer_rebalance_input({"AAA": True}, {"AAA": 100})
        with self.assertRaisesRegex(ValueError, "finite"):
            build_optimizer_rebalance_input({"AAA": 1.0}, {"AAA": float("inf")})
        with self.assertRaisesRegex(ValueError, "positive"):
            build_optimizer_rebalance_input({"AAA": 1.0}, {"AAA": 0})


    def test_execution_plan_rejects_duplicate_and_null_trade_tickers(self):
        from portfolio_rebalancing import build_execution_plan
        inputs = pd.DataFrame([{"Ticker": "AAA", "Market Price": 10, "Current Quantity": 10}])
        trade = {"Ticker": "AAA", "Trade Value": 100, "Estimated Cost": 1}
        with self.assertRaisesRegex(ValueError, "unique"):
            build_execution_plan(pd.DataFrame([trade, trade]), inputs)
        bad = pd.DataFrame([{"Ticker": None, "Trade Value": 100, "Estimated Cost": 1}])
        with self.assertRaisesRegex(ValueError, "valid ticker"):
            build_execution_plan(bad, inputs)

    def test_execution_plan_rejects_invalid_trade_values_and_costs(self):
        from portfolio_rebalancing import build_execution_plan
        inputs = pd.DataFrame([{"Ticker": "AAA", "Market Price": 10, "Current Quantity": 10}])
        for invalid in (float("inf"), True, "not-a-number"):
            trades = pd.DataFrame([{"Ticker": "AAA", "Trade Value": invalid, "Estimated Cost": 1}])
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                build_execution_plan(trades, inputs)
        negative_cost = pd.DataFrame([{"Ticker": "AAA", "Trade Value": 100, "Estimated Cost": -1}])
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            build_execution_plan(negative_cost, inputs)
        excessive_cost = pd.DataFrame([{"Ticker": "AAA", "Trade Value": 100, "Estimated Cost": 101}])
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            build_execution_plan(excessive_cost, inputs)

    def test_execution_plan_rejects_null_execution_ticker(self):
        from portfolio_rebalancing import build_execution_plan
        trades = pd.DataFrame([{"Ticker": "AAA", "Trade Value": 100, "Estimated Cost": 1}])
        inputs = pd.DataFrame([{"Ticker": None, "Market Price": 10, "Current Quantity": 0}])
        with self.assertRaisesRegex(ValueError, "non-empty and unique"):
            build_execution_plan(trades, inputs)


if __name__ == "__main__":
    unittest.main()

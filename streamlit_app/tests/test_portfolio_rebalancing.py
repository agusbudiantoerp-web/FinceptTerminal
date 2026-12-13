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
        self.assertAlmostEqual(summary["buys"], 10_000)
        self.assertAlmostEqual(summary["sells"], 15_000)
        self.assertAlmostEqual(summary["gross_traded"], 25_000)
        self.assertAlmostEqual(summary["estimated_cost"], 25)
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


if __name__ == "__main__":
    unittest.main()

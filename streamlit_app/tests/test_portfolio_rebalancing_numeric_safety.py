import unittest

import pandas as pd

from streamlit_app.portfolio_rebalancing import calculate_rebalance


class PortfolioRebalancingNumericSafetyTests(unittest.TestCase):
    def setUp(self):
        self.holdings = pd.DataFrame([
            {"Ticker": "AAA", "Current Value": 60_000, "Target Weight": 0.5},
            {"Ticker": "BBB", "Current Value": 40_000, "Target Weight": 0.5},
        ])

    def test_empty_holdings_rejected(self):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            calculate_rebalance(pd.DataFrame(columns=["Ticker", "Current Value", "Target Weight"]))

    def test_overflowed_portfolio_value_rejected(self):
        frame = pd.DataFrame([
            {"Ticker": "AAA", "Current Value": 1e308, "Target Weight": 0.5},
            {"Ticker": "BBB", "Current Value": 1e308, "Target Weight": 0.5},
        ])
        with self.assertRaisesRegex(ValueError, "totals must remain finite"):
            calculate_rebalance(frame)

    def test_overflowed_target_weight_total_rejected(self):
        frame = self.holdings.copy()
        frame["Target Weight"] = [1e308, 1e308]
        with self.assertRaisesRegex(ValueError, "totals must remain finite"):
            calculate_rebalance(frame)

    def test_overflowed_transaction_cost_rejected(self):
        frame = pd.DataFrame([
            {"Ticker": "AAA", "Current Value": 1e308, "Target Weight": 0.0},
            {"Ticker": "BBB", "Current Value": 1e308, "Target Weight": 1.0},
        ])
        # Use finite aggregate portfolio but extreme trade sizing cannot be represented.
        frame.loc[0, "Current Value"] = 1.7e308
        frame.loc[1, "Current Value"] = 1e307
        with self.assertRaisesRegex(ValueError, "totals must remain finite"):
            calculate_rebalance(frame)

    def test_valid_rebalance_preserves_target_and_cost_math(self):
        result = calculate_rebalance(self.holdings, transaction_cost_bps=10)
        self.assertAlmostEqual(result["summary"]["target_weight_sum"], 1.0)
        self.assertGreaterEqual(result["summary"]["estimated_cost"], 0)
        self.assertEqual(len(result["trades"]), 2)


if __name__ == "__main__":
    unittest.main()

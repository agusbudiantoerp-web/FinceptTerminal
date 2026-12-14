from __future__ import annotations

import unittest

import pandas as pd

from streamlit_app.global_derivatives import build_option_strategy_payoff


class OptionStrategyPayoffTests(unittest.TestCase):
    def test_long_call_reports_debit_breakeven_and_bounded_profit(self):
        legs = pd.DataFrame([{"OptionType": "Call", "Side": "Long", "Strike": 100, "Quantity": 1, "Premium": 5}])
        curve, summary = build_option_strategy_payoff(legs, 100, 30, 241, 100)
        self.assertAlmostEqual(summary["net_premium_cashflow"], -500)
        self.assertAlmostEqual(summary["max_loss_in_range"], -500)
        self.assertAlmostEqual(summary["breakevens_in_range"][0], 105, places=6)
        self.assertAlmostEqual(float(curve.iloc[-1]["Strategy P&L"]), 2500, places=6)

    def test_short_put_reports_credit_and_limited_range_profit(self):
        legs = pd.DataFrame([{"OptionType": "Put", "Side": "Short", "Strike": 90, "Quantity": 2, "Premium": 3}])
        _, summary = build_option_strategy_payoff(legs, 100, 30, 241, 100)
        self.assertAlmostEqual(summary["net_premium_cashflow"], 600)
        self.assertAlmostEqual(summary["max_profit_in_range"], 600)
        self.assertAlmostEqual(summary["breakevens_in_range"][0], 87, places=6)

    def test_long_straddle_has_two_legs_and_center_max_loss(self):
        legs = pd.DataFrame([
            {"OptionType": "Call", "Side": "Long", "Strike": 100, "Quantity": 1, "Premium": 4},
            {"OptionType": "Put", "Side": "Long", "Strike": 100, "Quantity": 1, "Premium": 3},
        ])
        _, summary = build_option_strategy_payoff(legs, 100, 30, 241, 100)
        self.assertEqual(summary["legs"], 2)
        self.assertAlmostEqual(summary["max_loss_in_range"], -700)
        self.assertEqual(len(summary["breakevens_in_range"]), 2)
        self.assertAlmostEqual(summary["breakevens_in_range"][0], 93, places=5)
        self.assertAlmostEqual(summary["breakevens_in_range"][1], 107, places=5)

    def test_rejects_invalid_leg_schema_and_values(self):
        with self.assertRaisesRegex(ValueError, "require"):
            build_option_strategy_payoff(pd.DataFrame([{"Side": "Long"}]), 100)
        bad = pd.DataFrame([{"OptionType": "Call", "Side": "Long", "Strike": 100, "Quantity": 1, "Premium": float("inf")}])
        with self.assertRaisesRegex(ValueError, "finite"):
            build_option_strategy_payoff(bad, 100)
        bad["Premium"] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            build_option_strategy_payoff(bad, 100)

    def test_rejects_invalid_range_multiplier_and_resolution(self):
        legs = pd.DataFrame([{"OptionType": "Call", "Side": "Long", "Strike": 100, "Quantity": 1, "Premium": 5}])
        invalid_calls = [
            lambda: build_option_strategy_payoff(legs, 100, price_range_pct=0),
            lambda: build_option_strategy_payoff(legs, 100, contract_multiplier=float("inf")),
            lambda: build_option_strategy_payoff(legs, 100, points=10),
            lambda: build_option_strategy_payoff(legs, float("nan")),
        ]
        for call in invalid_calls:
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()

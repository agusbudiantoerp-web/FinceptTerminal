from __future__ import annotations

import unittest

import pandas as pd

from streamlit_app.options_strategy_builder import (
    evaluate_option_strategy,
    exact_option_strategy_breakevens,
)


class OptionsStrategyBuilderTests(unittest.TestCase):
    def test_exact_long_call_breakeven_is_not_grid_dependent(self):
        legs = pd.DataFrame([{
            "Type": "Call", "Side": "Long", "Quantity": 1,
            "Strike": 100.0, "Premium": 5.0, "IV %": 20.0, "Expiry Days": 30,
        }])
        result = evaluate_option_strategy(100, legs, multiplier=100, points=101)
        self.assertEqual(len(result["break_evens"]), 1)
        self.assertAlmostEqual(result["break_evens"][0], 105.0, places=9)

    def test_exact_strike_kink_break_even_is_detected(self):
        # A 100/110 call debit spread with a 10-point net debit reaches zero
        # exactly at the short strike; the root is a payoff kink.
        legs = pd.DataFrame([
            {"Type": "Call", "Side": "Long", "Quantity": 1, "Strike": 100, "Premium": 12, "IV %": 20, "Expiry Days": 30},
            {"Type": "Call", "Side": "Short", "Quantity": 1, "Strike": 110, "Premium": 2, "IV %": 20, "Expiry Days": 30},
        ])
        self.assertEqual(exact_option_strategy_breakevens(legs, 100), [110.0])

    def test_exact_two_roots_for_long_straddle(self):
        legs = pd.DataFrame([
            {"Type": "Call", "Side": "Long", "Quantity": 1, "Strike": 100, "Premium": 4, "IV %": 20, "Expiry Days": 30},
            {"Type": "Put", "Side": "Long", "Quantity": 1, "Strike": 100, "Premium": 3, "IV %": 20, "Expiry Days": 30},
        ])
        self.assertEqual(exact_option_strategy_breakevens(legs, 100), [93.0, 107.0])

    def test_short_call_root_above_highest_strike_is_found(self):
        legs = pd.DataFrame([
            {"Type": "Call", "Side": "Short", "Quantity": 1, "Strike": 100, "Premium": 5},
        ])
        self.assertEqual(exact_option_strategy_breakevens(legs, 100), [105.0])

    def test_rejects_nonfinite_or_invalid_leg_data(self):
        bad = pd.DataFrame([{
            "Type": "Call", "Side": "Long", "Quantity": 1,
            "Strike": 100, "Premium": float("inf"),
        }])
        with self.assertRaisesRegex(ValueError, "finite"):
            exact_option_strategy_breakevens(bad)
        bad["Premium"] = 5
        bad["Quantity"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            exact_option_strategy_breakevens(bad)


if __name__ == "__main__":
    unittest.main()

import unittest

import pandas as pd

from streamlit_app.futures_forwards_analytics import (
    fair_futures_price,
    futures_position_pnl,
    futures_portfolio_risk,
    futures_scenario_grid,
)


class FuturesForwardsNumericSafetyTests(unittest.TestCase):
    def test_fair_price_rejects_carry_exponent_overflow(self):
        with self.assertRaisesRegex(ValueError, "exponent"):
            fair_futures_price(100, 5, 100)

    def test_position_pnl_rejects_notional_overflow(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            futures_position_pnl(100, 101, 1e308, 1e308)

    def test_portfolio_rejects_empty_positions(self):
        frame = pd.DataFrame(columns=[
            "contract", "side", "quantity", "multiplier", "entry_price", "mark_price"
        ])
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            futures_portfolio_risk(frame)

    def test_portfolio_rejects_aggregate_overflow(self):
        frame = pd.DataFrame([
            {"contract": "A", "side": "LONG", "quantity": 1e308,
             "multiplier": 1e-306, "entry_price": 100, "mark_price": 101},
            {"contract": "B", "side": "LONG", "quantity": 1e308,
             "multiplier": 1e-306, "entry_price": 100, "mark_price": 101},
        ])
        # Individually valid positions whose combined notional exceeds float range.
        frame["multiplier"] = 1.0
        with self.assertRaisesRegex(ValueError, "non-finite"):
            futures_portfolio_risk(frame)

    def test_scenario_rejects_total_loss_spot_shock(self):
        with self.assertRaisesRegex(ValueError, "greater than -100%"):
            futures_scenario_grid(100, 101, 1, price_shocks=(-1.0,))

    def test_valid_futures_price_and_pnl(self):
        self.assertAlmostEqual(fair_futures_price(100, 0.05, 1), 100 * 2.718281828459045 ** 0.05)
        result = futures_position_pnl(100, 110, 2, 10, "LONG")
        self.assertAlmostEqual(result["unrealized_pnl"], 200)


if __name__ == "__main__":
    unittest.main()

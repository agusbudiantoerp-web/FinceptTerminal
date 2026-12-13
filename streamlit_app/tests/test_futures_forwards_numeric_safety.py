import unittest

import pandas as pd

from streamlit_app.futures_forwards_analytics import (
    fair_futures_price,
    futures_position_pnl,
    futures_portfolio_risk,
    futures_scenario_grid,
    margin_status,
)


class FuturesForwardsNumericSafetyTests(unittest.TestCase):
    def test_fair_price_rejects_carry_exponent_overflow(self):
        with self.assertRaisesRegex(ValueError, "exponent"):
            fair_futures_price(100, 8, 100)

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


    def test_futures_pricing_rejects_boolean_numeric_inputs(self):
        with self.assertRaisesRegex(ValueError, "not boolean"):
            fair_futures_price(True, 0.04, 0.5)

    def test_futures_position_rejects_boolean_quantity(self):
        with self.assertRaisesRegex(ValueError, "not boolean"):
            futures_position_pnl(100, 101, True, 100)

    def test_margin_rejects_boolean_collateral(self):
        with self.assertRaisesRegex(ValueError, "not boolean"):
            margin_status(100, 101, 1, 100, "LONG", 1000, 800, True)

    def test_scenario_grid_rejects_empty_boolean_and_excessive_shocks(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            futures_scenario_grid(100, 101, 1, price_shocks=())
        with self.assertRaisesRegex(ValueError, "not boolean"):
            futures_scenario_grid(100, 101, 1, price_shocks=(True,))
        with self.assertRaisesRegex(ValueError, "5,000"):
            futures_scenario_grid(100, 101, 1, price_shocks=tuple([0.0] * 5001))

    def test_portfolio_rejects_duplicate_columns_and_missing_contract(self):
        frame = pd.DataFrame([[ "A", "LONG", 1, 1, 100, 101 ]],
            columns=["contract", "side", "quantity", "multiplier", "entry_price", "mark_price"])
        duplicate = pd.concat([frame, frame[["contract"]]], axis=1)
        with self.assertRaisesRegex(ValueError, "columns must be unique"):
            futures_portfolio_risk(duplicate)
        frame.loc[0, "contract"] = None
        with self.assertRaisesRegex(ValueError, "identifiers"):
            futures_portfolio_risk(frame)


if __name__ == "__main__":
    unittest.main()

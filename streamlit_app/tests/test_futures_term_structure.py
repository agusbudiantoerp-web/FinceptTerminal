import unittest

import numpy as np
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



class FuturesTermStructureTests(unittest.TestCase):
    def test_sorts_curve_and_calculates_adjacent_carry(self):
        from streamlit_app.futures_forwards_analytics import summarize_futures_term_structure
        curve, summary = summarize_futures_term_structure(pd.DataFrame([
            {"contract": "FAR", "maturity_years": 1.0, "futures_price": 110.0},
            {"contract": "NEAR", "maturity_years": 0.25, "futures_price": 102.0},
            {"contract": "MID", "maturity_years": 0.5, "futures_price": 105.0},
        ]))
        self.assertEqual(curve["contract"].tolist(), ["NEAR", "MID", "FAR"])
        self.assertAlmostEqual(curve.iloc[1]["tenor_gap_years"], 0.25)
        self.assertAlmostEqual(curve.iloc[1]["implied_annualized_carry_pct"],
                               (np.log(105.0 / 102.0) / 0.25) * 100, places=8)
        self.assertEqual(summary["curve_state"], "CONTANGO")
        self.assertEqual(summary["contract_count"], 3)

    def test_curve_preserves_irregular_tenor_gaps(self):
        from streamlit_app.futures_forwards_analytics import summarize_futures_term_structure
        curve, _ = summarize_futures_term_structure([
            {"contract": "A", "maturity_years": 0.1, "futures_price": 99},
            {"contract": "B", "maturity_years": 0.9, "futures_price": 101},
        ])
        self.assertAlmostEqual(curve.iloc[1]["tenor_gap_years"], 0.8)

    def test_curve_rejects_invalid_identifiers_maturities_and_values(self):
        from streamlit_app.futures_forwards_analytics import summarize_futures_term_structure
        base = [
            {"contract": "A", "maturity_years": 0.1, "futures_price": 99},
            {"contract": "B", "maturity_years": 0.9, "futures_price": 101},
        ]
        cases = [
            [base[0], dict(base[1], contract="A")],
            [base[0], dict(base[1], maturity_years=0.1)],
            [base[0], dict(base[1], futures_price=float("inf"))],
            [base[0], dict(base[1], futures_price=True)],
            [base[0], dict(base[1], maturity_years=0)],
        ]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize_futures_term_structure(rows)

    def test_curve_requires_columns_and_two_contracts(self):
        from streamlit_app.futures_forwards_analytics import summarize_futures_term_structure
        with self.assertRaisesRegex(ValueError, "between 2"):
            summarize_futures_term_structure([{"contract": "A", "maturity_years": 0.1, "futures_price": 99}])
        with self.assertRaisesRegex(ValueError, "requires columns"):
            summarize_futures_term_structure([{"contract": "A", "price": 99}, {"contract": "B", "price": 100}])

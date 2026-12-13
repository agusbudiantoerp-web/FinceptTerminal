import unittest

import pandas as pd

from streamlit_app.cds_credit_derivatives import (
    cds_portfolio,
    cds_sensitivity,
    cds_survival_curve,
    cds_valuation,
    sample_cds_positions,
)


class CDSCreditDerivativesSafetyTests(unittest.TestCase):
    def test_valuation_rejects_extreme_maturity(self):
        with self.assertRaisesRegex(ValueError, "Maturity"):
            cds_valuation(1_000_000, 1e200, 0.01, 0.02)

    def test_valuation_rejects_notional_overflow(self):
        with self.assertRaisesRegex(ValueError, "overflowed"):
            cds_valuation(1e308, 5, 0.01, 0.02)

    def test_survival_curve_caps_schedule_density(self):
        with self.assertRaisesRegex(ValueError, "1-120"):
            cds_survival_curve(0.02, 5, 1000)

    def test_sensitivity_validates_base_inputs(self):
        with self.assertRaisesRegex(ValueError, "Notional"):
            cds_sensitivity(-1, 5, 0.01, 0.02, 0.4, 0.04)

    def test_empty_portfolio_rejected(self):
        empty = pd.DataFrame(columns=[
            "trade_id", "direction", "notional", "maturity",
            "coupon_rate", "hazard_rate", "recovery_rate",
        ])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            cds_portfolio(empty)

    def test_portfolio_aggregate_overflow_rejected(self):
        positions = sample_cds_positions()
        positions.loc[:, "notional"] = 1.79e308
        positions.loc[:, "maturity"] = 100
        positions.loc[:, "coupon_rate"] = 5.0
        positions.loc[:, "hazard_rate"] = 0.0001
        with self.assertRaisesRegex(ValueError, "overflowed"):
            cds_portfolio(positions)

    def test_valid_cds_valuation_has_finite_outputs(self):
        result = cds_valuation(10_000_000, 5, 0.01, 0.02)
        self.assertGreater(result["par_spread_bps"], 0)
        self.assertGreaterEqual(result["survival_at_maturity"], 0)
        self.assertLessEqual(result["survival_at_maturity"], 1)
        self.assertTrue(pd.notna(result["buyer_upfront"]))


if __name__ == "__main__":
    unittest.main()

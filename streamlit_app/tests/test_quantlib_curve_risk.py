import unittest

import numpy as np

from quantlib_suite import calculate_curve_key_rate_risk


class QuantLibCurveRiskTests(unittest.TestCase):
    def setUp(self):
        self.tenors = np.array([1.0, 2.0, 5.0, 10.0])
        self.zeros = np.array([0.04, 0.039, 0.041, 0.043])
        self.times = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
        self.cashflows = np.array([25.0] * 9 + [1025.0])

    def test_key_rate_and_parallel_risk_reconcile(self):
        result = calculate_curve_key_rate_risk(
            self.tenors, self.zeros, self.times, self.cashflows
        )
        self.assertGreater(result["base_price"], 0)
        self.assertGreater(result["parallel_duration"], 0)
        self.assertGreater(result["parallel_convexity"], 0)
        self.assertEqual(len(result["key_rates"]), len(self.tenors))
        key_duration = sum(row["Key rate duration"] for row in result["key_rates"])
        self.assertAlmostEqual(key_duration, result["parallel_duration"], delta=0.02)

    def test_upward_curve_shock_reduces_bond_price(self):
        result = calculate_curve_key_rate_risk(
            self.tenors, self.zeros, self.times, self.cashflows,
            shocks_bps={"1": 25, "2": 25, "5": 25, "10": 25},
        )
        self.assertLess(result["shocked_price"], result["base_price"])
        self.assertLess(result["scenario_pnl"], 0)

    def test_unknown_shock_tenor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not an exact curve node"):
            calculate_curve_key_rate_risk(
                self.tenors, self.zeros, self.times, self.cashflows,
                shocks_bps={"3": 10},
            )

    def test_invalid_curve_and_cashflows_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_curve_key_rate_risk([1, 1], [0.03, 0.04], self.times, self.cashflows)
        with self.assertRaises(ValueError):
            calculate_curve_key_rate_risk(self.tenors, self.zeros, self.times, -self.cashflows)


if __name__ == "__main__":
    unittest.main()

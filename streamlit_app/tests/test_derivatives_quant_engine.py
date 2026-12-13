import unittest

from streamlit_app.derivatives_quant import (
    _binomial_european_price,
    _bond_price_duration,
    _bs,
)


class DerivativesQuantEngineTests(unittest.TestCase):
    def test_black_scholes_rejects_nonfinite_inputs(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            _bs(100, 100, 1, 0.04, 0.0, float("inf"), "Call")

    def test_black_scholes_rejects_boolean_inputs(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            _bs(True, 100, 1, 0.04, 0.0, 0.2, "Call")

    def test_black_scholes_rejects_extreme_maturity(self):
        with self.assertRaisesRegex(ValueError, "Tenor"):
            _bs(100, 100, 1e200, 0.04, 0.0, 0.2, "Call")

    def test_black_scholes_valid_call_price(self):
        result = _bs(100, 100, 1, 0.04, 0.0, 0.2, "Call")
        self.assertGreater(result["Theoretical premium"], 0)
        self.assertGreaterEqual(result["Delta"], 0)
        self.assertLessEqual(result["Delta"], 1)

    def test_binomial_rejects_invalid_risk_neutral_probability(self):
        with self.assertRaisesRegex(ValueError, "Risk-neutral probability"):
            _binomial_european_price(100, 100, 1, -0.5, 0.01, 100, "Call")

    def test_binomial_rejects_boolean_inputs_and_steps(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            _binomial_european_price(100, 100, 1, 0.04, True, 100, "Call")
        with self.assertRaisesRegex(ValueError, "step count"):
            _binomial_european_price(100, 100, 1, 0.04, 0.2, True, "Call")

    def test_binomial_valid_price(self):
        value = _binomial_european_price(100, 100, 1, 0.04, 0.2, 100, "Call")
        self.assertGreater(value, 0)

    def test_bond_rejects_boolean_inputs_and_frequency(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            _bond_price_duration(True, 0.05, 0.04, 5, 2)
        with self.assertRaisesRegex(ValueError, "coupon frequency"):
            _bond_price_duration(1000, 0.05, 0.04, 5, True)

    def test_bond_rejects_excessive_schedule(self):
        with self.assertRaisesRegex(ValueError, "1,200"):
            _bond_price_duration(1000, 0.05, 0.04, 100, 12)

    def test_bond_rejects_yield_below_period_floor(self):
        with self.assertRaisesRegex(ValueError, "greater than -100%"):
            _bond_price_duration(1000, 0.05, -2.1, 1, 2)

    def test_bond_valid_price_and_duration(self):
        result = _bond_price_duration(1000, 0.05, 0.04, 5, 2)
        self.assertGreater(result["price"], 0)
        self.assertGreater(result["macaulay_duration"], 0)
        self.assertGreater(result["modified_duration"], 0)


if __name__ == "__main__":
    unittest.main()

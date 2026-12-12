import unittest

import numpy as np
import pandas as pd

from streamlit_app.fixed_income_portfolio_intelligence import (
    bond_cashflows,
    curve_price,
    price_from_yield,
)


class FixedIncomeNumericSafetyTests(unittest.TestCase):
    def test_rejects_excessive_maturity_before_generating_cashflows(self):
        with self.assertRaisesRegex(ValueError, "maturity must be in"):
            bond_cashflows(100.0, 0.05, 201.0, 12)

    def test_rejects_cashflow_overflow(self):
        with self.assertRaisesRegex(ValueError, "cash flows exceed"):
            bond_cashflows(1e308, 1e308, 1.0, 1)

    def test_rejects_nonfinite_discounted_price(self):
        with self.assertRaisesRegex(ValueError, "Bond price is outside"):
            price_from_yield(100.0, 0.05, 30.0, 1e308, 2)

    def test_rejects_curve_price_overflow(self):
        curve = pd.DataFrame({
            "tenor_years": [1.0, 200.0],
            "zero_rate": [-0.99, -0.99],
        })
        with self.assertRaisesRegex(ValueError, "Curve-priced bond value"):
            curve_price(1e308, 0.05, 200.0, 1, curve)


if __name__ == "__main__":
    unittest.main()

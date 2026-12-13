import unittest

import numpy as np
import pandas as pd

from streamlit_app.institutional_risk import (
    backtest_historical_var,
    calculate_portfolio_risk,
    calculate_stress_scenarios,
)


class InstitutionalRiskNumericSafetyTests(unittest.TestCase):
    def test_rejects_boolean_return_values_and_duplicate_dates(self):
        returns = pd.DataFrame({
            "AAA": np.linspace(-0.01, 0.01, 40),
            "BBB": np.linspace(0.01, -0.01, 40),
        })
        returns.iloc[0, 0] = True
        with self.assertRaisesRegex(ValueError, "Boolean"):
            calculate_portfolio_risk(returns, {"AAA": 0.5, "BBB": 0.5})
        returns.iloc[0, 0] = 0.0
        returns.index = [0] * len(returns)
        with self.assertRaisesRegex(ValueError, "index must be unique"):
            calculate_portfolio_risk(returns, {"AAA": 0.5, "BBB": 0.5})

    def test_rejects_boolean_weights_and_controls(self):
        returns = pd.DataFrame({
            "AAA": np.linspace(-0.01, 0.01, 40),
            "BBB": np.linspace(0.01, -0.01, 40),
        })
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_portfolio_risk(returns, {"AAA": True, "BBB": 0.5})
        with self.assertRaisesRegex(ValueError, "Confidence"):
            calculate_portfolio_risk(returns, {"AAA": 0.5, "BBB": 0.5}, confidence=True)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            calculate_portfolio_risk(returns, {"AAA": 0.5, "BBB": 0.5}, annualization=True)

    def test_rejects_boolean_stress_shocks(self):
        with self.assertRaisesRegex(ValueError, "Boolean"):
            calculate_stress_scenarios(
                {"AAA": 1.0}, pd.DataFrame({"AAA": [True]}, index=["Boolean shock"])
            )

    def test_rejects_weight_sum_overflow_in_risk_calculation(self):
        returns = pd.DataFrame({
            "AAA": np.linspace(-0.01, 0.01, 40),
            "BBB": np.linspace(0.01, -0.01, 40),
        })
        with self.assertRaisesRegex(ValueError, "finite positive sum"):
            calculate_portfolio_risk(
                returns, {"AAA": 1e308, "BBB": 1e308}
            )

    def test_rejects_weight_sum_overflow_in_backtest(self):
        returns = pd.DataFrame({
            "AAA": np.linspace(-0.01, 0.01, 31),
            "BBB": np.linspace(0.01, -0.01, 31),
        })
        with self.assertRaisesRegex(ValueError, "finite positive sum"):
            backtest_historical_var(
                returns, {"AAA": 1e308, "BBB": 1e308}, window=30
            )

    def test_rejects_stress_percentage_conversion_overflow(self):
        shocks = pd.DataFrame({"AAA": [1e308]}, index=["Extreme"])
        with self.assertRaisesRegex(ValueError, "Stress aggregation overflowed"):
            calculate_stress_scenarios({"AAA": 1.0}, shocks)

    def test_rejects_nonfinite_stress_weight_total(self):
        shocks = pd.DataFrame({"AAA": [0.1], "BBB": [-0.1]})
        with self.assertRaisesRegex(ValueError, "finite positive sum"):
            calculate_stress_scenarios(
                {"AAA": 1e308, "BBB": 1e308}, shocks
            )


if __name__ == "__main__":
    unittest.main()

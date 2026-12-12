import unittest

import numpy as np
import pandas as pd

from streamlit_app.institutional_risk import calculate_advanced_market_risk


class AdvancedMarketRiskTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        dates = pd.date_range("2024-01-01", periods=120, freq="B")
        self.returns = pd.DataFrame({
            "AAA": rng.normal(0.0003, 0.012, 120),
            "BBB": rng.normal(0.0001, 0.009, 120),
        }, index=dates)
        self.returns.iloc[-60:, 0] -= 0.002
        self.weights = {"AAA": 0.6, "BBB": 0.4}

    def test_returns_historical_ewma_and_stressed_var_es(self):
        result = calculate_advanced_market_risk(self.returns, self.weights, 0.99, 0.94, 60)
        for key in ["historical_var", "historical_es", "ewma_var", "ewma_es", "stressed_var", "stressed_es"]:
            self.assertGreaterEqual(result[key], 0)
        self.assertEqual(len(result["component_attribution"]), 2)
        self.assertEqual(len(result["stress_window_returns"]), 60)

    def test_stress_window_is_reported(self):
        result = calculate_advanced_market_risk(self.returns, self.weights, stress_window=40)
        self.assertLessEqual(pd.Timestamp(result["stress_start"]), pd.Timestamp(result["stress_end"]))

    def test_weights_must_match_exactly(self):
        with self.assertRaisesRegex(ValueError, "match return columns"):
            calculate_advanced_market_risk(self.returns, {"AAA": 1.0})

    def test_rejects_nonfinite_returns(self):
        bad = self.returns.copy()
        bad.iloc[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "At least"):
            calculate_advanced_market_risk(bad, self.weights)

    def test_rejects_invalid_ewma_lambda(self):
        with self.assertRaisesRegex(ValueError, "EWMA lambda"):
            calculate_advanced_market_risk(self.returns, self.weights, ewma_lambda=1.0)

    def test_rejects_returns_below_minus_one(self):
        bad = self.returns.copy()
        bad.iloc[0, 0] = -1.1
        with self.assertRaisesRegex(ValueError, "greater than -100%"):
            calculate_advanced_market_risk(bad, self.weights)


if __name__ == "__main__":
    unittest.main()

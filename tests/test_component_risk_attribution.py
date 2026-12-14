import unittest

import numpy as np
import pandas as pd

from streamlit_app.native_portfolio_risk import calculate_component_risk_contributions


class ComponentRiskAttributionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        index = pd.date_range("2025-01-01", periods=300, freq="B")
        self.returns = pd.DataFrame({
            "AAA": rng.normal(0.0005, 0.012, len(index)),
            "BBB": rng.normal(0.0002, 0.008, len(index)),
            "CCC": rng.normal(0.0003, 0.016, len(index)),
        }, index=index)
        self.weights = {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2}

    def test_euler_volatility_and_historical_es_reconcile(self):
        result = calculate_component_risk_contributions(self.returns, self.weights, 0.95)
        table = result["attribution"]
        self.assertAlmostEqual(table["Volatility Contribution %"].sum() / 100,
                               result["portfolio_annualized_volatility"], places=10)
        self.assertAlmostEqual(table["Historical ES Contribution %"].sum() / 100,
                               result["historical_expected_shortfall"], places=10)
        self.assertAlmostEqual(table["Weight %"].sum(), 100.0)
        self.assertEqual(result["tail_observations"], int(np.ceil(len(self.returns) * 0.05)))
        self.assertLess(abs(result["volatility_reconciliation_difference"]), 1e-10)
        self.assertLess(abs(result["expected_shortfall_reconciliation_difference"]), 1e-10)

    def test_weight_scale_is_normalized(self):
        base = calculate_component_risk_contributions(self.returns, self.weights)
        scaled = calculate_component_risk_contributions(
            self.returns, {key: value * 10 for key, value in self.weights.items()}
        )
        self.assertAlmostEqual(base["portfolio_annualized_volatility"],
                               scaled["portfolio_annualized_volatility"], places=12)
        pd.testing.assert_series_equal(
            base["attribution"]["Historical ES Contribution %"],
            scaled["attribution"]["Historical ES Contribution %"],
        )

    def test_rejects_missing_weights_and_invalid_confidence(self):
        with self.assertRaisesRegex(ValueError, "target weight"):
            calculate_component_risk_contributions(self.returns, {"AAA": 1.0})
        with self.assertRaisesRegex(ValueError, "Confidence"):
            calculate_component_risk_contributions(self.returns, self.weights, 0.975)

    def test_rejects_boolean_and_incomplete_returns(self):
        bad = self.returns.copy()
        bad.iloc[0, 0] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_component_risk_contributions(bad, self.weights)
        bad = self.returns.copy()
        bad.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "complete"):
            calculate_component_risk_contributions(bad, self.weights)

    def test_rejects_invalid_weights_and_duplicate_dates(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            calculate_component_risk_contributions(self.returns, {"AAA": 1, "BBB": -1, "CCC": 1})
        duplicate = self.returns.copy()
        duplicate.index = [self.returns.index[0]] * len(duplicate)
        with self.assertRaisesRegex(ValueError, "unique"):
            calculate_component_risk_contributions(duplicate, self.weights)


if __name__ == "__main__":
    unittest.main()

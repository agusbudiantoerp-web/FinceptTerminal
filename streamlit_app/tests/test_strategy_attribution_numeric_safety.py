from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from streamlit_app.strategy_attribution import calculate_strategy_attribution


class StrategyAttributionNumericSafetyTests(unittest.TestCase):
    def test_accepts_valid_strategy_returns_and_reconciles_daily_contribution(self):
        rng = np.random.default_rng(7)
        frame = pd.DataFrame({
            "MOMENTUM": rng.normal(0.0005, 0.01, 80),
            "VALUE": rng.normal(0.0003, 0.008, 80),
            "BENCHMARK": rng.normal(0.0004, 0.009, 80),
        })
        result = calculate_strategy_attribution(
            frame, [0.6, 0.4], benchmark="BENCHMARK", annualization=252,
        )
        self.assertEqual(result["observations"], 80)
        self.assertLess(
            abs(float(result["contribution"]["Contribution Reconciliation Difference pp"].iloc[0])),
            1e-9,
        )
        self.assertTrue(np.isfinite(result["daily"]["Portfolio Equity"].to_numpy()).all())
        for metric in ("Downside Deviation %", "Sortino Ratio", "Historical VaR 95% Loss %", "Historical ES 95% Loss %", "Ulcer Index %", "Calmar Ratio"):
            self.assertIn(metric, result["portfolio_metrics"])
            self.assertIn(metric, result["strategy_metrics"].columns)
        self.assertGreaterEqual(result["portfolio_metrics"]["Historical ES 95% Loss %"],
                                result["portfolio_metrics"]["Historical VaR 95% Loss %"])

    def test_rejects_weight_sum_overflow(self):
        frame = pd.DataFrame({
            "A": np.linspace(0.001, 0.002, 40),
            "B": np.linspace(0.002, 0.001, 40),
        })
        with self.assertRaisesRegex(ValueError, "finite positive total"):
            calculate_strategy_attribution(frame, [1e308, 1e308])

    def test_rejects_compounding_overflow(self):
        frame = pd.DataFrame({"A": [1e308] * 40})
        with self.assertRaisesRegex(ValueError, "non-finite|overflowed"):
            calculate_strategy_attribution(frame, [1.0])

    def test_rejects_boolean_annualization(self):
        frame = pd.DataFrame({"A": np.linspace(0.001, 0.002, 40)})
        with self.assertRaisesRegex(ValueError, "Annualization"):
            calculate_strategy_attribution(frame, [1.0], annualization=True)


if __name__ == "__main__":
    unittest.main()

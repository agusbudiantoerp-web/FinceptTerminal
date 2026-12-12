import unittest

import numpy as np
import pandas as pd

from streamlit_app.risk_budgeting import optimize_risk_budget, risk_contribution


class RiskBudgetingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        common = rng.normal(0.0003, 0.008, 120)
        self.returns = pd.DataFrame({
            "AAA": common + rng.normal(0, 0.006, 120),
            "BBB": 0.5 * common + rng.normal(0, 0.009, 120),
            "CCC": -0.2 * common + rng.normal(0, 0.005, 120),
        })

    def test_euler_contributions_reconcile_to_total_volatility(self):
        result = risk_contribution(self.returns, [0.4, 0.35, 0.25])
        table = result["contributions"]
        self.assertAlmostEqual(float(table["Component Risk Contribution %"].sum()), 100.0, places=6)
        self.assertGreater(result["portfolio_volatility"], 0)

    def test_risk_contribution_rejects_invalid_ridge(self):
        with self.assertRaisesRegex(ValueError, "ridge"):
            risk_contribution(self.returns, [0.4, 0.35, 0.25], ridge=-1e-5)

    def test_optimizer_respects_weight_bounds_and_budget(self):
        result = optimize_risk_budget(
            self.returns, [0.5, 0.3, 0.2],
            min_weight=0.10, max_weight=0.60,
        )
        weights = result["weights"]
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=8)
        self.assertTrue((weights >= 0.10 - 1e-8).all())
        self.assertTrue((weights <= 0.60 + 1e-8).all())
        self.assertAlmostEqual(float(result["achieved_budgets"].sum()), 1.0, places=8)

    def test_optimizer_rejects_invalid_budget_and_infeasible_bounds(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            optimize_risk_budget(self.returns, [0.5, 0.0, 0.5])
        with self.assertRaisesRegex(ValueError, "infeasible"):
            optimize_risk_budget(self.returns, [1, 1, 1], min_weight=0.5, max_weight=0.8)


if __name__ == "__main__":
    unittest.main()

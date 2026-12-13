import unittest

import numpy as np

from streamlit_app.portfolio_optimization_engine import (
    optimize_long_only,
    project_bounded_simplex,
    optimize_historical_cvar,
)


class PortfolioOptimizationEngineTests(unittest.TestCase):
    def test_bounded_simplex_projection_respects_bounds_and_budget(self):
        projected = project_bounded_simplex([10.0, 0.1, -5.0, 1.0], 0.10, 0.45)
        self.assertAlmostEqual(float(projected.sum()), 1.0, places=8)
        self.assertTrue((projected >= 0.10 - 1e-9).all())
        self.assertTrue((projected <= 0.45 + 1e-9).all())

    def test_projection_rejects_infeasible_bounds_and_nonfinite_input(self):
        with self.assertRaisesRegex(ValueError, "feasible"):
            project_bounded_simplex([1.0, 2.0], 0.6, 0.8)
        with self.assertRaisesRegex(ValueError, "finite"):
            project_bounded_simplex([1.0, float("nan")], 0.0, 1.0)

    def test_optimizer_candidates_and_solutions_obey_weight_constraints(self):
        mu = np.array([0.08, 0.11, 0.06, 0.09])
        cov = np.array([
            [0.040, 0.006, 0.004, 0.008],
            [0.006, 0.060, 0.005, 0.009],
            [0.004, 0.005, 0.030, 0.004],
            [0.008, 0.009, 0.004, 0.045],
        ])
        result = optimize_long_only(
            mu, cov, min_weight=0.10, max_weight=0.40,
            candidates=250, seed=17, current_weights=[0.4, 0.3, 0.2, 0.1],
            transaction_cost_bps=15,
        )
        weights = result["weights"]
        self.assertTrue(np.allclose(weights.sum(axis=1), 1.0, atol=1e-8))
        self.assertTrue((weights >= 0.10 - 1e-8).all())
        self.assertTrue((weights <= 0.40 + 1e-8).all())
        self.assertTrue(np.isfinite(result["returns"]).all())
        self.assertTrue(np.isfinite(result["volatility"]).all())


    def test_historical_cvar_optimizer_returns_feasible_tail_risk_solution(self):
        rng = np.random.default_rng(123)
        returns = rng.normal(
            loc=np.array([0.0005, 0.0007, 0.0003]),
            scale=np.array([0.010, 0.015, 0.008]),
            size=(400, 3),
        )
        result = optimize_historical_cvar(
            returns, min_weight=0.05, max_weight=0.70,
            confidence=0.95, periods_per_year=252,
        )
        weights = result["weights"]
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=7)
        self.assertTrue((weights >= 0.05 - 1e-7).all())
        self.assertTrue((weights <= 0.70 + 1e-7).all())
        self.assertGreater(result["cvar"], 0)
        self.assertGreaterEqual(result["cvar"], result["var"])
        self.assertEqual(result["observations"], 400)

    def test_historical_cvar_optimizer_enforces_target_return_or_rejects_infeasible(self):
        rng = np.random.default_rng(55)
        returns = rng.normal([0.001, 0.002], [0.01, 0.012], size=(300, 2))
        result = optimize_historical_cvar(
            returns, confidence=0.90, target_annual_return=0.10,
            periods_per_year=252,
        )
        self.assertGreaterEqual(float(result["weights"] @ returns.mean(axis=0) * 252), 0.10 - 1e-8)
        with self.assertRaisesRegex(RuntimeError, "infeasible"):
            optimize_historical_cvar(
                returns, target_annual_return=5.0, periods_per_year=252,
            )

    def test_historical_cvar_optimizer_rejects_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "20 observations"):
            optimize_historical_cvar(np.ones((10, 2)))
        with self.assertRaisesRegex(ValueError, "confidence"):
            optimize_historical_cvar(np.ones((30, 2)) * 0.001, confidence=1.0)
        with self.assertRaisesRegex(ValueError, "finite"):
            optimize_historical_cvar(np.full((30, 2), np.nan))

    def test_optimizer_rejects_current_weight_total_overflow(self):
        with self.assertRaisesRegex(ValueError, "finite positive total"):
            optimize_long_only(
                [0.08, 0.11], np.eye(2),
                current_weights=[1e308, 1e308], candidates=100,
            )

    def test_optimizer_rejects_covariance_eigendecomposition_overflow(self):
        covariance = np.array([[1.7e308, 1.7e308], [1.7e308, 1.7e308]])
        with self.assertRaisesRegex(ValueError, "Covariance eigendecomposition"):
            optimize_long_only([0.08, 0.11], covariance, candidates=100)

    def test_optimizer_rejects_invalid_candidate_count(self):
        with self.assertRaisesRegex(ValueError, "Candidate count"):
            optimize_long_only([0.1, 0.2], np.eye(2), candidates=10)

    def test_target_volatility_solution_is_within_requested_risk(self):
        mu = np.array([0.08, 0.11, 0.06])
        cov = np.array([
            [0.020, 0.002, 0.001],
            [0.002, 0.030, 0.002],
            [0.001, 0.002, 0.015],
        ])
        result = optimize_long_only(mu, cov, candidates=150, target_volatility=0.20)
        idx = result["target_volatility_index"]
        self.assertIsNotNone(idx)
        weights = result["weights"][idx]
        self.assertLessEqual(float(weights @ cov @ weights), 0.20**2 + 1e-8)


if __name__ == "__main__":
    unittest.main()

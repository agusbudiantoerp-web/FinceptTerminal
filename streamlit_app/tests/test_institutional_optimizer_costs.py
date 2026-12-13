import unittest

import numpy as np
import pandas as pd

from streamlit_app.institutional_portfolio_optimization import (
    optimize_institutional_portfolio,
)


def sample_returns():
    rng = np.random.default_rng(41)
    dates = pd.date_range("2025-01-01", periods=90, freq="B")
    factors = rng.normal(0.0003, 0.008, size=(90, 1))
    noise = rng.normal(0.0, 0.006, size=(90, 3))
    values = factors @ np.array([[0.8, 1.1, 0.4]]) + noise
    return pd.DataFrame(
        {"Date": dates, "AAA": values[:, 0], "BBB": values[:, 1], "CCC": values[:, 2]}
    )


class InstitutionalOptimizerCostTests(unittest.TestCase):
    def test_allocation_metrics_reconcile_to_turnover_cost(self):
        result = optimize_institutional_portfolio(
            sample_returns(),
            current_weights={"AAA": 0.70, "BBB": 0.20, "CCC": 0.10},
            transaction_cost_bps=35.0,
            candidates=150,
            frontier_points=7,
        )
        allocations = result["allocations"]
        expected = allocations["Gross Expected Return"] - (
            allocations["One-way Turnover"] * 35.0 / 10000.0
        )
        self.assertTrue(
            np.allclose(
                allocations["Expected Return (Net of Est. Cost)"],
                expected,
                atol=1e-12,
            )
        )
        self.assertTrue(np.isfinite(allocations.select_dtypes(include=[np.number])).all().all())

    def test_historical_cvar_strategy_is_included_and_feasible(self):
        result = optimize_institutional_portfolio(
            sample_returns(), min_weight=0.05, max_weight=0.70,
            cvar_confidence=0.95, candidates=150, frontier_points=5,
        )
        allocations = result["allocations"]
        self.assertIn("Minimum CVaR", allocations["Strategy"].tolist())
        self.assertIn("Historical CVaR", allocations.columns)
        self.assertTrue(np.isfinite(allocations["Historical CVaR"]).all())
        weights = result["cvar"]["weights"]
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=7)
        self.assertTrue((weights >= 0.05 - 1e-7).all())
        self.assertTrue((weights <= 0.70 + 1e-7).all())
        self.assertGreater(result["cvar"]["cvar"], 0.0)
        self.assertAlmostEqual(
            float(np.sum(result["cvar"]["component_cvar"])),
            float(result["cvar"]["cvar"]),
            places=10,
        )
        self.assertAlmostEqual(
            float(np.nansum(result["cvar"]["risk_contribution_pct"])),
            100.0,
            places=7,
        )

    def test_cvar_target_return_constraint_is_enforced(self):
        result = optimize_institutional_portfolio(
            sample_returns(), cvar_target_annual_return=-0.10,
            cvar_confidence=0.90, candidates=100, frontier_points=5,
        )
        achieved = float(
            result["cvar"]["weights"]
            @ result["annualized_expected_returns"]["Expected Return"].to_numpy()
        )
        self.assertGreaterEqual(achieved, -0.10 - 1e-8)

    def test_cvar_confidence_validation(self):
        with self.assertRaisesRegex(ValueError, "confidence"):
            optimize_institutional_portfolio(sample_returns(), cvar_confidence=1.0)

    def test_rejects_boolean_annualization_frequency(self):
        with self.assertRaisesRegex(ValueError, "Frekuensi"):
            optimize_institutional_portfolio(sample_returns(), periods_per_year=True)

    def test_rejects_non_integer_frontier_points(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            optimize_institutional_portfolio(sample_returns(), frontier_points=7.5)

    def test_rejects_boolean_candidate_count(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            optimize_institutional_portfolio(sample_returns(), candidates=True)

    def test_rejects_nonfinite_current_weights(self):
        with self.assertRaisesRegex(ValueError, "Current weights"):
            optimize_institutional_portfolio(
                sample_returns(),
                current_weights={"AAA": float("nan"), "BBB": 0.5, "CCC": 0.5},
            )


if __name__ == "__main__":
    unittest.main()

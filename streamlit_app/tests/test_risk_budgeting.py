import unittest

import numpy as np
import pandas as pd

from streamlit_app.risk_budgeting import (
    optimize_risk_budget, risk_contribution, cvar_risk_contribution, optimize_cvar_risk_budget, build_optimizer_risk_attribution,
)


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
        self.assertGreaterEqual(result["diversification_ratio"], 1.0 - 1e-10)
        self.assertGreaterEqual(result["diversification_benefit"], -1e-10)
        self.assertAlmostEqual(
            result["diversification_ratio"],
            result["weighted_standalone_volatility"] / result["portfolio_volatility"],
            places=12,
        )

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

    def test_ewma_covariance_is_finite_symmetric_and_positive_semidefinite(self):
        from streamlit_app.risk_budgeting import _estimate_covariance
        covariance = _estimate_covariance(self.returns, "EWMA", half_life=15)
        self.assertTrue(np.isfinite(covariance).all())
        np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(covariance).min()), -1e-10)

    def test_ewma_optimizer_reports_budget_fit_diagnostics(self):
        result = optimize_risk_budget(self.returns, [0.5, 0.3, 0.2], covariance_method="EWMA", half_life=15)
        self.assertEqual(result["covariance_method"], "EWMA")
        self.assertGreaterEqual(result["max_budget_deviation"], 0.0)
        self.assertGreaterEqual(result["budget_rmse"], 0.0)
        self.assertAlmostEqual(float(result["achieved_budgets"].sum()), 1.0, places=8)

    def test_cvar_contributions_reconcile_to_historical_expected_shortfall(self):
        report = cvar_risk_contribution(self.returns, [0.4, 0.35, 0.25], confidence=0.90)
        self.assertGreater(report["cvar"], 0.0)
        self.assertAlmostEqual(float(report["component_cvar"].sum()), report["cvar"], places=10)
        self.assertAlmostEqual(float(report["risk_shares"].sum()), 1.0, places=10)
        self.assertGreater(report["tail_observations"], 0)

    def test_cvar_risk_budget_optimizer_respects_constraints_and_budget(self):
        result = optimize_cvar_risk_budget(
            self.returns, [0.5, 0.3, 0.2], confidence=0.90,
            min_weight=0.10, max_weight=0.60,
        )
        weights = result["weights"]
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=7)
        self.assertTrue((weights >= 0.10 - 1e-7).all())
        self.assertTrue((weights <= 0.60 + 1e-7).all())
        self.assertAlmostEqual(float(result["achieved_budgets"].sum()), 1.0, places=7)
        self.assertGreaterEqual(result["max_budget_deviation"], 0.0)

    def test_cvar_risk_budget_rejects_invalid_confidence_and_bounds(self):
        with self.assertRaisesRegex(ValueError, "confidence"):
            cvar_risk_contribution(self.returns, [0.4, 0.35, 0.25], confidence=1.0)
        with self.assertRaisesRegex(ValueError, "infeasible"):
            optimize_cvar_risk_budget(
                self.returns, [1, 1, 1], min_weight=0.5, max_weight=0.8,
            )

    def test_covariance_controls_reject_invalid_values(self):
        from streamlit_app.risk_budgeting import _estimate_covariance
        with self.assertRaisesRegex(ValueError, "half-life"):
            _estimate_covariance(self.returns, "EWMA", half_life=0)
        with self.assertRaisesRegex(ValueError, "estimator"):
            _estimate_covariance(self.returns, "unknown")

    def test_optimizer_rejects_invalid_budget_and_infeasible_bounds(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            optimize_risk_budget(self.returns, [0.5, 0.0, 0.5])
        with self.assertRaisesRegex(ValueError, "infeasible"):
            optimize_risk_budget(self.returns, [1, 1, 1], min_weight=0.5, max_weight=0.8)


    def test_optimizer_allocation_risk_attribution_reconciles(self):
        dates = pd.date_range("2026-01-01", periods=len(self.returns), freq="B")
        source = self.returns.copy()
        source.insert(0, "Date", dates)
        result = build_optimizer_risk_attribution(source, {"AAA": 0.4, "BBB": 0.35, "CCC": 0.25}, confidence=0.90)
        self.assertGreater(result["volatility"]["portfolio_volatility"], 0)
        self.assertAlmostEqual(float(result["volatility"]["contributions"]["Weight %"].sum()), 100.0, places=6)
        self.assertAlmostEqual(float(result["cvar"]["component_cvar"].sum()), result["cvar"]["cvar"], places=10)

    def test_optimizer_risk_attribution_rejects_symbol_mismatch(self):
        source = self.returns.copy()
        source.insert(0, "Date", pd.date_range("2026-01-01", periods=len(source), freq="B"))
        with self.assertRaisesRegex(ValueError, "match"):
            build_optimizer_risk_attribution(source, {"AAA": 0.5, "BBB": 0.5})

    def test_optimizer_risk_attribution_rejects_weights_not_summing_to_one(self):
        source = self.returns.copy()
        source.insert(0, "Date", pd.date_range("2026-01-01", periods=len(source), freq="B"))
        with self.assertRaisesRegex(ValueError, "sum to 100"):
            build_optimizer_risk_attribution(source, {"AAA": 0.5, "BBB": 0.3, "CCC": 0.3})


    def test_walk_forward_backtest_uses_prior_window_and_charges_turnover_costs(self):
        from streamlit_app.risk_budgeting import backtest_risk_budget_strategy
        dates = pd.date_range("2025-01-01", periods=120, freq="B")
        result = backtest_risk_budget_strategy(
            self.returns.set_axis(dates), [0.5, 0.3, 0.2],
            lookback=60, rebalance_every=10, transaction_cost_bps=15.0,
        )
        path = result["path"]
        self.assertEqual(len(path), 60)
        self.assertEqual(result["summary"]["rebalances"], 6)
        self.assertGreater(result["summary"]["total_one_way_turnover"], 0)
        self.assertGreater(result["summary"]["total_transaction_cost"], 0)
        self.assertTrue((path["Net Return"] <= path["Gross Return"] + 1e-12).all())
        self.assertTrue(np.isfinite(path[["Net Return", "Net Growth", "Net Drawdown"]].to_numpy()).all())
        self.assertAlmostEqual(float(result["weights"].iloc[0, 1:].sum()), 1.0, places=8)

    def test_walk_forward_cvar_backtest_is_out_of_sample_and_cost_aware(self):
        from streamlit_app.risk_budgeting import backtest_risk_budget_strategy
        dates = pd.date_range("2025-01-01", periods=120, freq="B")
        result = backtest_risk_budget_strategy(
            self.returns.set_axis(dates), [0.5, 0.3, 0.2],
            lookback=60, rebalance_every=10, transaction_cost_bps=15.0,
            risk_measure="Historical CVaR", confidence=0.90,
        )
        path = result["path"]
        summary = result["summary"]
        self.assertEqual(len(path), 60)
        self.assertEqual(summary["rebalances"], 6)
        self.assertEqual(summary["risk_measure"], "Historical CVaR")
        self.assertEqual(summary["confidence"], 0.90)
        self.assertGreater(summary["total_transaction_cost"], 0)
        self.assertTrue(np.isfinite([summary["out_of_sample_var"], summary["out_of_sample_cvar"]]).all())
        self.assertGreater(summary["out_of_sample_tail_observations"], 0)
        self.assertTrue((path["Net Return"] <= path["Gross Return"] + 1e-12).all())
        self.assertTrue(np.isfinite(result["weights"].iloc[:, 1:].to_numpy()).all())
        self.assertAlmostEqual(float(result["weights"].iloc[0, 1:].sum()), 1.0, places=7)

    def test_walk_forward_backtest_rejects_invalid_risk_measure_and_confidence(self):
        from streamlit_app.risk_budgeting import backtest_risk_budget_strategy
        with self.assertRaisesRegex(ValueError, "Risk measure"):
            backtest_risk_budget_strategy(self.returns, [1, 1, 1], lookback=60, risk_measure="Unknown")
        with self.assertRaisesRegex(ValueError, "confidence"):
            backtest_risk_budget_strategy(self.returns, [1, 1, 1], lookback=60, confidence=1.0)

    def test_walk_forward_backtest_rejects_insufficient_history_and_invalid_cost(self):
        from streamlit_app.risk_budgeting import backtest_risk_budget_strategy
        with self.assertRaisesRegex(ValueError, "more observations"):
            backtest_risk_budget_strategy(self.returns, [1, 1, 1], lookback=120)
        with self.assertRaisesRegex(ValueError, "Transaction costs"):
            backtest_risk_budget_strategy(self.returns, [1, 1, 1], lookback=60, transaction_cost_bps=-1)


if __name__ == "__main__":
    unittest.main()

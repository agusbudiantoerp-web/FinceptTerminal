from __future__ import annotations
import unittest
import numpy as np
import pandas as pd
from streamlit_app.portfolio_optimizer_bridge import calculate_backtest_performance_metrics

class BacktestPerformanceMetricTests(unittest.TestCase):
    def make_result(self):
        returns = np.array([0.02, -0.01, 0.015, -0.025, 0.03, 0.01])
        nav = 100000 * np.cumprod(1 + returns)
        return pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=len(returns), freq="B"),
            "Portfolio Return": returns, "NAV": nav,
            "Turnover": [0, .1, .2, .15, .1, .05],
            "Transaction Cost": [0, .001, .002, .0015, .001, .0005],
            "Benchmark Return": [0.01, -0.005, 0.01, -0.01, 0.02, 0.005],
        })
    def test_returns_institutional_risk_and_benchmark_metrics(self):
        result = self.make_result()
        metrics = calculate_backtest_performance_metrics(result, 100000, 252, 0.02)
        for key in ("total_return", "annualized_return", "cagr", "annualized_volatility",
                    "sharpe", "sortino", "max_drawdown", "calmar", "ulcer_index_pct",
                    "omega", "win_rate", "average_turnover", "total_transaction_cost",
                    "beta", "tracking_error", "information_ratio", "active_total_return"):
            self.assertIn(key, metrics)
        self.assertAlmostEqual(metrics["total_return"], result["NAV"].iloc[-1] / 100000 - 1)
        self.assertLess(metrics["max_drawdown"], 0)
        self.assertGreaterEqual(metrics["ulcer_index_pct"], 0)
    def test_initial_capital_is_included_in_drawdown(self):
        result = self.make_result()
        result.loc[0, "Portfolio Return"] = -0.10
        result.loc[0, "NAV"] = 90000
        result.loc[1:, "NAV"] = 90000 * np.cumprod(1 + result.loc[1:, "Portfolio Return"].to_numpy())
        metrics = calculate_backtest_performance_metrics(result, 100000)
        self.assertLessEqual(metrics["max_drawdown"], -0.10)
    def test_reports_drawdown_duration_and_recovery_state(self):
        returns = np.array([-0.10, 0.05, 0.06, 0.02, 0.03, 0.01])
        nav = 100000 * np.cumprod(1 + returns)
        frame = pd.DataFrame({
            "Date": pd.date_range("2026-02-01", periods=len(returns), freq="B"),
            "Portfolio Return": returns, "NAV": nav,
        })
        metrics = calculate_backtest_performance_metrics(frame, 100000)
        self.assertEqual(metrics["max_underwater_periods"], 2)
        self.assertEqual(metrics["current_underwater_periods"], 0)
        self.assertEqual(metrics["drawdown_recovery_status"], "AT / ABOVE PRIOR PEAK")
        self.assertAlmostEqual(metrics["current_drawdown"], 0.0, places=10)
        frame.loc[len(frame)-1, "Portfolio Return"] = -0.10
        frame.loc[len(frame)-1, "NAV"] = frame.loc[len(frame)-2, "NAV"] * 0.90
        metrics = calculate_backtest_performance_metrics(frame, 100000)
        self.assertEqual(metrics["drawdown_recovery_status"], "UNDERWATER")
        self.assertGreater(metrics["current_underwater_periods"], 0)

    def test_tail_risk_gain_to_pain_and_streak_metrics(self):
        returns = np.array([0.02, -0.03, -0.01, 0.04, 0.01, -0.05, 0.03, 0.02])
        nav = 100000 * np.cumprod(1 + returns)
        frame = pd.DataFrame({
            "Date": pd.date_range("2026-03-01", periods=len(returns), freq="B"),
            "Portfolio Return": returns, "NAV": nav,
        })
        metrics = calculate_backtest_performance_metrics(frame, 100000)
        self.assertAlmostEqual(metrics["historical_var_95"], float(np.quantile(returns, 0.05)))
        self.assertAlmostEqual(metrics["historical_expected_shortfall_95"], -0.05)
        self.assertAlmostEqual(metrics["historical_var_99"], float(np.quantile(returns, 0.01)))
        self.assertLessEqual(metrics["historical_expected_shortfall_99"], metrics["historical_var_99"])
        self.assertGreater(metrics["gain_to_pain"], 0)
        self.assertEqual(metrics["max_consecutive_wins"], 2)
        self.assertEqual(metrics["max_consecutive_losses"], 2)
        self.assertGreaterEqual(metrics["recovery_factor"], 0)

    def test_rejects_inconsistent_nav(self):
        result = self.make_result()
        result.loc[len(result)-1, "NAV"] *= 1.1
        with self.assertRaisesRegex(ValueError, "reconcile"):
            calculate_backtest_performance_metrics(result, 100000)
    def test_rejects_invalid_periods_and_missing_observations(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            calculate_backtest_performance_metrics(self.make_result(), 100000, True)
        result = self.make_result()
        result.loc[0, "Portfolio Return"] = np.nan
        with self.assertRaisesRegex(ValueError, "complete"):
            calculate_backtest_performance_metrics(result, 100000)

if __name__ == "__main__":
    unittest.main()

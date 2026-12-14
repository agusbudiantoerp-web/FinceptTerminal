import math

import numpy as np
import pandas as pd
import pytest

from streamlit_app.unified_risk_dashboard import calculate_var_cvar, backtest_historical_var, stress_test_by_position
import unittest


def test_var_cvar_exposes_one_day_and_ten_day_risk():
    returns = pd.Series(np.linspace(-0.025, 0.018, 80))
    result = calculate_var_cvar(returns, 0.95)
    assert result["Observations"] == 80
    assert result["Historical VaR (10D approx.)"] == pytest.approx(
        result["Historical VaR (1D)"] * math.sqrt(10)
    )
    assert result["Historical CVaR (10D approx.)"] == pytest.approx(
        result["Historical CVaR (1D)"] * math.sqrt(10)
    )
    assert result["Annualized Volatility"] == pytest.approx(
        result["Daily Volatility"] * math.sqrt(252)
    )


def test_drawdown_and_distribution_diagnostics_are_reported():
    returns = pd.Series([0.01, 0.02, -0.15, 0.01, 0.005] * 10)
    result = calculate_var_cvar(returns, 0.90)
    assert result["Maximum Drawdown"] < 0
    assert result["Worst Daily Return"] == pytest.approx(-0.15)
    assert np.isfinite(result["Return Skewness"])
    assert np.isfinite(result["Excess Kurtosis"])


def test_invalid_total_loss_return_is_rejected():
    returns = pd.Series([0.001] * 29 + [-1.0])
    with pytest.raises(ValueError, match="greater than -100%"):
        calculate_var_cvar(returns)


def test_insufficient_history_is_rejected():
    with pytest.raises(ValueError, match="at least 30"):
        calculate_var_cvar(pd.Series([0.01] * 29))


class TestRollingHistoricalVaRBacktest(unittest.TestCase):
    def test_rolling_var_uses_prior_window_and_reports_coverage(self):
        returns = pd.Series(np.tile([0.002, -0.004, 0.001, -0.003, 0.0005], 24))
        frame, summary = backtest_historical_var(returns, confidence=0.95, window=60)
        self.assertEqual(len(frame), 60)
        self.assertEqual(summary["Backtest Observations"], 60)
        self.assertEqual(summary["Observed Exceptions"], int(frame["Exception"].sum()))
        self.assertAlmostEqual(summary["Expected Exception Rate %"], 5.0)
        self.assertTrue(np.isfinite(summary["Kupiec POF p-value"]))

    def test_shock_exception_is_flagged_out_of_sample(self):
        returns = pd.Series([0.001] * 40 + [-0.15] + [0.001] * 10)
        frame, summary = backtest_historical_var(returns, confidence=0.95, window=40)
        self.assertTrue(bool(frame.iloc[0]["Exception"]))
        self.assertAlmostEqual(float(frame.iloc[0]["Realized Loss"]), 0.15)
        self.assertEqual(summary["Observed Exceptions"], 1)

    def test_exception_clusters_and_severity_are_auditable(self):
        returns = pd.Series([0.001] * 40 + [-0.15, -0.12] + [0.001] * 8)
        frame, summary = backtest_historical_var(returns, confidence=0.95, window=40)
        self.assertEqual(summary["Observed Exceptions"], 2)
        self.assertEqual(summary["Maximum Consecutive Exceptions"], 2)
        self.assertAlmostEqual(summary["Expected Exceptions"], len(frame) * 0.05)
        self.assertAlmostEqual(summary["Exception Count / Expected"],
                               2 / (len(frame) * 0.05))
        self.assertEqual(int(frame["Cumulative Exceptions"].iloc[-1]), 2)
        self.assertEqual(int(frame["Exception Streak"].max()), 2)
        self.assertGreater(summary["Maximum Excess Loss on Exceptions %"], 0.0)
        self.assertIn("Rolling 60D Exception Rate %", frame.columns)
        self.assertIn("Excess Loss %", frame.columns)

    def test_no_exception_sample_reports_zero_streak_and_severity(self):
        returns = pd.Series([0.001] * 75)
        frame, summary = backtest_historical_var(returns, confidence=0.95, window=40)
        self.assertEqual(summary["Maximum Consecutive Exceptions"], 0)
        self.assertEqual(summary["Maximum Excess Loss on Exceptions %"], 0.0)
        self.assertTrue((frame["Cumulative Exceptions"] == 0).all())
        self.assertTrue((frame["Exception Streak"] == 0).all())

    def test_invalid_window_and_short_history_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 30"):
            backtest_historical_var(pd.Series([0.001] * 50), window=20)
        with self.assertRaisesRegex(ValueError, "more than 60"):
            backtest_historical_var(pd.Series([0.001] * 60), window=60)

    def test_duplicate_dates_are_preserved_by_engine_index(self):
        dates = pd.to_datetime(["2026-01-01"] * 41 + list(pd.date_range("2026-01-02", periods=40)))
        returns = pd.Series([0.001] * len(dates), index=dates)
        frame, summary = backtest_historical_var(returns, window=60)
        self.assertEqual(len(frame), len(returns) - 60)
        self.assertEqual(summary["Backtest Observations"], len(frame))


def _sample_positions():
    return pd.DataFrame([
        {"Currency": "USD", "Symbol": "AAA", "Market Value": 600.0},
        {"Currency": "USD", "Symbol": "BBB", "Market Value": 400.0},
        {"Currency": "IDR", "Symbol": "CCC", "Market Value": 1000.0},
    ])


def test_symbol_specific_stress_reconciles_by_currency():
    shocks = pd.DataFrame([
        {"Scenario": "Risk off", "Symbol": "AAA", "Shock %": -20.0},
        {"Scenario": "Risk off", "Symbol": "BBB", "Shock %": -10.0},
        {"Scenario": "Risk off", "Symbol": "CCC", "Shock %": 5.0},
    ])
    detail, summary = stress_test_by_position(_sample_positions(), shocks)
    usd = summary.query("Scenario == 'Risk off' and Currency == 'USD'").iloc[0]
    idr = summary.query("Scenario == 'Risk off' and Currency == 'IDR'").iloc[0]
    assert usd["Base Market Value"] == pytest.approx(1000.0)
    assert usd["P&L Impact"] == pytest.approx(-160.0)
    assert usd["Stressed Market Value"] == pytest.approx(840.0)
    assert idr["P&L Impact"] == pytest.approx(50.0)
    assert len(detail) == 3


def test_missing_symbol_shock_defaults_to_zero():
    shocks = pd.DataFrame([{"Scenario": "Selective", "Symbol": "AAA", "Shock %": -10.0}])
    detail, summary = stress_test_by_position(_sample_positions(), shocks)
    bbb = detail.query("Symbol == 'BBB'").iloc[0]
    assert bbb["Shock %"] == 0.0
    assert bbb["P&L Impact"] == 0.0
    assert summary["Base Market Value"].sum() == pytest.approx(2000.0)


@pytest.mark.parametrize("shocks, message", [
    (pd.DataFrame([{"Scenario": "X", "Symbol": "AAA", "Shock %": -101.0}]), "below -100%"),
    (pd.DataFrame([{"Scenario": "X", "Symbol": "UNKNOWN", "Shock %": -10.0}]), "absent from valued positions"),
    (pd.DataFrame([{"Scenario": "X", "Symbol": "AAA", "Shock %": -10.0},
                   {"Scenario": "X", "Symbol": "AAA", "Shock %": -5.0}]), "only one shock"),
])
def test_invalid_stress_matrix_rejected(shocks, message):
    with pytest.raises(ValueError, match=message):
        stress_test_by_position(_sample_positions(), shocks)

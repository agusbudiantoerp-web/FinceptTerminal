from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from market_data_reconciliation import build_session_calendar, normalize_provider_quotes, reconcile_quotes
from market_data_warehouse import ingest_bars, normalize_ohlcv, read_bars, warehouse_integrity_check
from institutional_risk import calculate_portfolio_risk, backtest_historical_var, calculate_stress_scenarios


class MarketDataReconciliationTests(unittest.TestCase):
    def test_normalize_and_reconcile_provider_snapshots(self):
        now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
        raw = pd.DataFrame([
            {"ticker": "bbca.jk", "source": "Feed A", "price": 9000, "time": now.isoformat()},
            {"ticker": "BBCA.JK", "source": "Feed B", "price": 9100, "time": now.isoformat()},
        ])
        clean = normalize_provider_quotes(raw)
        result = reconcile_quotes(clean, price_tolerance_bps=50, as_of=now)
        self.assertEqual(result["Symbol"].nunique(), 1)
        self.assertEqual(len(result), 2)
        self.assertTrue(result["Quality"].str.contains("PRICE_OUTLIER").all())

    def test_reconciliation_rejects_missing_required_columns(self):
        with self.assertRaises(ValueError):
            normalize_provider_quotes(pd.DataFrame({"symbol": ["AAPL"], "last": [100]}))

    def test_session_calendar_respects_weekdays_and_holidays(self):
        holidays = pd.DataFrame([{"Date": "2026-12-14", "Description": "Test holiday"}])
        calendar = build_session_calendar(
            datetime(2026, 12, 14).date(),
            datetime(2026, 12, 16).date(),
            holidays=holidays,
        )
        self.assertEqual(len(calendar), 3)
        self.assertEqual(calendar.iloc[0]["Status"], "HOLIDAY")
        self.assertEqual(calendar.iloc[1]["Status"], "SESSION")
        self.assertTrue(calendar.iloc[1]["Open UTC"].endswith("+00:00"))


class MarketDataWarehouseTests(unittest.TestCase):
    def test_ohlcv_normalization_and_sqlite_roundtrip(self):
        raw = pd.DataFrame([
            {"Date": "2026-12-10", "Open": 10, "High": 12, "Low": 9, "Close": 11, "Volume": 100},
            {"Date": "2026-12-11", "Open": 11, "High": 13, "Low": 10, "Close": 12, "Volume": 120},
            {"Date": "2026-12-12", "Open": 12, "High": 11, "Low": 10, "Close": 11, "Volume": 100},
        ])
        clean = normalize_ohlcv(raw, "test", "1d")
        self.assertEqual(len(clean), 2)
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder) / "market.sqlite3")
            self.assertEqual(ingest_bars(clean, db), 2)
            stored = read_bars(["TEST"], "1d", db)
            self.assertEqual(len(stored), 2)
            integrity = warehouse_integrity_check(db)
            self.assertEqual(integrity["SQLite quick_check"], "ok")
            self.assertEqual(integrity["Foreign-key check"], "PASS")


class InstitutionalRiskTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.returns = pd.DataFrame(
            rng.normal(0.0004, 0.012, size=(320, 2)),
            columns=["AAA", "BBB"],
            index=pd.date_range("2025-01-01", periods=320, freq="B"),
        )
        self.weights = {"AAA": 0.6, "BBB": 0.4}

    def test_portfolio_var_outputs_finite_metrics_and_contributions(self):
        result = calculate_portfolio_risk(self.returns, self.weights, 0.95, 252)
        self.assertTrue(np.isfinite(result["historical_var"]))
        self.assertTrue(np.isfinite(result["parametric_var"]))
        self.assertEqual(len(result["contributions"]), 2)
        self.assertGreater(result["observations"], 30)
        portfolio = self.returns.mul(pd.Series(self.weights), axis=1).sum(axis=1)
        sigma = portfolio.std(ddof=1)
        mean = portfolio.mean()
        from statistics import NormalDist
        z = NormalDist().inv_cdf(0.95)
        expected_shortfall = max(0.0, -mean + sigma * NormalDist().pdf(z) / 0.05)
        self.assertAlmostEqual(result["parametric_cvar"], expected_shortfall, places=12)
        component_total = result["contributions"]["Component Parametric VaR (daily %)"].sum()
        self.assertAlmostEqual(component_total, result["parametric_var"] * 100, places=8)

    def test_var_backtest_is_one_step_ahead(self):
        result = backtest_historical_var(self.returns, self.weights, 0.95, 100)
        self.assertEqual(result["observations"], 220)
        self.assertEqual(len(result["detail"]), 220)
        self.assertGreaterEqual(result["exceptions"], 0)

    def test_risk_rejects_weights_that_do_not_match_assets(self):
        with self.assertRaises(ValueError):
            calculate_portfolio_risk(self.returns, {"AAA": 1.0})

    def test_stress_scenarios_calculate_weighted_loss_and_contributions(self):
        shocks = pd.DataFrame(
            {"AAA": [-0.20, 0.10], "BBB": [-0.10, 0.20]},
            index=["Risk-off", "Recovery"],
        )
        result = calculate_stress_scenarios(self.weights, shocks)
        risk_off = result[result["Scenario"] == "Risk-off"].iloc[0]
        self.assertAlmostEqual(risk_off["Portfolio Shock %"], -16.0)
        self.assertEqual(risk_off["Loss Severity"], "HIGH")
        self.assertAlmostEqual(risk_off["AAA Contribution %"], -12.0)

    def test_stress_scenarios_reject_shocks_below_total_loss(self):
        shocks = pd.DataFrame({"AAA": [-1.1], "BBB": [-0.1]}, index=["Invalid"])
        with self.assertRaises(ValueError):
            calculate_stress_scenarios(self.weights, shocks)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations
import unittest
import numpy as np
import pandas as pd
from performance_attribution import rolling_performance_analytics

class RollingPerformanceAnalyticsTests(unittest.TestCase):
    def make_nav(self, rows=300):
        idx = pd.date_range("2025-01-01", periods=rows, freq="B", tz="UTC")
        p = 0.0004 + 0.008 * np.sin(np.arange(rows) / 9.0)
        b = 0.0002 + 0.005 * np.sin(np.arange(rows) / 11.0)
        return pd.DataFrame({"Portfolio Return": p, "Benchmark Return": b}, index=idx)
    def test_full_window_and_benchmark_metrics(self):
        result = rolling_performance_analytics(self.make_nav(), 63)
        self.assertTrue(result.iloc[:62].isna().all().all())
        self.assertTrue({"Rolling Beta", "Rolling Tracking Error", "Rolling Information Ratio",
                         "Rolling Active Return"}.issubset(result.columns))
        self.assertTrue(np.isfinite(result.dropna(how="all").to_numpy()).all())
    def test_portfolio_only_history(self):
        result = rolling_performance_analytics(self.make_nav().drop(columns=["Benchmark Return"]), 30)
        self.assertNotIn("Rolling Beta", result.columns)
    def test_rejects_short_history_and_bad_window(self):
        with self.assertRaisesRegex(ValueError, "At least 63"):
            rolling_performance_analytics(self.make_nav(20), 63)
        with self.assertRaisesRegex(ValueError, "at least 2"):
            rolling_performance_analytics(self.make_nav(), 1)
    def test_rejects_total_loss_period(self):
        nav = self.make_nav()
        nav.iloc[0, nav.columns.get_loc("Portfolio Return")] = -1.0
        with self.assertRaisesRegex(ValueError, "greater than -100%"):
            rolling_performance_analytics(nav, 21)

    def test_treynor_and_modigliani_m2_are_annualized_and_full_window_only(self):
        data = self.make_nav(rows=6)
        result = rolling_performance_analytics(data, window=3, periods_per_year=252, risk_free_rate=0.02)
        self.assertIn("Rolling Treynor Ratio", result.columns)
        self.assertIn("Rolling Modigliani M2", result.columns)
        self.assertTrue(result.iloc[:2][["Rolling Treynor Ratio", "Rolling Modigliani M2"]].isna().all().all())
        self.assertTrue(np.isfinite(result[["Rolling Treynor Ratio", "Rolling Modigliani M2"]].dropna().to_numpy()).all())

    def test_treynor_is_missing_when_rolling_beta_is_zero(self):
        data = self.make_nav(rows=6)
        data["Portfolio Return"] = [0.01, 0.02, 0.01, 0.02, 0.01, 0.02]
        data["Benchmark Return"] = [0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
        result = rolling_performance_analytics(data, window=3)
        self.assertTrue(result["Rolling Treynor Ratio"].isna().all())

if __name__ == "__main__":
    unittest.main()

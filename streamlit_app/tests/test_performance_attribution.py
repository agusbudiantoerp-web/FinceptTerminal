import unittest

import numpy as np
import pandas as pd

from streamlit_app.performance_attribution import rolling_performance_analytics


class RollingPerformanceAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.nav = pd.DataFrame(
            {
                "Portfolio Return": [0.02, 0.01, -0.01, 0.03, -0.02, 0.02],
                "Benchmark Return": [0.01, -0.01, -0.02, 0.02, -0.01, 0.01],
            },
            index=pd.date_range("2026-01-01", periods=6, freq="B", tz="UTC"),
        )

    def test_adds_downside_deviation_sortino_and_calmar(self):
        result = rolling_performance_analytics(self.nav, window=3, periods_per_year=252)
        for column in (
            "Rolling Annualized Downside Deviation",
            "Rolling Sortino",
            "Rolling Calmar",
        ):
            self.assertIn(column, result.columns)
            self.assertTrue(np.isfinite(result[column].dropna().to_numpy(dtype=float)).all())
        self.assertTrue(result["Rolling Sortino"].notna().any())

    def test_calculates_upside_and_downside_capture_on_benchmark_conditioned_sessions(self):
        result = rolling_performance_analytics(self.nav, window=3, periods_per_year=252)
        self.assertAlmostEqual(result["Rolling Upside Capture"].iloc[2], 2.0)
        expected_downside = ((1 + 0.01) * (1 - 0.01) - 1) / ((1 - 0.01) * (1 - 0.02) - 1)
        self.assertAlmostEqual(result["Rolling Downside Capture"].iloc[2], expected_downside)
        self.assertTrue(np.isfinite(result["Rolling Upside Capture"].dropna()).all())
        self.assertTrue(np.isfinite(result["Rolling Downside Capture"].dropna()).all())

    def test_capture_metrics_remain_missing_when_window_has_no_matching_benchmark_sessions(self):
        data = self.nav.copy()
        data["Benchmark Return"] = 0.01
        result = rolling_performance_analytics(data, window=3, periods_per_year=252)
        self.assertTrue(result["Rolling Downside Capture"].isna().all())

    def test_rejects_benchmark_loss_of_one_hundred_percent(self):
        data = self.nav.copy()
        data.loc[data.index[-1], "Benchmark Return"] = -1.0
        with self.assertRaisesRegex(ValueError, "Benchmark returns"):
            rolling_performance_analytics(data, window=3, periods_per_year=252)


if __name__ == "__main__":
    unittest.main()

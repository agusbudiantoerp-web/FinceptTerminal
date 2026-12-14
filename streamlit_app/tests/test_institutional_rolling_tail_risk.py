import unittest

import numpy as np
import pandas as pd

from streamlit_app.institutional_portfolio_risk_cockpit import (
    historical_horizon_stress,
    rolling_tail_risk_analytics,
)


class InstitutionalRollingTailRiskTests(unittest.TestCase):
    def setUp(self):
        returns = np.array([0.01, -0.02, 0.015, -0.04, 0.02, -0.01, 0.005])
        nav = 100.0 * np.cumprod(np.r_[1.0, 1.0 + returns])
        self.history = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=len(nav), freq="B"),
            "NAV": nav,
        })

    def test_rolling_tail_metrics_use_full_trailing_window(self):
        result = rolling_tail_risk_analytics(self.history, window=3, periods_per_year=252, confidence=0.95)
        self.assertEqual(result["Rolling Historical VaR"].notna().sum(), 5)
        self.assertTrue((result["Rolling Historical Expected Shortfall"].dropna()
                         >= result["Rolling Historical VaR"].dropna()).all())
        self.assertTrue(np.isfinite(result.dropna().to_numpy(dtype=float)).all())

    def test_rolling_tail_metrics_reject_invalid_window_and_confidence(self):
        with self.assertRaisesRegex(ValueError, "window"):
            rolling_tail_risk_analytics(self.history, window=1)
        with self.assertRaisesRegex(ValueError, "Confidence"):
            rolling_tail_risk_analytics(self.history, window=3, confidence=1.0)

    def test_rolling_drawdown_tail_metrics_are_full_window_and_ordered(self):
        result = rolling_tail_risk_analytics(self.history, window=3, confidence=0.90)
        dar = result["Rolling Drawdown-at-Risk"]
        cdar = result["Rolling Conditional Drawdown-at-Risk"]
        self.assertTrue(dar.iloc[:2].isna().all())
        self.assertTrue(cdar.iloc[:2].isna().all())
        self.assertEqual(dar.notna().sum(), 5)
        self.assertTrue((dar.dropna() >= 0).all())
        self.assertTrue((cdar.dropna() >= dar.dropna()).all())
        self.assertTrue(np.isfinite(result[["Rolling Drawdown-at-Risk", "Rolling Conditional Drawdown-at-Risk"]].dropna().to_numpy()).all())

    def test_historical_horizon_stress_ranks_observed_compounded_windows(self):
        result = historical_horizon_stress(self.history, horizons=(2, 4, 10))
        two = result.loc[result["Horizon"] == 2].iloc[0]
        expected = min((1 - 0.02) * (1 + 0.015) - 1,
                       (1 + 0.015) * (1 - 0.04) - 1,
                       (1 - 0.04) * (1 + 0.02) - 1,
                       (1 + 0.02) * (1 - 0.01) - 1,
                       (1 - 0.01) * (1 + 0.005) - 1)
        self.assertAlmostEqual(two["Worst Return"], expected)
        self.assertEqual(two["Status"], "OBSERVED")
        self.assertEqual(result.loc[result["Horizon"] == 10, "Status"].iloc[0], "INSUFFICIENT HISTORY")

    def test_historical_horizon_stress_rejects_nonpositive_horizon(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            historical_horizon_stress(self.history, horizons=(0,))


if __name__ == "__main__":
    unittest.main()

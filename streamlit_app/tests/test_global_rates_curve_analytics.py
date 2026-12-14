import unittest

import numpy as np
import pandas as pd

from global_rates_intelligence import classify_curve_regime, curve_spread_history, curve_snapshot


class GlobalRatesCurveAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.curve = pd.DataFrame(
            {
                "3M": [5.0, 4.8, 4.5, 4.2],
                "2Y": [4.8, 4.5, 4.2, 4.0],
                "5Y": [4.5, 4.3, 4.1, 4.0],
                "10Y": [4.2, 4.1, 4.3, 4.5],
                "30Y": [4.0, 4.1, 4.4, 4.7],
            },
            index=pd.date_range("2026-01-01", periods=4, freq="B"),
        )

    def test_spread_history_uses_basis_points_and_preserves_missing_pairs(self):
        frame = self.curve.copy()
        frame.loc[frame.index[1], "2Y"] = np.nan
        result = curve_spread_history(frame)
        self.assertAlmostEqual(result.loc[self.curve.index[0], "10Y–2Y (bps)"], -60.0)
        self.assertTrue(np.isnan(result.loc[self.curve.index[1], "10Y–2Y (bps)"]))
        self.assertAlmostEqual(result.loc[self.curve.index[0], "10Y–3M (bps)"], -80.0)
        self.assertEqual(len(result), len(frame))

    def test_curve_regime_and_butterfly_are_explicit(self):
        snapshot = curve_snapshot(self.curve)
        result = classify_curve_regime(snapshot)
        self.assertEqual(result["regime"], "Steep")
        self.assertAlmostEqual(result["10y_2y_bps"], 50.0)
        self.assertAlmostEqual(result["2s10s30s_butterfly_bps"], 30.0)

    def test_curve_regime_reports_insufficient_tenors(self):
        snapshot = pd.DataFrame({"Tenor": ["2Y"], "Yield (%)": [4.0]})
        result = classify_curve_regime(snapshot)
        self.assertEqual(result["regime"], "Insufficient tenor coverage")
        self.assertTrue(np.isnan(result["10y_2y_bps"]))
        self.assertTrue(np.isnan(result["2s10s30s_butterfly_bps"]))

    def test_curve_regime_threshold_boundaries(self):
        inverted = pd.DataFrame({"Tenor": ["2Y", "10Y"], "Yield (%)": [4.5, 4.25]})
        flat = pd.DataFrame({"Tenor": ["2Y", "10Y"], "Yield (%)": [4.0, 4.1]})
        self.assertEqual(classify_curve_regime(inverted)["regime"], "Inverted")
        self.assertEqual(classify_curve_regime(flat)["regime"], "Flat")


if __name__ == "__main__":
    unittest.main()

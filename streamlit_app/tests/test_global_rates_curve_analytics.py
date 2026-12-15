import unittest

import numpy as np
import pandas as pd

from global_rates_intelligence import (classify_curve_regime, curve_pca_factors, curve_shape_history, curve_spread_history, curve_snapshot)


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

    def test_curve_shape_history_calculates_butterfly_and_regimes(self):
        result = curve_shape_history(self.curve)
        self.assertAlmostEqual(result.iloc[0]["10Y–2Y slope (bps)"], -60.0)
        self.assertAlmostEqual(result.iloc[0]["2s10s30s butterfly (bps)"], -10.0)
        self.assertEqual(result.iloc[0]["Curve regime"], "Inverted")
        self.assertEqual(result.iloc[-1]["Curve regime"], "Steep")
        self.assertTrue(result["Regime transition"].any())

    def test_curve_shape_history_preserves_missing_values_and_validates_thresholds(self):
        frame = self.curve.copy()
        frame.loc[frame.index[1], ["2Y", "10Y", "30Y"]] = np.nan
        result = curve_shape_history(frame)
        self.assertEqual(result.iloc[1]["Curve regime"], "Unavailable")
        self.assertTrue(np.isnan(result.iloc[1]["2s10s30s butterfly (bps)"]))
        with self.assertRaisesRegex(ValueError, "below steepening"):
            curve_shape_history(self.curve, inversion_threshold_bps=30, steep_threshold_bps=20)
        with self.assertRaisesRegex(ValueError, "requires 2Y"):
            curve_shape_history(self.curve[["3M", "10Y"]])

    def test_curve_pca_returns_three_factors_and_variance_shares(self):
        factors, loadings = curve_pca_factors(self.curve)
        self.assertEqual(list(factors.columns), ["PC1", "PC2", "PC3"])
        self.assertEqual(len(factors), len(self.curve))
        self.assertEqual(set(loadings["Tenor"]), set(self.curve.columns))
        explained = loadings.attrs["explained_variance_pct"]
        self.assertAlmostEqual(sum(explained.values()), 100.0, places=8)
        self.assertTrue(np.isfinite(factors.to_numpy()).all())
        self.assertTrue(np.isfinite(loadings[["PC1", "PC2", "PC3"]].to_numpy()).all())

    def test_curve_pca_requires_three_tenors_and_complete_observations(self):
        with self.assertRaisesRegex(ValueError, "three numeric maturity"):
            curve_pca_factors(self.curve[["2Y", "10Y"]])
        sparse = self.curve.copy()
        sparse.loc[:, :] = np.nan
        with self.assertRaisesRegex(ValueError, "three complete dated"):
            curve_pca_factors(sparse)

    def test_curve_pca_rejects_zero_variation(self):
        flat = pd.DataFrame(
            {"3M": [4.0] * 4, "2Y": [4.1] * 4, "10Y": [4.2] * 4},
            index=pd.date_range("2026-01-01", periods=4),
        )
        with self.assertRaisesRegex(ValueError, "no cross-date yield variation"):
            curve_pca_factors(flat)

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

import unittest
from statistics import NormalDist

import numpy as np
import pandas as pd

from streamlit_app.multi_asset_risk_intelligence import calculate_multi_asset_risk


class MultiAssetRiskIntelligenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(44)
        self.dates = pd.date_range("2024-01-01", periods=180, freq="B")
        self.returns = pd.DataFrame({
            "Date": self.dates,
            "AAA": rng.normal(0.0005, 0.012, len(self.dates)),
            "BBB": rng.normal(0.0002, 0.008, len(self.dates)),
            "CCC": rng.normal(0.0001, 0.01, len(self.dates)),
        })
        self.weights = {"AAA": 0.4, "BBB": 0.35, "CCC": 0.25}

    def test_var_uses_exact_requested_confidence_quantile(self):
        confidence = 0.97
        result = calculate_multi_asset_risk(self.returns, self.weights, confidence=confidence)
        portfolio = self.returns[["AAA", "BBB", "CCC"]].to_numpy() @ np.array([0.4, 0.35, 0.25])
        mean = float(np.mean(portfolio))
        vol = float(np.std(portfolio, ddof=1))
        z = NormalDist().inv_cdf(confidence)
        expected = max(0.0, z * vol - mean)
        expected_es = max(0.0, -mean + NormalDist().pdf(z) * vol / (1-confidence))
        self.assertAlmostEqual(result["parametric_var"], expected, places=10)
        self.assertAlmostEqual(result["parametric_es"], expected_es, places=10)

    def test_risk_contributions_reconcile_to_portfolio_volatility(self):
        result = calculate_multi_asset_risk(self.returns, self.weights)
        self.assertAlmostEqual(float(result["asset_risk"]["Risk Contribution %"].sum()), 100.0, places=6)
        self.assertAlmostEqual(float(result["asset_risk"]["Component Risk"].sum()), result["portfolio_volatility"], places=10)

    def test_factor_regression_returns_coefficients_and_r_squared(self):
        factors = pd.DataFrame({
            "Date": self.dates,
            "MARKET": np.linspace(-0.01, 0.01, len(self.dates)),
            "VALUE": np.sin(np.arange(len(self.dates))/7) * 0.004,
        })
        result = calculate_multi_asset_risk(self.returns, self.weights, factor_frame=factors)
        self.assertEqual(len(result["factor"]), 3)
        self.assertGreaterEqual(result["factor"].attrs["r_squared"], 0.0)
        self.assertTrue(np.isfinite(result["factor"]["Regression Coefficient"]).all())

    def test_rejects_boolean_asset_returns(self):
        bad = self.returns.copy()
        bad["AAA"] = bad["AAA"].astype(object)
        bad.loc[0, "AAA"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_multi_asset_risk(bad, self.weights)

    def test_rejects_boolean_weights(self):
        bad_weights = dict(self.weights)
        bad_weights["AAA"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_multi_asset_risk(self.returns, bad_weights)

    def test_rejects_boolean_factor_returns(self):
        factors = pd.DataFrame({"Date": self.dates, "MARKET": np.linspace(-0.01, 0.01, len(self.dates))})
        factors["MARKET"] = factors["MARKET"].astype(object)
        factors.loc[0, "MARKET"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_multi_asset_risk(self.returns, self.weights, factor_frame=factors)

    def test_rejects_collinear_factor_inputs(self):
        base = np.linspace(-0.01, 0.01, len(self.dates))
        factors = pd.DataFrame({"Date": self.dates, "F1": base, "F2": base * 2})
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            calculate_multi_asset_risk(self.returns, self.weights, factor_frame=factors)

    def test_rejects_duplicate_factor_names(self):
        factors = pd.DataFrame({
            "Date": self.dates,
            "F1": np.linspace(-0.01, 0.01, len(self.dates)),
            "F2": np.sin(np.arange(len(self.dates))/4) * 0.01,
        })
        factors.columns = ["Date", "F1", "F1"]
        with self.assertRaisesRegex(ValueError, "unique"):
            calculate_multi_asset_risk(self.returns, self.weights, factor_frame=factors)


if __name__ == "__main__":
    unittest.main()

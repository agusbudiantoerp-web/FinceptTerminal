import unittest

import numpy as np
import pandas as pd

from streamlit_app.factor_risk_model import calculate_factor_decomposition


class FactorRiskModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.index = pd.date_range("2022-01-01", periods=300, freq="B")
        self.factors = pd.DataFrame({
            "MARKET": rng.normal(0.0003, 0.01, len(self.index)),
            "VALUE": rng.normal(0.0001, 0.006, len(self.index)),
            "MOMENTUM": rng.normal(0.0002, 0.008, len(self.index)),
        }, index=self.index)
        x = self.factors.to_numpy()
        self.assets = pd.DataFrame({
            "FUND_A": 0.0001 + x @ np.array([1.1, 0.3, -0.2]) + rng.normal(0, 0.004, len(x)),
            "FUND_B": -0.0001 + x @ np.array([0.7, -0.1, 0.8]) + rng.normal(0, 0.006, len(x)),
        }, index=self.index)

    def test_factor_betas_and_variance_contributions_reconcile(self):
        result = calculate_factor_decomposition(self.assets, self.factors)
        self.assertEqual(len(result["summary"]), 2)
        self.assertEqual(len(result["betas"]), 6)
        for _, group in result["factor_contributions"].groupby("Asset"):
            self.assertAlmostEqual(float(group["Systematic Variance Contribution %"].sum()), 100.0, places=5)
        self.assertTrue(np.isfinite(result["betas"]["Beta"]).all())
        self.assertTrue((result["summary"]["R-squared %"] > 0).all())


    def test_alpha_inference_and_model_fit_diagnostics_are_reported(self):
        result = calculate_factor_decomposition(self.assets, self.factors, hac_lags=5)
        summary = result["summary"]
        required = {
            "Alpha (annualized arithmetic %)", "Alpha Std Error (daily %)",
            "Alpha t-stat", "Alpha 95% CI Lower (daily %)",
            "Alpha 95% CI Upper (daily %)", "Adjusted R-squared %",
            "Model F-stat", "Model F-test p-value",
        }
        self.assertTrue(required.issubset(summary.columns))
        self.assertTrue(np.isfinite(summary[list(required)].to_numpy(dtype=float)).all())
        self.assertTrue((summary["Alpha 95% CI Lower (daily %)"] <= summary["Alpha (daily %)"]).all())
        self.assertTrue((summary["Alpha 95% CI Upper (daily %)"] >= summary["Alpha (daily %)"]).all())
        self.assertTrue((summary["Adjusted R-squared %"] <= summary["R-squared %"] + 1e-10).all())
        self.assertTrue(((summary["Model F-test p-value"] >= 0) & (summary["Model F-test p-value"] <= 1)).all())

    def test_newey_west_hac_standard_errors_are_finite(self):
        result = calculate_factor_decomposition(self.assets, self.factors, hac_lags=5)
        self.assertTrue(np.isfinite(result["betas"]["Beta Std Error"]).all())
        self.assertTrue((result["betas"]["Beta Std Error"] >= 0).all())

    def test_beta_confidence_intervals_are_centered_and_ordered(self):
        result = calculate_factor_decomposition(self.assets, self.factors, hac_lags=5)
        betas = result["betas"]
        self.assertTrue((betas["Approx. 95% CI Lower"] <= betas["Beta"]).all())
        self.assertTrue((betas["Approx. 95% CI Upper"] >= betas["Beta"]).all())
        np.testing.assert_allclose(
            betas["Approx. 95% CI Upper"] - betas["Beta"],
            1.96 * betas["Beta Std Error"],
            rtol=1e-10, atol=1e-12,
        )
        self.assertTrue((betas["CI Method"] == "Normal approximation").all())

    def test_hac_lags_zero_is_valid(self):
        result = calculate_factor_decomposition(self.assets, self.factors, hac_lags=0)
        self.assertTrue(np.isfinite(result["betas"]["Beta t-stat"]).all())

    def test_rejects_invalid_hac_lags(self):
        for invalid in (-1, 1.5, True):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "HAC lags"):
                    calculate_factor_decomposition(self.assets, self.factors, hac_lags=invalid)

    def test_rejects_duplicate_dates(self):
        assets = pd.concat([self.assets, self.assets.iloc[[0]]])
        factors = pd.concat([self.factors, self.factors.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "dates must be unique"):
            calculate_factor_decomposition(assets, factors)

    def test_rejects_overlapping_asset_and_factor_names(self):
        factors = self.factors.rename(columns={"MARKET": "FUND_A"})
        with self.assertRaisesRegex(ValueError, "distinct names"):
            calculate_factor_decomposition(self.assets, factors)

    def test_rejects_nonfinite_aligned_returns(self):
        assets = self.assets.copy()
        assets.iloc[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_factor_decomposition(assets, self.factors)

    def test_rejects_collinear_factor_design(self):
        factors = self.factors.copy()
        factors["MARKET_COPY"] = factors["MARKET"] * 2
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            calculate_factor_decomposition(self.assets, factors)


    def test_rejects_factor_covariance_overflow(self):
        factors = pd.DataFrame({
            "EXTREME": np.linspace(1e200, 1.1e200, len(self.index)),
        }, index=self.index)
        with self.assertRaisesRegex(ValueError, "Factor covariance"):
            calculate_factor_decomposition(self.assets, factors)

    def test_rejects_hac_covariance_overflow(self):
        factors = pd.DataFrame({
            "FACTOR_A": np.linspace(1e200, 1.1e200, len(self.index)),
        }, index=self.index)
        assets = pd.DataFrame({
            "ASSET_A": np.linspace(0.001, 0.002, len(self.index)),
        }, index=self.index)
        with self.assertRaisesRegex(ValueError, "HAC|covariance|non-finite"):
            calculate_factor_decomposition(assets, factors, hac_lags=2)

    def test_rejects_no_common_dates(self):
        shifted = self.factors.copy()
        shifted.index = shifted.index + pd.Timedelta(days=1000)
        with self.assertRaisesRegex(ValueError, "no matching dates"):
            calculate_factor_decomposition(self.assets, shifted)

    def test_rejects_non_datetime_return_indexes(self):
        assets = self.assets.copy()
        factors = self.factors.copy()
        assets.index = range(len(assets))
        with self.assertRaisesRegex(ValueError, "DatetimeIndex"):
            calculate_factor_decomposition(assets, factors)

    def test_rejects_nat_in_return_index(self):
        assets = self.assets.copy()
        assets.index = pd.DatetimeIndex([pd.NaT if i == 0 else value for i, value in enumerate(assets.index)])
        with self.assertRaisesRegex(ValueError, "DatetimeIndex"):
            calculate_factor_decomposition(assets, self.factors)

    def test_rejects_boolean_return_values(self):
        assets = self.assets.copy()
        assets.iloc[0, 0] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_factor_decomposition(assets, self.factors)

    def test_sorts_unsorted_datetime_observations_before_regression(self):
        shuffled = self.assets.sample(frac=1.0, random_state=42)
        result = calculate_factor_decomposition(shuffled, self.factors)
        self.assertTrue(result["aligned_returns"].index.is_monotonic_increasing)

    def test_weighted_portfolio_factor_exposure_reconciles_and_applies_shocks(self):
        from streamlit_app.factor_risk_model import calculate_weighted_portfolio_factor_exposure
        result = calculate_factor_decomposition(self.assets, self.factors)
        weights = pd.Series({"FUND_A": 60.0, "FUND_B": 40.0})
        shocks = pd.Series({"MARKET": -2.0, "VALUE": 1.0, "MOMENTUM": 0.5})
        portfolio = calculate_weighted_portfolio_factor_exposure(result["betas"], result["factor_covariance"], weights, shocks)
        self.assertAlmostEqual(portfolio["summary"].iloc[0]["Weight total (%)"], 100.0)
        self.assertAlmostEqual(portfolio["exposures"]["Systematic variance contribution %"].sum(), 100.0, places=7)
        expected_beta = (result["betas"].pivot(index="Asset", columns="Factor", values="Beta").loc["FUND_A"] * 0.6 + result["betas"].pivot(index="Asset", columns="Factor", values="Beta").loc["FUND_B"] * 0.4)
        actual_beta = portfolio["exposures"].set_index("Factor")["Portfolio beta"]
        pd.testing.assert_series_equal(actual_beta.sort_index(), expected_beta.sort_index(), check_names=False)
        expected_impact = expected_beta * shocks
        actual_impact = portfolio["scenario"].set_index("Factor")["Estimated portfolio impact (%)"]
        pd.testing.assert_series_equal(actual_impact.sort_index(), expected_impact.sort_index(), check_names=False)

    def test_weighted_portfolio_factor_exposure_rejects_invalid_weights_and_shocks(self):
        from streamlit_app.factor_risk_model import calculate_weighted_portfolio_factor_exposure
        result = calculate_factor_decomposition(self.assets, self.factors)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            calculate_weighted_portfolio_factor_exposure(result["betas"], result["factor_covariance"], pd.Series({"FUND_A": 1.0, "FUND_B": -0.1}))
        with self.assertRaisesRegex(ValueError, "exactly one shock"):
            calculate_weighted_portfolio_factor_exposure(result["betas"], result["factor_covariance"], pd.Series({"FUND_A": 1.0, "FUND_B": 1.0}), pd.Series({"MARKET": 1.0}))


    def test_weighted_portfolio_factor_exposure_rejects_duplicate_asset_factor_rows(self):
        from streamlit_app.factor_risk_model import calculate_weighted_portfolio_factor_exposure
        result = calculate_factor_decomposition(self.assets, self.factors)
        duplicated = pd.concat([result["betas"], result["betas"].iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique, nonblank"):
            calculate_weighted_portfolio_factor_exposure(
                duplicated, result["factor_covariance"], pd.Series({"FUND_A": 0.6, "FUND_B": 0.4})
            )

    def test_weighted_portfolio_factor_exposure_rejects_nonfinite_betas(self):
        from streamlit_app.factor_risk_model import calculate_weighted_portfolio_factor_exposure
        result = calculate_factor_decomposition(self.assets, self.factors)
        invalid = result["betas"].copy()
        invalid.loc[0, "Beta"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            calculate_weighted_portfolio_factor_exposure(
                invalid, result["factor_covariance"], pd.Series({"FUND_A": 0.6, "FUND_B": 0.4})
            )

    def test_weighted_portfolio_factor_exposure_rejects_boolean_shocks(self):
        from streamlit_app.factor_risk_model import calculate_weighted_portfolio_factor_exposure
        result = calculate_factor_decomposition(self.assets, self.factors)
        shocks = pd.Series({"MARKET": True, "VALUE": 0.0, "MOMENTUM": 0.0})
        with self.assertRaisesRegex(ValueError, "not booleans"):
            calculate_weighted_portfolio_factor_exposure(
                result["betas"], result["factor_covariance"],
                pd.Series({"FUND_A": 0.6, "FUND_B": 0.4}), shocks
            )

if __name__ == "__main__":
    unittest.main()

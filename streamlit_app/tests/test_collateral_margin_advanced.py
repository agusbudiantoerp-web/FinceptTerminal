import unittest

import pandas as pd

from streamlit_app.collateral_margin import (
    calculate_csa_margin_call,
    calculate_simm_style_initial_margin,
)


class AdvancedCollateralMarginTests(unittest.TestCase):
    def setUp(self):
        self.sensitivities = pd.DataFrame([
            {"Risk Class":"Rates","Risk Measure":"Delta","Bucket":"2Y","Risk Factor":"R2","Sensitivity":10,"Risk Weight":1},
            {"Risk Class":"Rates","Risk Measure":"Delta","Bucket":"2Y","Risk Factor":"R5","Sensitivity":20,"Risk Weight":1},
            {"Risk Class":"Rates","Risk Measure":"Delta","Bucket":"10Y","Risk Factor":"R10","Sensitivity":5,"Risk Weight":1},
            {"Risk Class":"FX","Risk Measure":"Delta","Bucket":"G10","Risk Factor":"EURUSD","Sensitivity":-8,"Risk Weight":2},
        ])

    def test_simm_style_margin_aggregates_bucket_and_class(self):
        result = calculate_simm_style_initial_margin(
            self.sensitivities, intra_bucket_correlation=0.25,
            inter_bucket_correlation=0.0, concentration_multiplier=1.0,
        )
        expected_rates = (600 ** 0.5) + 5.0
        expected_fx = 16.0
        self.assertAlmostEqual(
            result["risk_class_margin"].loc[
                result["risk_class_margin"]["Risk Class"] == "Rates", "Class Margin"
            ].iloc[0],
            expected_rates,
        )
        self.assertAlmostEqual(result["base_margin"], expected_rates + expected_fx)

    def test_concentration_multiplier_scales_margin(self):
        base = calculate_simm_style_initial_margin(self.sensitivities)
        stressed = calculate_simm_style_initial_margin(self.sensitivities, concentration_multiplier=1.5)
        self.assertAlmostEqual(stressed["initial_margin"], base["initial_margin"] * 1.5)

    def test_rejects_invalid_correlation(self):
        with self.assertRaisesRegex(ValueError, "Correlations"):
            calculate_simm_style_initial_margin(self.sensitivities, intra_bucket_correlation=1.2)

    def test_rejects_duplicate_risk_factor(self):
        frame = pd.concat([self.sensitivities, self.sensitivities.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            calculate_simm_style_initial_margin(frame)

    def test_csa_call_applies_threshold_ia_mta_and_rounding(self):
        result = calculate_csa_margin_call(
            net_exposure=1000, collateral_received=300, collateral_posted=50,
            threshold=100, independent_amount=50,
            minimum_transfer_amount=100, rounding_unit=250,
        )
        self.assertEqual(result["raw_transfer"], 600)
        self.assertEqual(result["transfer_amount"], 750)
        self.assertEqual(result["transfer_direction"], "CALL TO RECEIVE")

    def test_csa_transfer_below_mta_is_suppressed(self):
        result = calculate_csa_margin_call(
            net_exposure=200, collateral_received=100, collateral_posted=0,
            threshold=50, independent_amount=0,
            minimum_transfer_amount=100, rounding_unit=10,
        )
        self.assertEqual(result["transfer_amount"], 0)
        self.assertEqual(result["transfer_direction"], "BELOW MTA - NO TRANSFER")

    def test_csa_negative_transfer_returns_collateral(self):
        result = calculate_csa_margin_call(
            net_exposure=-100, collateral_received=100, collateral_posted=0,
            threshold=0, independent_amount=0,
            minimum_transfer_amount=10, rounding_unit=10,
        )
        self.assertEqual(result["transfer_amount"], -100)
        self.assertEqual(result["transfer_direction"], "RETURN / POST COLLATERAL")

    def test_rejects_invalid_csa_inputs(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_csa_margin_call(float("nan"))


if __name__ == "__main__":
    unittest.main()

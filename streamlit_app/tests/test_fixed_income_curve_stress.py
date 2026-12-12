import unittest

import numpy as np
import pandas as pd

from streamlit_app.fixed_income_portfolio_intelligence import (
    analyze_bond_universe,
    build_curve_stress_scenarios,
    key_rate_durations,
    stress_curve_scenarios,
)


class FixedIncomeCurveStressTests(unittest.TestCase):
    def setUp(self):
        self.curve = pd.DataFrame({
            "tenor_years": [0.5, 1, 2, 5, 10, 20, 30],
            "zero_rate": [0.04, 0.041, 0.043, 0.047, 0.05, 0.052, 0.053],
        })
        self.bonds = pd.DataFrame([
            {"bond_id": "GOV2", "coupon_rate": 0.04, "maturity_years": 2,
             "face_value": 1000000, "ytm": 0.043, "frequency": 2,
             "market_value": 990000, "credit_spread_bps": 0},
            {"bond_id": "CORP10", "coupon_rate": 0.06, "maturity_years": 10,
             "face_value": 1000000, "ytm": 0.057, "frequency": 2,
             "market_value": 1020000, "credit_spread_bps": 150},
        ])

    def test_builds_eight_distinct_curve_scenarios(self):
        scenarios = build_curve_stress_scenarios(self.curve, 100)
        self.assertEqual(len(scenarios), 8)
        self.assertTrue(all(len(frame) == len(self.curve) for frame in scenarios.values()))
        signatures = {tuple(np.round(frame.zero_rate.to_numpy(), 10)) for frame in scenarios.values()}
        self.assertEqual(len(signatures), 8)

    def test_parallel_bear_shock_raises_every_curve_node(self):
        scenarios = build_curve_stress_scenarios(self.curve, 75)
        delta = scenarios["Parallel Bear"].zero_rate.to_numpy() - self.curve.zero_rate.to_numpy()
        np.testing.assert_allclose(delta, np.full(len(self.curve), 0.0075))

    def test_nonparallel_stress_full_repricing_returns_all_bonds(self):
        result = stress_curve_scenarios(self.bonds, self.curve, 100, 75)
        self.assertEqual(result["Scenario"].nunique(), 8)
        self.assertEqual(len(result), 16)
        self.assertTrue(np.isfinite(result.select_dtypes(include=[np.number])).all().all())
        bear = result[result["Scenario"] == "Parallel Bear"]
        bull = result[result["Scenario"] == "Parallel Bull"]
        self.assertTrue((bear["Rate Shock P&L"] < 0).all())
        self.assertTrue((bull["Rate Shock P&L"] > 0).all())

    def test_credit_spread_widening_reduces_bond_value(self):
        result = stress_curve_scenarios(self.bonds, self.curve, 100, 100)
        self.assertTrue((result["Spread Shock P&L"] < 0).all())
        self.assertTrue((result["Combined Shock P&L"] <= result["Rate Shock P&L"]).all())

    def test_key_rate_dv01_is_finite(self):
        result = key_rate_durations(1000, 0.05, 7, 2, self.curve, 50, 1)
        self.assertEqual(len(result), len(self.curve))
        self.assertTrue(np.isfinite(result[["key_rate_duration", "dv01_per_face"]]).all().all())

    def test_rejects_invalid_stress_size(self):
        with self.assertRaisesRegex(ValueError, "shock"):
            build_curve_stress_scenarios(self.curve, 0)
        with self.assertRaisesRegex(ValueError, "widening"):
            stress_curve_scenarios(self.bonds, self.curve, 100, -1)

    def test_rejects_invalid_bond_universe(self):
        invalid = self.bonds.copy()
        invalid.loc[0, "market_value"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            analyze_bond_universe(invalid)


    def test_rejects_nonstandard_coupon_frequency(self):
        invalid = self.bonds.copy()
        invalid.loc[0, "frequency"] = 2.5
        with self.assertRaisesRegex(ValueError, "frequency"):
            analyze_bond_universe(invalid)

    def test_rejects_nonfinite_credit_spread(self):
        invalid = self.bonds.copy()
        invalid.loc[0, "credit_spread_bps"] = np.inf
        with self.assertRaisesRegex(ValueError, "Credit spreads"):
            analyze_bond_universe(invalid)

    def test_rejects_duplicate_curve_tenors(self):
        invalid = pd.concat([self.curve, self.curve.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            build_curve_stress_scenarios(invalid, 100)


if __name__ == "__main__":
    unittest.main()

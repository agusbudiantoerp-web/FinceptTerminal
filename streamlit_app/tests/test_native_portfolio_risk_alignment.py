from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from streamlit_app.native_portfolio_risk import (
    build_common_close_matrix,
    calculate_aligned_returns,
    calculate_scenario_loss_attribution,
)


class NativePortfolioRiskAlignmentTests(unittest.TestCase):
    def test_aligns_only_observed_common_timestamps_without_forward_fill(self):
        dates_a = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
        dates_b = pd.to_datetime(["2025-01-01", "2025-01-03"])
        matrix = build_common_close_matrix({
            "aaa": pd.Series([100.0, 110.0, 120.0], index=dates_a),
            "bbb": pd.Series([50.0, 60.0], index=dates_b),
        })
        self.assertEqual(matrix.index.tolist(), [dates_a[0], dates_a[2]])
        self.assertEqual(matrix.columns.tolist(), ["AAA", "BBB"])
        self.assertEqual(matrix.loc[dates_a[2], "BBB"], 60.0)

    def test_rejects_no_common_observations(self):
        a = pd.Series([100.0], index=pd.to_datetime(["2025-01-01"]))
        b = pd.Series([50.0], index=pd.to_datetime(["2025-01-02"]))
        with self.assertRaisesRegex(ValueError, "common observed"):
            build_common_close_matrix({"AAA": a, "BBB": b})

    def test_discards_nonpositive_and_nonfinite_closes(self):
        dates = pd.date_range("2025-01-01", periods=4)
        matrix = build_common_close_matrix({
            "AAA": pd.Series([100.0, 0.0, np.inf, 110.0], index=dates),
        })
        self.assertEqual(matrix["AAA"].tolist(), [100.0, 110.0])

    def test_calculates_returns_from_aligned_observations(self):
        dates = pd.date_range("2025-01-01", periods=3)
        matrix = pd.DataFrame({"AAA": [100.0, 110.0, 121.0]}, index=dates)
        returns = calculate_aligned_returns(matrix)
        self.assertEqual(len(returns), 2)
        self.assertTrue(np.allclose(returns["AAA"].to_numpy(), [0.10, 0.10]))

    def test_rejects_invalid_close_matrix(self):
        for frame in (
            pd.DataFrame(),
            pd.DataFrame({"AAA": [100.0, np.inf]}),
            pd.DataFrame({"AAA": [100.0, 0.0]}),
        ):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                calculate_aligned_returns(frame)



    def test_scenario_loss_attribution_reconciles_to_portfolio_loss(self):
        scenarios = pd.DataFrame({
            "Scenario": ["IDX selloff", "Rates shock"],
            "AAA": [-0.20, -0.05],
            "BBB": [-0.10, -0.15],
        })
        result = calculate_scenario_loss_attribution(
            scenarios, {"AAA": 0.6, "BBB": 0.4}, 1_000_000
        )
        self.assertAlmostEqual(result.loc[0, "AAA loss contribution"], 120_000)
        self.assertAlmostEqual(result.loc[0, "BBB loss contribution"], 40_000)
        self.assertAlmostEqual(result.loc[0, "Portfolio loss"], 160_000)
        self.assertAlmostEqual(result.loc[1, "Portfolio loss"], 90_000)
        self.assertTrue(np.allclose(result["Reconciliation difference"], 0))

    def test_scenario_loss_attribution_normalizes_weights_and_gains_are_negative_losses(self):
        scenarios = pd.DataFrame({"Scenario": ["Recovery"], "AAA": [0.10], "BBB": [0.0]})
        result = calculate_scenario_loss_attribution(scenarios, {"AAA": 3, "BBB": 1}, 400)
        self.assertAlmostEqual(result.loc[0, "Portfolio loss"], -30)
        self.assertAlmostEqual(result.loc[0, "Portfolio loss %"], -7.5)

    def test_scenario_loss_attribution_rejects_invalid_inputs(self):
        good = pd.DataFrame({"Scenario": ["Stress"], "AAA": [-0.1], "BBB": [-0.2]})
        cases = [
            (good.iloc[:0], {"AAA": 0.5, "BBB": 0.5}, 100),
            (good, {"AAA": 1.0}, 100),
            (good.assign(AAA=[True]), {"AAA": 0.5, "BBB": 0.5}, 100),
            (good.assign(AAA=[float("inf")]), {"AAA": 0.5, "BBB": 0.5}, 100),
            (good.assign(AAA=[-1.1]), {"AAA": 0.5, "BBB": 0.5}, 100),
            (good, {"AAA": 0.5, "BBB": 0.5}, 0),
            (good.assign(Scenario=[""]), {"AAA": 0.5, "BBB": 0.5}, 100),
            (pd.DataFrame({"Scenario": ["Stress", "Stress"], "AAA": [-0.1, -0.2], "BBB": [-0.1, -0.2]}), {"AAA": 0.5, "BBB": 0.5}, 100),
        ]
        for scenarios, weights, value in cases:
            with self.subTest(scenarios=scenarios, weights=weights, value=value), self.assertRaises(ValueError):
                calculate_scenario_loss_attribution(scenarios, weights, value)

if __name__ == "__main__":
    unittest.main()

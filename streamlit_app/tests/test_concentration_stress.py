import unittest

import pandas as pd

from streamlit_app.concentration_stress import calculate_concentration_stress


class ConcentrationStressTests(unittest.TestCase):
    def setUp(self):
        self.holdings = pd.DataFrame({
            "Symbol": ["AAA", "BBB", "CCC"],
            "Market Value": [500.0, 300.0, 200.0],
            "Sector": ["Tech", "Tech", "Energy"],
            "Issuer": ["A", "B", "C"],
            "Account": ["Fund 1", "Fund 1", "Fund 2"],
        })

    def test_single_dimension_shock_reconciles_to_portfolio(self):
        detail, summary = calculate_concentration_stress(self.holdings, {"sector": -20})
        self.assertAlmostEqual(summary["scenario_pnl"], -200.0)
        self.assertAlmostEqual(summary["scenario_return_pct"], -20.0)
        self.assertAlmostEqual(summary["scenario_value"], 800.0)
        self.assertAlmostEqual(detail["Scenario P&L"].sum(), summary["scenario_pnl"])

    def test_multiple_dimensions_apply_to_positions_and_cap_total_loss(self):
        detail, summary = calculate_concentration_stress(
            self.holdings, {"sector": -30, "issuer": -20}
        )
        self.assertAlmostEqual(summary["scenario_pnl"], -500.0)
        self.assertAlmostEqual(summary["scenario_value"], 500.0)
        self.assertEqual(summary["dimensions"], 2)
        self.assertAlmostEqual(detail["Scenario P&L"].sum(), -500.0)

    def test_positive_and_negative_shocks_can_offset(self):
        _, summary = calculate_concentration_stress(
            self.holdings, {"sector": -10, "account": 10}
        )
        self.assertAlmostEqual(summary["scenario_pnl"], 0.0)

    def test_unclassified_values_are_supported(self):
        frame = self.holdings.drop(columns=["Sector"])
        _, summary = calculate_concentration_stress(frame, {"issuer": -10})
        self.assertAlmostEqual(summary["scenario_pnl"], -100.0)

    def test_invalid_shocks_and_holdings_are_rejected(self):
        for shock in (True, float("nan"), float("inf"), -101, 101, "bad"):
            with self.subTest(shock=shock):
                with self.assertRaises(ValueError):
                    calculate_concentration_stress(self.holdings, {"sector": shock})
        with self.assertRaises(ValueError):
            calculate_concentration_stress(self.holdings, {"unknown": -10})
        with self.assertRaises(ValueError):
            calculate_concentration_stress(self.holdings, {})
        bad = self.holdings.copy()
        bad.loc[0, "Market Value"] = 0
        with self.assertRaises(ValueError):
            calculate_concentration_stress(bad, {"sector": -10})

    def test_shocks_require_the_requested_classification(self):
        with self.assertRaisesRegex(ValueError, "missing classification"):
            calculate_concentration_stress(
                self.holdings.drop(columns=["Sector"]), {"sector": -10}
            )


if __name__ == "__main__":
    unittest.main()

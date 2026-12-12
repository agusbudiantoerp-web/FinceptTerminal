import unittest

import pandas as pd

from streamlit_app.collateral_margin import calculate_portfolio_margin


class PortfolioMarginEngineTests(unittest.TestCase):
    def setUp(self):
        self.positions = pd.DataFrame([
            {"Symbol":"LONG-A","Product Group":"Index","Netting Group":"BOOK-A","Side":"LONG",
             "Quantity":10,"Multiplier":1,"Price":100,"Initial Margin %":10,
             "Maintenance Margin %":8,"Worst Scenario Loss":80},
            {"Symbol":"SHORT-A","Product Group":"Index","Netting Group":"BOOK-A","Side":"SHORT",
             "Quantity":5,"Multiplier":1,"Price":100,"Initial Margin %":10,
             "Maintenance Margin %":8,"Worst Scenario Loss":30},
        ])

    def test_offsets_are_capped_by_smaller_side(self):
        result = calculate_portfolio_margin(self.positions, 0.5, 1.0, 0.0)
        group = result["netting_groups"].iloc[0]
        self.assertAlmostEqual(group["Initial Margin Offset Credit"], 25.0)
        self.assertAlmostEqual(group["Net Initial Margin"], 125.0)
        self.assertAlmostEqual(result["positions"]["Initial Margin Offset Credit"].sum(), 25.0)

    def test_scenario_loss_is_margin_floor(self):
        positions = self.positions.copy()
        positions["Worst Scenario Loss"] = [500, 400]
        result = calculate_portfolio_margin(positions, 0.5, 1.0, 0.0)
        self.assertGreater(result["summary"]["initial_margin_requirement"], 100)

    def test_concentration_addon_applies(self):
        result = calculate_portfolio_margin(self.positions, 0.0, 0.4, 0.1)
        self.assertGreater(result["summary"]["concentration_addon"], 0)

    def test_no_offset_between_distinct_netting_groups(self):
        positions = self.positions.copy()
        positions.loc[1, "Netting Group"] = "BOOK-B"
        result = calculate_portfolio_margin(positions, 1.0, 1.0, 0.0)
        self.assertEqual(result["summary"]["initial_margin_offset_credit"], 0.0)

    def test_rejects_invalid_side(self):
        positions = self.positions.copy()
        positions.loc[0, "Side"] = "BUY"
        with self.assertRaisesRegex(ValueError, "LONG or SHORT"):
            calculate_portfolio_margin(positions)

    def test_rejects_negative_scenario_loss(self):
        positions = self.positions.copy()
        positions.loc[0, "Worst Scenario Loss"] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            calculate_portfolio_margin(positions)

    def test_rejects_maintenance_above_initial(self):
        positions = self.positions.copy()
        positions["Maintenance Margin %"] = 20
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            calculate_portfolio_margin(positions)

    def test_rejects_invalid_offset_rate(self):
        with self.assertRaisesRegex(ValueError, "Offset rate"):
            calculate_portfolio_margin(self.positions, 1.5)


if __name__ == "__main__":
    unittest.main()

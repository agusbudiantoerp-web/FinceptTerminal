import unittest
import pandas as pd
from streamlit_app.portfolio_execution import validate_orders, build_execution_schedule

class PortfolioExecutionTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame([{
            "Symbol":"BBCA.JK","Side":"BUY","Quantity":1000,
            "Reference Price":9000,"ADV":1000000,"Volatility":0.02,"Lot Size":100
        }])

    def test_schedule_respects_adv_slice_cap_and_lot(self):
        summary, schedule = build_execution_schedule(self.orders, slices=5, participation=0.10)
        self.assertTrue((schedule["Child Qty"] % 100 == 0).all())
        self.assertTrue((schedule["Participation %"] <= 2.000001).all())
        self.assertEqual(int(summary.iloc[0]["Scheduled Qty"]), 1000)

    def test_low_adv_leaves_unscheduled_quantity(self):
        orders = self.orders.copy()
        orders.loc[0, "ADV"] = 1000
        summary, schedule = build_execution_schedule(orders, slices=5, participation=0.10)
        self.assertGreater(summary.iloc[0]["Unscheduled Qty"], 0)
        self.assertTrue(schedule.empty)

    def test_invalid_side_rejected(self):
        orders = self.orders.copy()
        orders.loc[0, "Side"] = "HOLD"
        with self.assertRaises(ValueError):
            validate_orders(orders)

    def test_missing_columns_rejected(self):
        with self.assertRaises(ValueError):
            validate_orders(pd.DataFrame({"Symbol":["BBCA.JK"]}))

if __name__ == "__main__":
    unittest.main()

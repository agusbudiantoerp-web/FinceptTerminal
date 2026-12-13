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

    def test_twap_vwap_and_pov_schedules_are_labeled_and_respect_lots(self):
        for algo in ['TWAP', 'VWAP', 'POV']:
            summary, schedule = build_execution_schedule(self.orders, slices=5, participation=0.10, algorithm=algo)
            self.assertEqual(summary.iloc[0]['Algorithm'], algo)
            self.assertTrue((schedule['Child Qty'] % 100 == 0).all())
            self.assertEqual(int(summary.iloc[0]['Scheduled Qty']), 1000)

    def test_custom_volume_profile_changes_vwap_slice_weights(self):
        _, schedule = build_execution_schedule(self.orders, slices=3, participation=0.50, algorithm='VWAP', volume_profile=[1, 3, 1])
        self.assertEqual(schedule.iloc[0]['Target Weight %'], 20.0)
        self.assertAlmostEqual(schedule.iloc[1]['Target Weight %'], 60.0)

    def test_invalid_volume_profile_rejected(self):
        with self.assertRaises(ValueError):
            build_execution_schedule(self.orders, slices=3, algorithm='VWAP', volume_profile=[1, -1, 2])

    def test_unknown_execution_algorithm_rejected(self):
        with self.assertRaises(ValueError):
            build_execution_schedule(self.orders, slices=3, algorithm='ICEBERG')

if __name__ == "__main__":
    unittest.main()


    def test_rejects_boolean_nonfinite_duplicate_and_overflowing_orders(self):
        for column, value in [("Quantity", True), ("Reference Price", float("inf")),
                              ("ADV", float("nan")), ("Volatility", float("inf")),
                              ("Lot Size", 1.5)]:
            orders = self.orders.copy()
            orders.loc[0, column] = value
            with self.assertRaises(ValueError):
                validate_orders(orders)
        duplicate = pd.concat([self.orders, self.orders[["ADV"]]], axis=1)
        with self.assertRaises(ValueError):
            validate_orders(duplicate)
        orders = self.orders.copy()
        orders.loc[0, "Quantity"] = 1e308
        orders.loc[0, "Reference Price"] = 1e308
        with self.assertRaises(ValueError):
            validate_orders(orders)

    def test_rejects_invalid_execution_assumptions(self):
        for kwargs in [{"slices": True}, {"slices": 101}, {"participation": float("nan")},
                       {"fee_bps": float("inf")}, {"impact_bps": -1}]:
            with self.assertRaises(ValueError):
                build_execution_schedule(self.orders, **kwargs)

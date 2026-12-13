import unittest
import numpy as np
import pandas as pd

from streamlit_app.portfolio_execution import (
    validate_orders, build_execution_schedule, _execution_weights,
)


class PortfolioExecutionTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame([{
            "Symbol": "BBCA.JK", "Side": "BUY", "Quantity": 1000,
            "Reference Price": 9000, "ADV": 1000000,
            "Volatility": 0.02, "Lot Size": 100,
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
            validate_orders(pd.DataFrame({"Symbol": ["BBCA.JK"]}))

    def test_twap_uses_equal_weights_and_fully_allocates_parent(self):
        weights = _execution_weights(5, "TWAP")
        np.testing.assert_allclose(weights, np.ones(5) / 5)
        summary, schedule = build_execution_schedule(self.orders, slices=5, participation=0.10, algorithm="TWAP")
        self.assertEqual(summary.iloc[0]["Algorithm"], "TWAP")
        self.assertEqual(int(summary.iloc[0]["Scheduled Qty"]), 1000)
        self.assertEqual(int(schedule["Child Qty"].sum()), 1000)

    def test_vwap_requires_and_uses_explicit_volume_profile(self):
        with self.assertRaisesRegex(ValueError, "requires an explicit"):
            build_execution_schedule(self.orders, slices=5, algorithm="VWAP")
        summary, schedule = build_execution_schedule(
            self.orders, slices=5, participation=0.10, algorithm="VWAP",
            volume_profile=[1, 1, 1, 1, 1],
        )
        self.assertEqual(summary.iloc[0]["Algorithm"], "VWAP")
        self.assertEqual(int(summary.iloc[0]["Scheduled Qty"]), 1000)
        self.assertTrue((schedule["Child Qty"] % 100 == 0).all())

    def test_custom_volume_profile_changes_vwap_slice_weights(self):
        _, schedule = build_execution_schedule(
            self.orders, slices=3, participation=0.50, algorithm="VWAP",
            volume_profile=[1, 3, 1],
        )
        self.assertAlmostEqual(schedule.iloc[0]["Target Weight %"], 20.0)
        self.assertAlmostEqual(schedule.iloc[1]["Target Weight %"], 60.0)

    def test_pov_uses_each_slice_volume_cap_and_reports_unfilled_quantity(self):
        orders = self.orders.copy()
        orders.loc[0, "Quantity"] = 150000
        summary, schedule = build_execution_schedule(
            orders, slices=5, participation=0.10, algorithm="POV",
            volume_profile=[1, 1, 1, 1, 1],
        )
        self.assertEqual(schedule["Child Qty"].tolist(), [20000] * 5)
        self.assertEqual(int(summary.iloc[0]["Scheduled Qty"]), 100000)
        self.assertEqual(int(summary.iloc[0]["Unscheduled Qty"]), 50000)
        self.assertTrue((schedule["Participation %"] <= 2.000001).all())

    def test_invalid_volume_profile_rejected(self):
        bad_profiles = ([1, -1, 2], [0, 0, 0], [1, 2], [1, float("inf"), 2])
        for profile in bad_profiles:
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                build_execution_schedule(self.orders, slices=3, algorithm="VWAP", volume_profile=profile)

    def test_unknown_execution_algorithm_rejected(self):
        with self.assertRaises(ValueError):
            build_execution_schedule(self.orders, slices=3, algorithm="ICEBERG")

    def test_rejects_boolean_nonfinite_duplicate_and_overflowing_orders(self):
        for column, value in [
            ("Quantity", True), ("Reference Price", float("inf")),
            ("ADV", float("nan")), ("Volatility", float("inf")), ("Lot Size", 1.5),
        ]:
            orders = self.orders.copy().astype({column: "object"})
            orders.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_orders(orders)
        duplicate = pd.concat([self.orders, self.orders[["ADV"]]], axis=1)
        with self.assertRaises(ValueError):
            validate_orders(duplicate)
        orders = self.orders.astype({"Quantity": "float64", "Reference Price": "float64"}).copy()
        orders.loc[0, "Quantity"] = 1e308
        orders.loc[0, "Reference Price"] = 1e308
        with self.assertRaises(ValueError):
            validate_orders(orders)

    def test_rejects_invalid_execution_assumptions(self):
        for kwargs in [
            {"slices": True}, {"slices": 101}, {"participation": float("nan")},
            {"fee_bps": float("inf")}, {"impact_bps": -1},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_execution_schedule(self.orders, **kwargs)

    def test_rejects_portfolio_level_notional_overflow(self):
        large = pd.DataFrame([
            {"Symbol": "AAA", "Side": "BUY", "Quantity": 1e308,
             "Reference Price": 1.0, "ADV": 1e308, "Lot Size": 1},
            {"Symbol": "BBB", "Side": "BUY", "Quantity": 1e308,
             "Reference Price": 1.0, "ADV": 1e308, "Lot Size": 1},
        ])
        with self.assertRaisesRegex(ValueError, "notional aggregation overflowed"):
            build_execution_schedule(large, slices=1, participation=0.1, algorithm="TWAP")


if __name__ == "__main__":
    unittest.main()

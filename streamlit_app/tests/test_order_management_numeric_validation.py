from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from order_management import create_order, transition_order, amend_order


class OrderManagementNumericValidationTests(unittest.TestCase):
    def test_create_rejects_nan_infinite_and_overflow_notional(self):
        for qty, price in [(float("nan"), 10), (10, float("inf")), (1e308, 1e308)]:
            with self.subTest(qty=qty, price=price), self.assertRaises(ValueError):
                create_order("AAA", "BUY", "MARKET", qty, price)

    def test_create_normalizes_side_type_and_time_in_force(self):
        order = create_order(" bbca.jk ", "buy", "market", 10, 100, tif="day")
        self.assertEqual(order["Symbol"], "BBCA.JK")
        self.assertEqual(order["Side"], "BUY")
        self.assertEqual(order["Order Type"], "MARKET")
        self.assertEqual(order["Time in Force"], "DAY")

    def test_fill_rejects_non_finite_values_without_mutating_input(self):
        order = create_order("AAA", "BUY", "MARKET", 10, 100)
        for qty, price in [(float("nan"), 100), (1, float("inf"))]:
            with self.subTest(qty=qty, price=price), self.assertRaises(ValueError):
                transition_order(order, "PARTIAL_FILL", qty, price)
        self.assertEqual(order["Filled Quantity"], 0.0)
        self.assertEqual(order["Status"], "PAPER NEW")

    def test_amend_rejects_non_finite_quantity_and_price(self):
        order = create_order("AAA", "BUY", "LIMIT", 10, 100, limit_price=99)
        for kwargs in ({"new_quantity": float("nan")}, {"new_limit_price": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                amend_order(order, **kwargs)

    def test_valid_partial_fill_remains_supported(self):
        order = create_order("AAA", "BUY", "MARKET", 10, 100)
        updated, event = transition_order(order, "PARTIAL_FILL", 4, 101)
        self.assertEqual(updated["Status"], "PAPER PARTIALLY FILLED")
        self.assertEqual(updated["Remaining Quantity"], 6)
        self.assertEqual(event["Action"], "PARTIAL_FILL")


    def test_create_rejects_boolean_order_inputs(self):
        with self.assertRaisesRegex(ValueError, "not boolean"):
            create_order("AAA", "BUY", "MARKET", True, 100)
        with self.assertRaisesRegex(ValueError, "not boolean"):
            create_order("AAA", "BUY", "LIMIT", 1, 100, limit_price=True)

    def test_fill_rejects_boolean_and_overflowed_cumulative_notional(self):
        order = create_order("AAA", "BUY", "MARKET", 10, 100)
        with self.assertRaisesRegex(ValueError, "not boolean"):
            transition_order(order, "PARTIAL_FILL", True, 100)
        large = create_order("AAA", "BUY", "MARKET", 1e308, 1e-308)
        with self.assertRaisesRegex(ValueError, "finite"):
            transition_order(large, "FILL", 1e308, 1e308)

    def test_amend_rejects_boolean_and_overflowed_notional(self):
        order = create_order("AAA", "BUY", "LIMIT", 10, 100, limit_price=99)
        with self.assertRaisesRegex(ValueError, "not boolean"):
            amend_order(order, new_quantity=True)
        large = create_order("AAA", "BUY", "MARKET", 1e308, 1e-308)
        with self.assertRaisesRegex(ValueError, "notional"):
            amend_order(large, new_quantity=1e308)


if __name__ == "__main__":
    unittest.main()

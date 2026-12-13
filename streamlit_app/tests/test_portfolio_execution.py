from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio_execution import _execution_weights, build_execution_schedule


def orders(quantity=1000):
    return pd.DataFrame([{
        "Symbol": "BBCA.JK", "Side": "BUY", "Quantity": quantity,
        "Reference Price": 9500.0, "ADV": 1_000_000.0,
        "Volatility": 0.02, "Lot Size": 100,
    }])


class PortfolioExecutionScheduleTests(unittest.TestCase):
    def test_twap_uses_equal_slice_weights(self):
        weights = _execution_weights(4, "TWAP")
        np.testing.assert_allclose(weights, [0.25, 0.25, 0.25, 0.25])

    def test_vwap_and_pov_require_explicit_volume_profile(self):
        for algorithm in ("VWAP", "POV"):
            with self.subTest(algorithm=algorithm), self.assertRaisesRegex(ValueError, "requires an explicit"):
                _execution_weights(4, algorithm)

    def test_volume_profile_is_normalized(self):
        weights = _execution_weights(4, "VWAP", [1, 2, 3, 4])
        np.testing.assert_allclose(weights, [0.1, 0.2, 0.3, 0.4])

    def test_rejects_invalid_volume_profile(self):
        invalid_profiles = ([1, 2], [1, -1, 2, 3], [0, 0, 0, 0],
                            [1, 2, float("inf"), 4], [1e308, 1e308, 1e308, 1e308])
        for profile in invalid_profiles:
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                _execution_weights(4, "VWAP", profile)

    def test_twap_schedule_reconciles_parent_and_child_quantities(self):
        summary, schedule = build_execution_schedule(orders(), slices=4, participation=0.1,
                                                      algorithm="TWAP")
        self.assertEqual(summary.loc[0, "Scheduled Qty"], 1000)
        self.assertEqual(summary.loc[0, "Unscheduled Qty"], 0)
        self.assertEqual(schedule["Child Qty"].sum(), 1000)
        self.assertTrue((schedule["Participation %"] <= 2.500001).all())

    def test_vwap_schedule_uses_supplied_volume_shares(self):
        summary, schedule = build_execution_schedule(orders(), slices=4, participation=0.1,
                                                      algorithm="VWAP", volume_profile=[1, 2, 3, 4])
        self.assertEqual(summary.loc[0, "Scheduled Qty"], 1000)
        self.assertAlmostEqual(schedule["Target Weight %"].sum(), 100.0)
        self.assertEqual(schedule.iloc[0]["Child Qty"], 100)
        self.assertEqual(schedule.iloc[1]["Child Qty"], 200)
        self.assertEqual(schedule.iloc[2]["Child Qty"], 300)
        self.assertEqual(schedule.iloc[3]["Child Qty"], 400)

    def test_pov_schedule_consumes_remaining_quantity_with_slice_caps(self):
        summary, schedule = build_execution_schedule(orders(quantity=100000), slices=4, participation=0.1,
                                                      algorithm="POV", volume_profile=[1, 2, 3, 4])
        self.assertEqual(schedule["Child Qty"].tolist(), [10000, 20000, 30000, 40000])
        self.assertEqual(summary.loc[0, "Scheduled Qty"], 100000)
        self.assertEqual(summary.loc[0, "Unscheduled Qty"], 0)
        self.assertTrue((schedule["Participation %"] <= 10.000001).all())

    def test_non_twap_schedule_without_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires an explicit"):
            build_execution_schedule(orders(), algorithm="VWAP")

    def test_rejects_boolean_numeric_order_fields(self):
        bad = orders().astype({"Quantity": "object"})
        bad.loc[0, "Quantity"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            build_execution_schedule(bad)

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

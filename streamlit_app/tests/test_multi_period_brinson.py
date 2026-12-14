import unittest

import numpy as np
import pandas as pd

from streamlit_app.multi_period_brinson import multi_period_brinson_fachler


class MultiPeriodBrinsonTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            ["2026-01-31", "Energy", .30, .08, .25, .05],
            ["2026-01-31", "Banks", .40, .03, .45, .04],
            ["2026-01-31", "Tech", .30, .10, .30, .09],
            ["2026-02-28", "Energy", .35, -.02, .25, -.01],
            ["2026-02-28", "Banks", .35, .05, .45, .03],
            ["2026-02-28", "Tech", .30, .06, .30, .08],
        ], columns=["Period", "Sector", "Portfolio Weight", "Portfolio Return",
                    "Benchmark Weight", "Benchmark Return"])

    def test_carino_linked_effects_reconcile_to_compounded_active_return(self):
        result = multi_period_brinson_fachler(self.frame)
        summary = result["summary"]
        self.assertAlmostEqual(summary["Linked Total Attribution"],
                               summary["Cumulative Active Return"], places=10)
        self.assertAlmostEqual(summary["Reconciliation Difference"], 0.0, places=10)
        self.assertEqual(summary["Periods"], 2)
        self.assertEqual(len(result["sector_effects"]), 6)

    def test_sector_linked_effects_reconcile_to_period_linked_effects(self):
        result = multi_period_brinson_fachler(self.frame)
        for component in ("Allocation Effect", "Selection Effect", "Interaction Effect"):
            self.assertAlmostEqual(
                result["sector_effects"][f"Linked {component}"].sum(),
                result["periods"][f"Linked {component}"].sum(), places=10)

    def test_rejects_period_weight_sum_break(self):
        broken = self.frame.copy()
        broken.loc[0, "Portfolio Weight"] = .25
        with self.assertRaisesRegex(ValueError, "Portfolio weights must sum"):
            multi_period_brinson_fachler(broken)

    def test_rejects_duplicate_period_sector(self):
        broken = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            multi_period_brinson_fachler(broken)

    def test_rejects_boolean_numeric_inputs(self):
        broken = self.frame.copy()
        broken["Portfolio Return"] = broken["Portfolio Return"].astype(object)
        broken.loc[0, "Portfolio Return"] = True
        with self.assertRaisesRegex(ValueError, "booleans"):
            multi_period_brinson_fachler(broken)

    def test_rejects_invalid_period(self):
        broken = self.frame.copy()
        broken.loc[0, "Period"] = "not-a-date"
        with self.assertRaisesRegex(ValueError, "valid dates"):
            multi_period_brinson_fachler(broken)


if __name__ == "__main__":
    unittest.main()

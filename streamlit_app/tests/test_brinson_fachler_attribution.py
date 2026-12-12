import unittest

import numpy as np
import pandas as pd

from streamlit_app.performance_attribution import calculate_brinson_fachler


class BrinsonFachlerTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "Sector": ["Technology", "Financials", "Energy"],
            "Portfolio Weight": [0.50, 0.30, 0.20],
            "Portfolio Return": [0.12, 0.06, -0.04],
            "Benchmark Weight": [0.40, 0.40, 0.20],
            "Benchmark Return": [0.10, 0.05, -0.02],
        })

    def test_effects_reconcile_to_active_return(self):
        detail, result = calculate_brinson_fachler(self.frame)
        self.assertAlmostEqual(result["total_attribution"], result["active_return"], places=10)
        self.assertAlmostEqual(
            result["allocation_effect"] + result["selection_effect"] + result["interaction_effect"],
            result["portfolio_return"] - result["benchmark_return"], places=10
        )
        self.assertEqual(len(detail), 3)

    def test_rejects_weights_not_summing_to_one(self):
        bad = self.frame.copy()
        bad.loc[0, "Portfolio Weight"] = 0.1
        with self.assertRaisesRegex(ValueError, "bobot portfolio harus berjumlah"):
            calculate_brinson_fachler(bad)

    def test_rejects_duplicate_sector_rows(self):
        bad = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "tepat satu kali"):
            calculate_brinson_fachler(bad)

    def test_rejects_nonfinite_inputs(self):
        bad = self.frame.copy()
        bad.loc[0, "Portfolio Return"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_brinson_fachler(bad)


if __name__ == "__main__":
    unittest.main()

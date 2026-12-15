from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from treasury_cash_forecast import reverse_stress_cash_forecast


class TreasuryReverseStressTests(unittest.TestCase):
    def setUp(self):
        self.balances = pd.DataFrame([{"Currency": "IDR", "Opening Balance": 100.0}])
        self.events = pd.DataFrame([
            {"Date": "2026-01-02", "Currency": "IDR", "Event Type": "OUTFLOW", "Description": "Payable", "Amount": 80.0},
            {"Date": "2026-01-02", "Currency": "IDR", "Event Type": "INFLOW", "Description": "Receivable", "Amount": 50.0},
        ])

    def test_solves_minimum_outflow_uplift_and_inflow_sensitivity(self):
        result = reverse_stress_cash_forecast(
            self.balances, self.events, "2026-01-01", 2,
            inflow_realization_levels=(1.0, 0.5), max_outflow_uplift=2.0, iterations=60,
        )
        full = result.loc[result["Inflow Realization %"].eq(100.0)].iloc[0]
        half = result.loc[result["Inflow Realization %"].eq(50.0)].iloc[0]
        self.assertEqual(full["Status"], "BREACH THRESHOLD FOUND")
        self.assertAlmostEqual(full["Minimum Outflow Uplift %"], 87.5, places=6)
        self.assertAlmostEqual(half["Minimum Outflow Uplift %"], 56.25, places=6)

    def test_reports_already_breached_and_unbreached_search_range(self):
        already = pd.DataFrame([{"Currency": "IDR", "Opening Balance": 5.0}])
        no_events = pd.DataFrame(columns=["Date", "Currency", "Event Type", "Description", "Amount"])
        event = pd.DataFrame([{"Date": "2026-01-02", "Currency": "IDR", "Event Type": "OUTFLOW", "Description": "Payable", "Amount": 10.0}])
        breached = reverse_stress_cash_forecast(already, event, "2026-01-01", 2, (1.0,), 1.0)
        self.assertEqual(breached.iloc[0]["Status"], "ALREADY IN DEFICIT")
        self.assertEqual(breached.iloc[0]["Minimum Outflow Uplift %"], 0.0)
        safe = reverse_stress_cash_forecast(self.balances, no_events, "2026-01-01", 2, (1.0,), 1.0)
        self.assertEqual(safe.iloc[0]["Status"], "NO BREACH WITHIN SEARCH RANGE")
        self.assertTrue(np.isnan(safe.iloc[0]["Minimum Outflow Uplift %"]))

    def test_rejects_invalid_scenario_levels_and_search_parameters(self):
        with self.assertRaisesRegex(ValueError, "unique values"):
            reverse_stress_cash_forecast(self.balances, self.events, "2026-01-01", 2, (1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "Iterations"):
            reverse_stress_cash_forecast(self.balances, self.events, "2026-01-01", 2, (1.0,), iterations=0)
        with self.assertRaisesRegex(ValueError, "Maximum outflow"):
            reverse_stress_cash_forecast(self.balances, self.events, "2026-01-01", 2, (1.0,), max_outflow_uplift=-1.0)


if __name__ == "__main__":
    unittest.main()

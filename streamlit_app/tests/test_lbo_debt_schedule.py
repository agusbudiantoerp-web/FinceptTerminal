import unittest
import numpy as np

from corporate_finance import simulate_lbo_debt_schedule


class LBODebtScheduleTests(unittest.TestCase):
    def test_debt_schedule_reconciles_cash_flow_and_paydown(self):
        frame, summary = simulate_lbo_debt_schedule(
            entry_ebitda=100, entry_multiple=8, entry_debt_pct=.6,
            ebitda_growth=.1, holding_years=3, exit_multiple=8,
            debt_interest_rate=.08, tax_rate=.25, da_pct_ebitda=.15,
            capex_pct_ebitda=.2, nwc_pct_incremental_ebitda=.05,
            mandatory_amortization_pct=.05, cash_sweep_pct=.75,
        )
        self.assertEqual(len(frame), 3)
        self.assertTrue((frame["Ending Debt"] >= 0).all())
        self.assertTrue((frame["Ending Debt"] <= frame["Beginning Debt"]).all())
        self.assertAlmostEqual(frame.iloc[0]["Total Debt Paydown"],
                               frame.iloc[0]["Mandatory Amortization"] + frame.iloc[0]["Cash Sweep"])
        self.assertAlmostEqual(summary["exit_debt"], frame.iloc[-1]["Ending Debt"])
        self.assertTrue(np.isfinite(summary["gross_irr"]))

    def test_full_cash_sweep_reduces_debt_at_least_as_fast_as_zero_sweep(self):
        args = dict(entry_ebitda=100, entry_multiple=8, entry_debt_pct=.6,
                    ebitda_growth=.1, holding_years=4, exit_multiple=8,
                    debt_interest_rate=.08, tax_rate=.25, da_pct_ebitda=.1,
                    capex_pct_ebitda=.1)
        _, zero = simulate_lbo_debt_schedule(**args, cash_sweep_pct=0)
        _, full = simulate_lbo_debt_schedule(**args, cash_sweep_pct=1)
        self.assertLessEqual(full["exit_debt"], zero["exit_debt"])

    def test_debt_never_becomes_negative_under_large_mandatory_amortization(self):
        frame, summary = simulate_lbo_debt_schedule(
            100, 8, .6, .1, 3, 8, .08, .25, .1, .1,
            mandatory_amortization_pct=1, cash_sweep_pct=1,
        )
        self.assertGreaterEqual(frame["Ending Debt"].min(), 0)
        self.assertAlmostEqual(summary["exit_debt"], 0)

    def test_rejects_invalid_assumptions(self):
        base = dict(entry_ebitda=100, entry_multiple=8, entry_debt_pct=.6,
                    ebitda_growth=.1, holding_years=3, exit_multiple=8,
                    debt_interest_rate=.08, tax_rate=.25, da_pct_ebitda=.1,
                    capex_pct_ebitda=.1)
        for patch in ({"entry_ebitda": float("nan")}, {"cash_sweep_pct": 1.1},
                      {"tax_rate": -0.1}, {"holding_years": 0},
                      {"entry_debt_pct": True}, {"exit_cash": -1}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                simulate_lbo_debt_schedule(**(base | patch))


if __name__ == "__main__":
    unittest.main()

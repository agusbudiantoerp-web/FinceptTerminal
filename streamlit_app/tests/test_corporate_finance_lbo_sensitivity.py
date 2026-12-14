import unittest

import numpy as np

from corporate_finance import build_lbo_sensitivity


class LBOSensitivityTests(unittest.TestCase):
    def test_returns_reconcile_across_growth_and_exit_multiple_scenarios(self):
        frame = build_lbo_sensitivity(
            entry_ebitda=100, entry_multiple=8, entry_debt_pct=.6,
            ebitda_growth_rates=[.05, .10], exit_multiples=[7, 8, 9],
            holding_years=5, cumulative_debt_paydown=100, exit_cash=25,
            entry_fees_pct=.02,
        )
        self.assertEqual(len(frame), 6)
        self.assertTrue((frame["Gross MOIC"] > 0).all())
        self.assertTrue(np.isfinite(frame["Gross IRR"]).all())
        self.assertAlmostEqual(frame.iloc[0]["Exit EBITDA"], 100 * 1.05**5)
        self.assertAlmostEqual(frame.iloc[0]["Sponsor Equity"], 100 * 8 * (.4 + .02))

    def test_higher_growth_and_exit_multiple_increase_returns(self):
        frame = build_lbo_sensitivity(100, 8, .6, [.05, .10], [7, 9], 5, 100, 25)
        low = frame[(frame["EBITDA Growth"] == .05) & (frame["Exit Multiple"] == 7)].iloc[0]
        high = frame[(frame["EBITDA Growth"] == .10) & (frame["Exit Multiple"] == 9)].iloc[0]
        self.assertGreater(high["Gross MOIC"], low["Gross MOIC"])
        self.assertGreater(high["Gross IRR"], low["Gross IRR"])

    def test_debt_paydown_cannot_make_exit_debt_negative(self):
        frame = build_lbo_sensitivity(100, 8, .6, [.05], [8], 5, 10000, 25)
        self.assertEqual(frame.iloc[0]["Exit Debt"], 0)

    def test_rejects_invalid_numeric_scenarios(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            build_lbo_sensitivity(float("nan"), 8, .6, [.05], [8], 5, 100, 25)
        with self.assertRaisesRegex(ValueError, "greater than -100%"):
            build_lbo_sensitivity(100, 8, .6, [-1], [8], 5, 100, 25)
        with self.assertRaisesRegex(ValueError, "positive"):
            build_lbo_sensitivity(100, 8, .6, [.05], [0], 5, 100, 25)

    def test_rejects_invalid_capital_structure_and_holding_period(self):
        with self.assertRaisesRegex(ValueError, "between 0% and 90%"):
            build_lbo_sensitivity(100, 8, .95, [.05], [8], 5, 100, 25)
        with self.assertRaisesRegex(ValueError, "integer from 1 to 10"):
            build_lbo_sensitivity(100, 8, .6, [.05], [8], 0, 100, 25)


if __name__ == "__main__":
    unittest.main()

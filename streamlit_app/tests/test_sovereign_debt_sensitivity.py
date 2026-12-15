import unittest

from streamlit_app.sovereign_risk_intelligence import build_sovereign_debt_sensitivity


class SovereignDebtSensitivityTests(unittest.TestCase):
    def test_cartesian_grid_has_expected_number_of_scenarios(self):
        result = build_sovereign_debt_sensitivity(
            60, 5, 5, 0, 5,
            growth_shocks_pp=(-1, 0),
            interest_shocks_pp=(0, 2),
            primary_balance_shocks_pp=(-1, 1),
        )
        self.assertEqual(len(result), 8)
        self.assertEqual(result["Horizon debt (% GDP)"].is_monotonic_increasing, True)

    def test_adverse_shocks_increase_horizon_debt(self):
        result = build_sovereign_debt_sensitivity(
            60, 5, 5, 0, 5,
            growth_shocks_pp=(-2, 0),
            interest_shocks_pp=(0, 2),
            primary_balance_shocks_pp=(-1, 0),
        )
        self.assertGreater(result["Horizon debt (% GDP)"].max(),
                           result["Horizon debt (% GDP)"].min())

    def test_sensitivity_rows_reconcile_to_initial_debt(self):
        result = build_sovereign_debt_sensitivity(
            60, 5, 5, 0, 3,
            growth_shocks_pp=(0,),
            interest_shocks_pp=(0,),
            primary_balance_shocks_pp=(0,),
        )
        self.assertAlmostEqual(
            result.iloc[0]["Debt change (pp GDP)"],
            result.iloc[0]["Horizon debt (% GDP)"] - 60,
        )

    def test_rejects_duplicate_empty_and_oversized_grids(self):
        base = dict(initial_debt_pct_gdp=60, nominal_gdp_growth_pct=5,
                    effective_interest_rate_pct=5, primary_balance_pct_gdp=0, years=5)
        for kwargs in (
            {"growth_shocks_pp": ()},
            {"interest_shocks_pp": (0, 0)},
            {"primary_balance_shocks_pp": (True,)},
            {"growth_shocks_pp": tuple(range(8))},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_sovereign_debt_sensitivity(**base, **kwargs)


if __name__ == "__main__":
    unittest.main()

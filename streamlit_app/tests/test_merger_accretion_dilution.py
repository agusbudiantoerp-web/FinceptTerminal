import unittest

from corporate_finance import calculate_merger_accretion_dilution


class MergerAccretionDilutionTests(unittest.TestCase):
    def test_cash_debt_stock_mix_and_eps_bridge(self):
        result = calculate_merger_accretion_dilution(
            acquirer_net_income=500, target_net_income=100,
            acquirer_shares=100, acquirer_share_price=50,
            purchase_price=900, stock_funding_pct=0.5, debt_funding_pct=0.3,
            debt_interest_rate=0.07, cash_yield=0.03, tax_rate=0.25,
            pretax_synergies=40, synergy_realization_pct=0.5,
            incremental_d_and_a=10, integration_costs=20,
        )
        self.assertAlmostEqual(result["stock_consideration"], 450)
        self.assertAlmostEqual(result["debt_funding"], 270)
        self.assertAlmostEqual(result["cash_funding"], 180)
        self.assertAlmostEqual(result["new_shares_issued"], 9)
        self.assertAlmostEqual(result["pro_forma_shares"], 109)
        self.assertLess(result["year_one_pro_forma_eps"], result["run_rate_pro_forma_eps"])

    def test_full_stock_funding_and_no_incremental_costs(self):
        result = calculate_merger_accretion_dilution(
            500, 100, 100, 50, 500, 1, 0, 0, 0, 0.25, 20, 1, 0, 0
        )
        self.assertEqual(result["debt_funding"], 0)
        self.assertEqual(result["cash_funding"], 0)
        self.assertAlmostEqual(result["run_rate_accretion_pct"], (615 / 110 / 5 - 1) * 100)

    def test_rejects_funding_above_purchase_price(self):
        with self.assertRaisesRegex(ValueError, "cannot exceed 100%"):
            calculate_merger_accretion_dilution(500, 100, 100, 50, 900, .7, .4, .07, .03, .25)

    def test_rejects_nonfinite_and_invalid_percentages(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_merger_accretion_dilution(500, 100, 100, 50, 900, .5, .3, .07, .03, .25, float("nan"))
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            calculate_merger_accretion_dilution(500, 100, 100, 50, 900, 1.2, 0, .07, .03, .25)

    def test_rejects_negative_transaction_costs(self):
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            calculate_merger_accretion_dilution(500, 100, 100, 50, 900, .5, .3, .07, .03, .25, integration_costs=-1)


if __name__ == "__main__":
    unittest.main()

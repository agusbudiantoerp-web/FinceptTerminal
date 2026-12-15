import unittest

import pandas as pd

from streamlit_app.counterparty_risk_intelligence import (
    calculate_netting_exposure,
    calculate_xva,
    wrong_way_risk_stress,
    summarize_counterparty_exposure,
    build_xva_stress_scenarios,
    evaluate_counterparty_concentration_limits,
    xva_sensitivity_analysis,
    summarize_wrong_way_stress_attribution,
    summarize_xva_term_structure,
)


class CounterpartyRiskTests(unittest.TestCase):
    def setUp(self):
        self.trades = pd.DataFrame([
            {"trade_id":"T1","counterparty":"CP1","netting_set":"N1","mtm":1000,
             "collateral_received":200,"collateral_posted":0,"threshold":100,
             "independent_amount":50,"minimum_transfer_amount":10,"pfe_addon":100},
            {"trade_id":"T2","counterparty":"CP1","netting_set":"N1","mtm":-300,
             "collateral_received":200,"collateral_posted":0,"threshold":100,
             "independent_amount":50,"minimum_transfer_amount":10,"pfe_addon":50},
        ])
        self.profile = pd.DataFrame([
            {"counterparty":"CP1","netting_set":"N1","year":1,"ee":1000,"ene":200,
             "discount_factor":0.95,"marginal_pd":0.02,"own_marginal_pd":0.01,"counterparty_lgd":0.6,
             "own_lgd":0.45,"funding_spread_bps":100},
            {"counterparty":"CP1","netting_set":"N1","year":2,"ee":800,"ene":300,
             "discount_factor":0.9,"marginal_pd":0.03,"own_marginal_pd":0.015,"counterparty_lgd":0.6,
             "own_lgd":0.45,"funding_spread_bps":110},
        ])

    def test_netting_applies_collateral_once_per_set(self):
        result = calculate_netting_exposure(self.trades, 2.0)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.current_exposure.iloc[0], 350.0)
        self.assertAlmostEqual(result.pfe_proxy.iloc[0], 650.0)

    def test_mta_zeroes_small_transfer_exposure(self):
        trades = self.trades.copy()
        trades["mtm"] = 50
        trades.loc[1, "mtm"] = 0
        trades["collateral_received"] = 0
        trades["threshold"] = 0
        trades["independent_amount"] = 0
        trades["minimum_transfer_amount"] = 100
        result = calculate_netting_exposure(trades)
        self.assertEqual(result.current_exposure.iloc[0], 0.0)

    def test_rejects_inconsistent_collateral_terms_in_netting_set(self):
        trades = self.trades.copy()
        trades.loc[1, "threshold"] = 200
        with self.assertRaisesRegex(ValueError, "consistent within netting set"):
            calculate_netting_exposure(trades)

    def test_rejects_duplicate_trade_ids(self):
        trades = self.trades.copy()
        trades.loc[1, "trade_id"] = "T1"
        with self.assertRaisesRegex(ValueError, "trade_id must be unique"):
            calculate_netting_exposure(trades)

    def test_xva_components_are_positive_for_positive_profiles(self):
        profile, summary = calculate_xva(self.profile)
        self.assertGreater(summary["CVA"], 0)
        self.assertGreater(summary["DVA"], 0)
        self.assertGreater(summary["FVA"], 0)
        expected_dva = float((profile.ene * profile.discount_factor * profile.own_marginal_pd * profile.own_lgd).sum())
        self.assertAlmostEqual(summary["DVA"], expected_dva)
        self.assertEqual(len(profile), 2)

    def test_rejects_invalid_xva_probability(self):
        profile = self.profile.copy()
        profile.loc[0, "marginal_pd"] = 1.2
        with self.assertRaisesRegex(ValueError, "marginal_pd"):
            calculate_xva(profile)

    def test_wrong_way_stress_increases_cva(self):
        result = wrong_way_risk_stress(self.profile, 1.5, 1.5, 0.05)
        self.assertTrue((result.stressed_cva >= result.base_cva).all())
        self.assertGreater(result.stressed_cva.sum(), result.base_cva.sum())

    def test_rejects_weakening_wrong_way_multiplier(self):
        with self.assertRaisesRegex(ValueError, "multipliers must be"):
            wrong_way_risk_stress(self.profile, 0.9, 1.0, 0.0)


    def test_rejects_boolean_numeric_inputs_and_duplicate_columns(self):
        trades = self.trades.copy()
        trades["mtm"] = trades["mtm"].astype(object)
        trades.loc[0, "mtm"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_netting_exposure(trades)
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_netting_exposure(self.trades, True)
        profile = self.profile.copy()
        profile["ee"] = profile["ee"].astype(object)
        profile.loc[0, "ee"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_xva(profile)
        with self.assertRaisesRegex(ValueError, "boolean"):
            wrong_way_risk_stress(self.profile, True, 1.0, 0.0)

        duplicate = pd.DataFrame(
            [["T1", "CP1", "N1", 1, 0, 0, 0, 0, 0, 0, 0]],
            columns=["trade_id", "counterparty", "netting_set", "mtm",
                     "collateral_received", "collateral_posted", "threshold",
                     "independent_amount", "minimum_transfer_amount", "pfe_addon", "pfe_addon"]
        )
        with self.assertRaisesRegex(ValueError, "unique columns"):
            calculate_netting_exposure(duplicate)


    def test_rejects_fractional_exposure_profile_year(self):
        profile = self.profile.copy()
        profile["year"] = profile["year"].astype(object)
        profile.loc[0, "year"] = 1.5
        with self.assertRaisesRegex(ValueError, "whole number"):
            calculate_xva(profile)



    def test_counterparty_summary_aggregates_netting_sets_and_shares(self):
        netting = calculate_netting_exposure(self.trades, 2.0)
        second = self.trades.iloc[[0]].copy()
        second["trade_id"] = "T3"
        second["counterparty"] = "CP2"
        second["netting_set"] = "N2"
        second["mtm"] = 500
        second["collateral_received"] = 0
        second["threshold"] = 0
        second["independent_amount"] = 0
        second["minimum_transfer_amount"] = 0
        netting2 = calculate_netting_exposure(second, 2.0)
        combined = pd.concat([netting, netting2], ignore_index=True)
        summary = summarize_counterparty_exposure(combined)
        self.assertEqual(summary.iloc[0]["counterparty"], "CP2")
        self.assertAlmostEqual(summary.current_exposure_share_pct.sum(), 100.0)
        self.assertAlmostEqual(summary.pfe_share_pct.sum(), 100.0)

    def test_counterparty_summary_rejects_duplicate_netting_set(self):
        netting = calculate_netting_exposure(self.trades, 2.0)
        duplicated = pd.concat([netting, netting], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            summarize_counterparty_exposure(duplicated)

    def test_xva_stress_ladder_is_ordered_and_monotonic(self):
        scenarios = build_xva_stress_scenarios(self.profile)
        self.assertEqual(scenarios.scenario.tolist(), [
            "Base", "Moderate wrong-way", "Severe wrong-way"
        ])
        self.assertTrue(scenarios.CVA.is_monotonic_increasing)
        self.assertAlmostEqual(float(scenarios.iloc[0]["change_vs_base"]), 0.0)

    def test_counterparty_summary_rejects_nonfinite_values(self):
        netting = calculate_netting_exposure(self.trades, 2.0)
        netting.loc[0, "pfe_proxy"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_counterparty_exposure(netting)

    def test_rejects_xva_and_netting_aggregation_overflow(self):
        profile = self.profile.copy()
        profile["ee"] = 1e308
        profile["marginal_pd"] = 1.0
        profile["counterparty_lgd"] = 1.0
        with self.assertRaisesRegex(ValueError, "overflowed"):
            calculate_xva(profile)
        trades = self.trades.copy()
        trades["mtm"] = 1e308
        with self.assertRaisesRegex(ValueError, "not finite"):
            calculate_netting_exposure(trades)


    def test_counterparty_concentration_limits_report_breaches_and_headroom(self):
        netting = calculate_netting_exposure(self.trades, 2.0)
        second = self.trades.iloc[[0]].copy()
        second["trade_id"] = "T3"
        second["counterparty"] = "CP2"
        second["netting_set"] = "N2"
        second["mtm"] = 500
        second["collateral_received"] = 0
        second["threshold"] = 0
        second["independent_amount"] = 0
        second["minimum_transfer_amount"] = 0
        combined = pd.concat([netting, calculate_netting_exposure(second, 2.0)], ignore_index=True)
        summary = summarize_counterparty_exposure(combined)
        report = evaluate_counterparty_concentration_limits(summary, {
            "current_exposure_share_pct": 40, "pfe_share_pct": 100
        })
        self.assertEqual(report.iloc[0]["Status"], "BREACH")
        self.assertLess(report.iloc[0]["Headroom (pp)"], 0)
        self.assertEqual(report.iloc[0]["Largest Counterparty"], "CP2")
        self.assertEqual(report.iloc[1]["Status"], "WITHIN LIMIT")

    def test_counterparty_concentration_limits_reject_invalid_values(self):
        netting = calculate_netting_exposure(self.trades, 2.0)
        summary = summarize_counterparty_exposure(netting)
        for invalid in (True, float("nan"), float("inf"), -1, 101, "bad"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    evaluate_counterparty_concentration_limits(
                        summary, {"pfe_share_pct": invalid}
                    )
        with self.assertRaisesRegex(ValueError, "Unknown"):
            evaluate_counterparty_concentration_limits(summary, {"other": 50})


    def test_xva_sensitivity_grid_reconciles_base_and_monotonic_one_factor_shocks(self):
        original = self.profile.copy(deep=True)
        result = xva_sensitivity_analysis(self.profile, multipliers=(0.5, 1.0, 1.5))
        _, base = calculate_xva(self.profile)
        base_rows = result[result["Multiplier"].eq(1.0)]
        self.assertEqual(len(base_rows), 7)
        for _, row in base_rows.iterrows():
            self.assertAlmostEqual(row["CVA"], base["CVA"])
            self.assertAlmostEqual(row["DVA"], base["DVA"])
            self.assertAlmostEqual(row["FVA"], base["FVA"])
        ee = result[result["Factor"].eq("EE")].sort_values("Multiplier")
        self.assertTrue(ee["CVA"].is_monotonic_increasing)
        self.assertTrue(ee["FVA"].is_monotonic_increasing)
        own_pd = result[result["Factor"].eq("Own PD")].sort_values("Multiplier")
        self.assertTrue(own_pd["DVA"].is_monotonic_increasing)
        pd.testing.assert_frame_equal(self.profile, original)

    def test_xva_sensitivity_rejects_invalid_shock_grids(self):
        for multipliers in ((), (1.0, 1.0), (0.0, 1.0), (True, 1.0), (float("inf"),), (11.0,)):
            with self.subTest(multipliers=multipliers):
                with self.assertRaises(ValueError):
                    xva_sensitivity_analysis(self.profile, multipliers=multipliers)


    def test_wrong_way_attribution_reconciles_by_counterparty_and_netting_set(self):
        profile = pd.concat([
            self.profile,
            self.profile.assign(counterparty="CP2", netting_set="N2",
                                ee=self.profile.ee * 2,
                                marginal_pd=self.profile.marginal_pd * 1.5),
        ], ignore_index=True)
        stress = wrong_way_risk_stress(profile, 1.5, 1.5, 0.05)
        attribution = summarize_wrong_way_stress_attribution(stress)
        self.assertEqual(len(attribution), 2)
        self.assertAlmostEqual(attribution.base_cva.sum(), stress.base_cva.sum())
        self.assertAlmostEqual(attribution.stressed_cva.sum(), stress.stressed_cva.sum())
        self.assertAlmostEqual(attribution.incremental_cva.sum(),
                               stress.stressed_cva.sum() - stress.base_cva.sum())
        self.assertAlmostEqual(attribution.incremental_cva_share_pct.sum(), 100.0)
        self.assertEqual(attribution.iloc[0].counterparty, "CP2")

    def test_wrong_way_attribution_rejects_duplicate_profile_keys_and_nonfinite(self):
        stress = wrong_way_risk_stress(self.profile)
        duplicate = pd.concat([stress, stress.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize_wrong_way_stress_attribution(duplicate)
        invalid = stress.copy()
        invalid.loc[0, "stressed_cva"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_wrong_way_stress_attribution(invalid)


    def test_cumulative_pd_conversion_produces_unconditional_and_conditional_pd(self):
        from streamlit_app.counterparty_risk_intelligence import convert_cumulative_pd_to_marginal
        curve = pd.DataFrame([
            {"counterparty":"CP1","netting_set":"N1","year":1,"cumulative_pd":0.10},
            {"counterparty":"CP1","netting_set":"N1","year":2,"cumulative_pd":0.19},
            {"counterparty":"CP1","netting_set":"N1","year":3,"cumulative_pd":0.28},
        ])
        result = convert_cumulative_pd_to_marginal(curve)
        self.assertAlmostEqual(result.marginal_pd.sum(), 0.28)
        self.assertAlmostEqual(result.iloc[0].marginal_pd, 0.10)
        self.assertAlmostEqual(result.iloc[1].marginal_pd, 0.09)
        self.assertAlmostEqual(result.iloc[1].conditional_forward_pd, 0.10)
        self.assertAlmostEqual(result.iloc[2].survival_start, 0.81)
        pd.testing.assert_frame_equal(curve, pd.DataFrame([
            {"counterparty":"CP1","netting_set":"N1","year":1,"cumulative_pd":0.10},
            {"counterparty":"CP1","netting_set":"N1","year":2,"cumulative_pd":0.19},
            {"counterparty":"CP1","netting_set":"N1","year":3,"cumulative_pd":0.28},
        ]))

    def test_cumulative_pd_conversion_groups_curves_independently(self):
        from streamlit_app.counterparty_risk_intelligence import convert_cumulative_pd_to_marginal
        curve = pd.DataFrame([
            {"counterparty":"CP1","netting_set":"N1","year":1,"cumulative_pd":0.10},
            {"counterparty":"CP2","netting_set":"N2","year":1,"cumulative_pd":0.20},
            {"counterparty":"CP1","netting_set":"N1","year":2,"cumulative_pd":0.25},
            {"counterparty":"CP2","netting_set":"N2","year":2,"cumulative_pd":0.30},
        ])
        result = convert_cumulative_pd_to_marginal(curve)
        self.assertAlmostEqual(result.loc[result.counterparty.eq("CP1"), "marginal_pd"].sum(), 0.25)
        self.assertAlmostEqual(result.loc[result.counterparty.eq("CP2"), "marginal_pd"].sum(), 0.30)
        self.assertAlmostEqual(result.loc[(result.counterparty.eq("CP2")) & (result.year.eq(2)), "conditional_forward_pd"].iloc[0], 0.125)

    def test_cumulative_pd_conversion_allows_total_default_only_at_last_horizon(self):
        from streamlit_app.counterparty_risk_intelligence import convert_cumulative_pd_to_marginal
        curve = pd.DataFrame([
            {"counterparty":"CP1","netting_set":"N1","year":1,"cumulative_pd":0.5},
            {"counterparty":"CP1","netting_set":"N1","year":2,"cumulative_pd":1.0},
        ])
        result = convert_cumulative_pd_to_marginal(curve)
        self.assertAlmostEqual(result.iloc[-1].conditional_forward_pd, 1.0)

    def test_cumulative_pd_conversion_rejects_nonmonotonic_and_duplicate_curves(self):
        from streamlit_app.counterparty_risk_intelligence import convert_cumulative_pd_to_marginal
        curve = pd.DataFrame([
            {"counterparty":"CP1","netting_set":"N1","year":1,"cumulative_pd":0.2},
            {"counterparty":"CP1","netting_set":"N1","year":2,"cumulative_pd":0.1},
        ])
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            convert_cumulative_pd_to_marginal(curve)
        duplicate = pd.concat([curve.iloc[[0]], curve.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            convert_cumulative_pd_to_marginal(duplicate)

    def test_cumulative_pd_conversion_rejects_invalid_numeric_values(self):
        from streamlit_app.counterparty_risk_intelligence import convert_cumulative_pd_to_marginal
        for value in (True, float("nan"), float("inf"), -0.01, 1.01):
            curve = pd.DataFrame([
                {"counterparty":"CP1","netting_set":"N1","year":1,"cumulative_pd":value},
            ])
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    convert_cumulative_pd_to_marginal(curve)


if __name__ == "__main__":
    unittest.main()


class XvaTermStructureTests(unittest.TestCase):
    def setUp(self):
        self.profile = pd.DataFrame([
            {"year": 1, "cva_contribution": 10.0, "dva_contribution": 2.0, "fva_contribution": 1.0},
            {"year": 1, "cva_contribution": 5.0, "dva_contribution": 1.0, "fva_contribution": 0.5},
            {"year": 3, "cva_contribution": 20.0, "dva_contribution": 4.0, "fva_contribution": 2.0},
        ])

    def test_aggregates_annual_and_cumulative_xva_without_filling_gaps(self):
        result = summarize_xva_term_structure(self.profile)
        self.assertEqual(result.Year.tolist(), [1, 3])
        self.assertEqual(result.Profile_Rows.tolist(), [2, 1])
        self.assertAlmostEqual(result.iloc[0].CVA, 15.0)
        self.assertAlmostEqual(result.iloc[1].CVA, 20.0)
        self.assertAlmostEqual(result.iloc[1].Cumulative_CVA, 35.0)
        self.assertAlmostEqual(result.iloc[1].Cumulative_Net_XVA, 31.5)
        self.assertAlmostEqual(result.CVA_Share_Pct.sum(), 100.0)

    def test_term_structure_rejects_empty_missing_duplicate_and_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            summarize_xva_term_structure(pd.DataFrame())
        with self.assertRaisesRegex(ValueError, "missing"):
            summarize_xva_term_structure(pd.DataFrame([{"year": 1}]))
        duplicate = self.profile.copy()
        duplicate.columns = ["year", "cva_contribution", "cva_contribution", "fva_contribution"]
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize_xva_term_structure(duplicate)
        for column, value in [("year", 1.5), ("cva_contribution", float("inf")),
                              ("dva_contribution", -1.0), ("fva_contribution", True)]:
            invalid = self.profile.copy()
            invalid[column] = invalid[column].astype(object)
            invalid.loc[0, column] = value
            with self.subTest(column=column, value=value):
                with self.assertRaises(ValueError):
                    summarize_xva_term_structure(invalid)

    def test_term_structure_rejects_aggregation_overflow(self):
        frame = pd.DataFrame([
            {"year": 1, "cva_contribution": 1e308, "dva_contribution": 0.0, "fva_contribution": 0.0},
            {"year": 1, "cva_contribution": 1e308, "dva_contribution": 0.0, "fva_contribution": 0.0},
        ])
        with self.assertRaisesRegex(ValueError, "overflowed|not finite"):
            summarize_xva_term_structure(frame)


class XvaCoverageReconciliationTests(unittest.TestCase):
    def test_reconciles_trade_inventory_to_xva_profile_and_flags_orphans(self):
        from streamlit_app.counterparty_risk_intelligence import reconcile_xva_profile_coverage
        net = pd.DataFrame([
            {"counterparty":"CP1","netting_set":"N1","trade_count":2,"current_exposure":100,"pfe_proxy":150},
            {"counterparty":"CP2","netting_set":"N2","trade_count":1,"current_exposure":50,"pfe_proxy":80},
        ])
        profile = pd.DataFrame([
            {"counterparty":"CP1","netting_set":"N1","year":1,"ee":90,"ene":20},
            {"counterparty":"CP1","netting_set":"N1","year":2,"ee":110,"ene":25},
            {"counterparty":"CP3","netting_set":"N3","year":1,"ee":30,"ene":5},
        ])
        result = reconcile_xva_profile_coverage(net, profile)
        status = dict(zip(result.Counterparty, result["Coverage Status"]))
        self.assertEqual(status, {"CP1":"MATCHED","CP2":"MISSING_XVA_PROFILE","CP3":"PROFILE_WITHOUT_TRADE"})
        matched = result[result.Counterparty.eq("CP1")].iloc[0]
        self.assertEqual(matched["Profile Periods"], 2)
        self.assertAlmostEqual(matched["Peak EE"], 110.0)

    def test_coverage_reconciliation_rejects_duplicate_keys_and_bad_horizons(self):
        from streamlit_app.counterparty_risk_intelligence import reconcile_xva_profile_coverage
        net = pd.DataFrame([{"counterparty":"CP1","netting_set":"N1","trade_count":1,
                             "current_exposure":10,"pfe_proxy":15}])
        profile = pd.DataFrame([{"counterparty":"CP1","netting_set":"N1","year":1,"ee":9,"ene":2}])
        with self.assertRaisesRegex(ValueError, "unique"):
            reconcile_xva_profile_coverage(net, pd.concat([profile, profile], ignore_index=True))
        bad = profile.copy()
        bad["year"] = 0
        with self.assertRaisesRegex(ValueError, "positive whole"):
            reconcile_xva_profile_coverage(net, bad)

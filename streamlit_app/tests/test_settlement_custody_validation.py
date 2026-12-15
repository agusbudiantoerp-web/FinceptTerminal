from __future__ import annotations

import unittest

import pandas as pd

from streamlit_app.settlement_custody import (
    reconcile_custody_positions,
    reconcile_settlements,
    build_settlement_obligation_aging,
    build_settlement_liquidity_exposure,
    analyze_counterparty_settlement_exposure,
    analyze_counterparty_credit_stress,
    analyze_counterparty_cva,
    analyze_counterparty_portfolio_risk,
    analyze_correlated_default_risk,
    analyze_credit_rating_migration,
    analyze_credit_portfolio_stress,
    analyze_sector_credit_contagion,
    analyze_credit_early_warning,
    analyze_institutional_credit_dashboard,
    analyze_wrong_way_risk,
)


class SettlementCustodyValidationTests(unittest.TestCase):
    def trade_frames(self):
        internal = pd.DataFrame([{
            "Trade Ref": "T-1", "Account": "A1", "Settle Date": "2026-12-15",
            "Symbol": "BBCA.JK", "Side": "BUY", "Quantity": 100,
            "Price": 1000, "Currency": "IDR", "Net Amount": 100000,
        }])
        custodian = internal.copy()
        custodian["Settlement Status"] = "SETTLED"
        return internal, custodian

    def test_matched_settlement_is_recognized(self):
        internal, custodian = self.trade_frames()
        result = reconcile_settlements(internal, custodian)
        self.assertEqual(result.iloc[0]["Reconciliation Status"], "MATCHED_SETTLED")

    def test_trade_reconciliation_rejects_blank_identity_and_invalid_side(self):
        internal, custodian = self.trade_frames()
        internal.loc[0, "Trade Ref"] = " "
        with self.assertRaisesRegex(ValueError, "identitas"):
            reconcile_settlements(internal, custodian)
        internal, custodian = self.trade_frames()
        custodian.loc[0, "Side"] = "HOLD"
        with self.assertRaisesRegex(ValueError, "BUY atau SELL"):
            reconcile_settlements(internal, custodian)

    def test_trade_reconciliation_rejects_nonpositive_amount_fields(self):
        internal, custodian = self.trade_frames()
        internal.loc[0, "Quantity"] = -1
        with self.assertRaisesRegex(ValueError, "Quantity harus positif"):
            reconcile_settlements(internal, custodian)
        internal, custodian = self.trade_frames()
        custodian.loc[0, "Net Amount"] = -1
        with self.assertRaisesRegex(ValueError, "Net Amount tidak boleh negatif"):
            reconcile_settlements(internal, custodian)

    def test_trade_reconciliation_rejects_infinite_tolerance(self):
        internal, custodian = self.trade_frames()
        with self.assertRaisesRegex(ValueError, "finite"):
            reconcile_settlements(internal, custodian, amount_tolerance=float("inf"))

    def test_position_reconciliation_rejects_overflowed_aggregation(self):
        base = pd.DataFrame([
            {"Account": "A1", "Custodian": "C1", "Symbol": "AAA",
             "Currency": "USD", "Quantity": 1e308, "Market Value": 1e308},
            {"Account": "A1", "Custodian": "C1", "Symbol": "AAA",
             "Currency": "USD", "Quantity": 1e308, "Market Value": 1e308},
        ])
        statement = pd.DataFrame([{
            "Account": "A1", "Custodian": "C1", "Symbol": "AAA",
            "Currency": "USD", "Quantity": 1, "Market Value": 1,
        }])
        with self.assertRaisesRegex(ValueError, "overflowed"):
            reconcile_custody_positions(base, statement)

    def test_position_reconciliation_rejects_negative_positions(self):
        internal = pd.DataFrame([{
            "Account": "A1", "Custodian": "C1", "Symbol": "AAA",
            "Currency": "USD", "Quantity": -1, "Market Value": 10,
        }])
        with self.assertRaisesRegex(ValueError, "Quantity harus positif"):
            reconcile_custody_positions(internal, internal.copy())


    def test_price_tolerance_is_configurable_in_basis_points(self):
        internal, custodian = self.trade_frames()
        custodian.loc[0, "Price"] = 1000.001
        result = reconcile_settlements(internal, custodian, price_tolerance_bps=0.02)
        self.assertEqual(result.iloc[0]["Reconciliation Status"], "MATCHED_SETTLED")
        self.assertAlmostEqual(result.iloc[0]["Price Difference (bps)"], 0.01, places=6)
        result = reconcile_settlements(internal, custodian, price_tolerance_bps=0.005)
        self.assertEqual(result.iloc[0]["Reconciliation Status"], "BREAK")
        self.assertIn("Price", result.iloc[0]["Exception"])

    def test_price_tolerance_rejects_negative_and_nonfinite_values(self):
        internal, custodian = self.trade_frames()
        for tolerance in [-0.01, float("inf"), float("nan"), True]:
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    reconcile_settlements(internal, custodian, price_tolerance_bps=tolerance)


    def test_settlement_aging_separates_overdue_today_and_future_by_currency(self):
        internal, custodian = self.trade_frames()
        internal = pd.concat([internal] * 3, ignore_index=True)
        internal["Trade Ref"] = ["OLD", "TODAY", "FUTURE"]
        internal["Settle Date"] = ["2026-12-10", "2026-12-15", "2026-12-17"]
        internal["Currency"] = ["IDR", "IDR", "USD"]
        custodian = internal.copy()
        custodian["Settlement Status"] = "PENDING"
        result = reconcile_settlements(internal, custodian)
        aging = build_settlement_obligation_aging(result, "2026-12-15")
        self.assertEqual(aging["unsettled_count"], 3)
        self.assertEqual(aging["overdue_count"], 1)
        self.assertEqual(aging["due_today_count"], 1)
        self.assertEqual(aging["future_due_count"], 1)
        self.assertEqual(set(aging["summary"]["Currency"]), {"IDR", "USD"})
        self.assertEqual(aging["obligations"].set_index("Trade Ref").loc["OLD", "Aging Bucket"], "3–5D OVERDUE")
        self.assertEqual(aging["obligations"].set_index("Trade Ref").loc["FUTURE", "Aging Bucket"], "DUE IN 1–2D")

    def test_settlement_aging_excludes_matched_and_rejects_invalid_amounts(self):
        internal, custodian = self.trade_frames()
        result = reconcile_settlements(internal, custodian)
        aging = build_settlement_obligation_aging(result, "2026-12-15")
        self.assertEqual(aging["unsettled_count"], 0)
        result.loc[0, "Internal Net Amount"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            build_settlement_obligation_aging(result, "2026-12-15")


    def test_settlement_liquidity_exposure_nets_only_within_account_date_currency(self):
        internal = pd.DataFrame([
            {"Trade Ref":"B1","Account":"A1","Settle Date":"2026-12-15","Symbol":"AAA","Side":"BUY","Quantity":10,"Price":100,"Currency":"IDR","Net Amount":1000},
            {"Trade Ref":"S1","Account":"A1","Settle Date":"2026-12-15","Symbol":"BBB","Side":"SELL","Quantity":5,"Price":100,"Currency":"IDR","Net Amount":700},
            {"Trade Ref":"B2","Account":"A2","Settle Date":"2026-12-15","Symbol":"CCC","Side":"BUY","Quantity":2,"Price":100,"Currency":"IDR","Net Amount":200},
            {"Trade Ref":"B3","Account":"A1","Settle Date":"2026-12-16","Symbol":"DDD","Side":"BUY","Quantity":1,"Price":100,"Currency":"USD","Net Amount":100},
        ])
        custodian = internal.copy()
        custodian["Settlement Status"] = "SETTLED"
        result = build_settlement_liquidity_exposure(internal, custodian)
        self.assertEqual(len(result["exposure"]), 3)
        a1 = result["exposure"].query("Account == 'A1' and Currency == 'IDR'").iloc[0]
        self.assertEqual(a1["Buy Funding"], 1000)
        self.assertEqual(a1["Sell Receipts"], 700)
        self.assertEqual(a1["Net Settlement Cash"], -300)
        self.assertEqual(a1["Gross-to-Net Funding Reduction"], 1400)
        self.assertEqual(set(result["currency_summary"]["Currency"]), {"IDR", "USD"})
        self.assertIn("not confirmation", result["netting_scope"])

    def test_settlement_liquidity_exposure_rejects_aggregation_overflow(self):
        internal = pd.DataFrame([
            {"Trade Ref":"B1","Account":"A1","Settle Date":"2026-12-15","Symbol":"AAA","Side":"BUY","Quantity":1,"Price":1,"Currency":"IDR","Net Amount":1e308},
            {"Trade Ref":"B2","Account":"A1","Settle Date":"2026-12-15","Symbol":"BBB","Side":"BUY","Quantity":1,"Price":1,"Currency":"IDR","Net Amount":1e308},
        ])
        custodian = internal.copy()
        custodian["Settlement Status"] = "SETTLED"
        with self.assertRaisesRegex(ValueError, "overflowed"):
            build_settlement_liquidity_exposure(internal, custodian)


    def test_counterparty_exposure_requires_explicit_identifier(self):
        internal, custodian = self.trade_frames()
        with self.assertRaisesRegex(ValueError, "explicit Counterparty"):
            analyze_counterparty_settlement_exposure(internal, custodian)
        internal["Counterparty"] = "CP-A"
        internal.loc[0, "Counterparty"] = " "
        with self.assertRaisesRegex(ValueError, "cannot be blank"):
            analyze_counterparty_settlement_exposure(internal, custodian)

    def test_counterparty_exposure_groups_by_counterparty_date_currency_and_unsettled_status(self):
        internal = pd.DataFrame([
            {"Trade Ref":"B1","Account":"A1","Counterparty":"BANK-A","Settle Date":"2026-12-15","Symbol":"AAA","Side":"BUY","Quantity":10,"Price":100,"Currency":"IDR","Net Amount":1000},
            {"Trade Ref":"S1","Account":"A1","Counterparty":"BANK-A","Settle Date":"2026-12-15","Symbol":"BBB","Side":"SELL","Quantity":5,"Price":100,"Currency":"IDR","Net Amount":700},
            {"Trade Ref":"B2","Account":"A2","Counterparty":"BANK-B","Settle Date":"2026-12-15","Symbol":"CCC","Side":"BUY","Quantity":2,"Price":100,"Currency":"IDR","Net Amount":200},
            {"Trade Ref":"B3","Account":"A1","Counterparty":"BANK-A","Settle Date":"2026-12-16","Symbol":"DDD","Side":"BUY","Quantity":1,"Price":100,"Currency":"USD","Net Amount":100},
        ])
        custodian = internal.copy()
        custodian["Settlement Status"] = ["SETTLED", "PENDING", "SETTLED", "SETTLED"]
        result = analyze_counterparty_settlement_exposure(internal, custodian)
        cp_a = result["by_counterparty"].query("Counterparty == 'BANK-A' and Currency == 'IDR'").iloc[0]
        self.assertEqual(cp_a["Unsettled Buy Funding"], 0)
        self.assertEqual(cp_a["Unsettled Sell Receipts"], 700)
        self.assertEqual(cp_a["Unsettled Net Cash"], 700)
        self.assertEqual(result["counterparty_count"], 2)
        self.assertEqual(result["unsettled_trade_count"], 1)
        self.assertEqual(set(result["by_counterparty"]["Currency"]), {"IDR", "USD"})
        self.assertEqual(result["by_settlement_date"].query("Counterparty == 'BANK-A' and Currency == 'IDR'").iloc[0]["Trade Count"], 2)

    def test_counterparty_exposure_rejects_duplicate_trade_reference_and_overflow(self):
        internal, custodian = self.trade_frames()
        internal["Counterparty"] = "BANK-A"
        internal = pd.concat([internal] * 2, ignore_index=True)
        custodian = pd.concat([custodian] * 2, ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Trade Ref must be unique"):
            analyze_counterparty_settlement_exposure(internal, custodian)
        internal, custodian = self.trade_frames()
        internal["Counterparty"] = "BANK-A"
        internal["Net Amount"] = 1e308
        internal = pd.concat([internal] * 2, ignore_index=True)
        internal["Trade Ref"] = ["B1", "B2"]
        custodian = internal.copy()
        custodian["Settlement Status"] = "SETTLED"
        with self.assertRaisesRegex(ValueError, "overflowed"):
            analyze_counterparty_settlement_exposure(internal, custodian)


    def test_counterparty_credit_limits_and_stress_scenarios(self):
        exposure = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","Unsettled Net Cash":800.0,
             "Unsettled Buy Funding":1000.0,"Unsettled Sell Receipts":200.0},
            {"Counterparty":"BANK-B","Currency":"USD","Unsettled Net Cash":400.0,
             "Unsettled Buy Funding":500.0,"Unsettled Sell Receipts":100.0},
        ])
        limits = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","Credit Limit":900.0},
            {"Counterparty":"BANK-B","Currency":"USD","Credit Limit":1000.0},
        ])
        result = analyze_counterparty_credit_stress(exposure, limits, 20, 10, 3)
        a = result["detail"].query("Counterparty == 'BANK-A'").iloc[0]
        self.assertEqual(a["Limit Status"], "STRESS_BREACH")
        self.assertAlmostEqual(a["Credit Limit Utilization %"], 800/900*100)
        self.assertAlmostEqual(a["Stressed Limit Utilization %"], 800*1.2/900*100)
        self.assertEqual(a["Stressed Gross Funding Requirement"], 1100)
        self.assertEqual(a["Delayed Sell Receipts at Risk"], 200)
        self.assertEqual(a["Settlement Delay Days"], 3)
        self.assertEqual(result["stress_breaches"], 1)
        self.assertEqual(result["base_breaches"], 0)

    def test_counterparty_credit_stress_flags_missing_limits_and_separates_currency(self):
        exposure = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","Unsettled Net Cash":100,
             "Unsettled Buy Funding":100,"Unsettled Sell Receipts":0},
            {"Counterparty":"BANK-A","Currency":"USD","Unsettled Net Cash":100,
             "Unsettled Buy Funding":100,"Unsettled Sell Receipts":0},
        ])
        limits = pd.DataFrame([{"Counterparty":"BANK-A","Currency":"IDR","Credit Limit":200}])
        result = analyze_counterparty_credit_stress(exposure, limits)
        self.assertEqual(result["missing_limits"], 1)
        self.assertEqual(set(result["stressed_funding_total_by_currency"]["Currency"]), {"IDR","USD"})
        self.assertIn("NO_LIMIT_CONFIGURED", set(result["detail"]["Limit Status"]))

    def test_counterparty_credit_stress_rejects_bad_limits_and_assumptions(self):
        exposure = pd.DataFrame([{"Counterparty":"BANK-A","Currency":"IDR","Unsettled Net Cash":100,
            "Unsettled Buy Funding":100,"Unsettled Sell Receipts":0}])
        good = pd.DataFrame([{"Counterparty":"BANK-A","Currency":"IDR","Credit Limit":200}])
        bad = good.copy(); bad.loc[0,"Credit Limit"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            analyze_counterparty_credit_stress(exposure,bad)
        with self.assertRaisesRegex(ValueError, "between 0 and 1000"):
            analyze_counterparty_credit_stress(exposure,good,credit_stress_pct=float("inf"))
        with self.assertRaisesRegex(ValueError, "integer"):
            analyze_counterparty_credit_stress(exposure,good,delay_days=1.5)
        duplicate = pd.concat([good,good],ignore_index=True)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            analyze_counterparty_credit_stress(exposure,duplicate)


    def test_counterparty_cva_expected_loss_discounting_and_currency_summary(self):
        data = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","EAD":1000,"PD (%)":2,"LGD (%)":40,"Maturity (Years)":1,"Discount Rate (%)":5},
            {"Counterparty":"BANK-B","Currency":"USD","EAD":2000,"PD (%)":1,"LGD (%)":50,"Maturity (Years)":2,"Discount Rate (%)":0},
        ])
        result = analyze_counterparty_cva(data)
        a = result["detail"].query("Counterparty == 'BANK-A'").iloc[0]
        self.assertAlmostEqual(a["Expected Loss"], 8.0)
        self.assertAlmostEqual(a["CVA Proxy"], 8.0/1.05)
        self.assertAlmostEqual(result["total_expected_loss"], 18.0)
        self.assertAlmostEqual(result["total_cva_proxy"], 8.0/1.05+10.0)
        self.assertEqual(set(result["currency_summary"]["Currency"]), {"IDR","USD"})

    def test_counterparty_cva_rejects_invalid_pd_lgd_identity_and_duplicates(self):
        data = pd.DataFrame([{"Counterparty":"BANK-A","Currency":"IDR","EAD":100,"PD (%)":101,"LGD (%)":40,"Maturity (Years)":1,"Discount Rate (%)":5}])
        with self.assertRaisesRegex(ValueError, "PD and LGD"):
            analyze_counterparty_cva(data)
        data.loc[0,"PD (%)"] = 1
        data.loc[0,"Counterparty"] = " "
        with self.assertRaisesRegex(ValueError, "cannot be blank"):
            analyze_counterparty_cva(data)
        data.loc[0,"Counterparty"] = "BANK-A"
        with self.assertRaisesRegex(ValueError, "must be unique"):
            analyze_counterparty_cva(pd.concat([data,data],ignore_index=True))

    def test_counterparty_cva_rejects_overflow(self):
        data = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","EAD":1e308,"PD (%)":100,"LGD (%)":100,"Maturity (Years)":1,"Discount Rate (%)":0},
            {"Counterparty":"BANK-B","Currency":"IDR","EAD":1e308,"PD (%)":100,"LGD (%)":100,"Maturity (Years)":1,"Discount Rate (%)":0},
        ])
        with self.assertRaisesRegex(ValueError, "overflowed"):
            analyze_counterparty_cva(data)


    def test_counterparty_portfolio_concentration_and_simulation_are_reproducible(self):
        data = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","EAD":800,"PD (%)":20,"LGD (%)":50,"Maturity (Years)":1,"Discount Rate (%)":5},
            {"Counterparty":"BANK-B","Currency":"IDR","EAD":200,"PD (%)":10,"LGD (%)":40,"Maturity (Years)":1,"Discount Rate (%)":5},
            {"Counterparty":"BANK-C","Currency":"USD","EAD":500,"PD (%)":5,"LGD (%)":30,"Maturity (Years)":1,"Discount Rate (%)":5},
        ])
        a = analyze_counterparty_portfolio_risk(data, simulations=2000, seed=7)
        b = analyze_counterparty_portfolio_risk(data, simulations=2000, seed=7)
        idr = a["concentration"].query("Currency == 'IDR'").iloc[0]
        self.assertAlmostEqual(idr["HHI"], 6800.0)
        self.assertAlmostEqual(idr["Largest Counterparty Share %"], 80.0)
        self.assertEqual(a["simulation"], b["simulation"])
        self.assertGreaterEqual(a["simulation"]["expected_shortfall"], a["simulation"]["var"])

    def test_counterparty_portfolio_rejects_invalid_simulation_controls(self):
        data = pd.DataFrame([{"Counterparty":"BANK-A","Currency":"IDR","EAD":100,"PD (%)":2,"LGD (%)":40,"Maturity (Years)":1,"Discount Rate (%)":5}])
        with self.assertRaisesRegex(ValueError, "between 100"):
            analyze_counterparty_portfolio_risk(data, simulations=10)
        with self.assertRaisesRegex(ValueError, "Seed"):
            analyze_counterparty_portfolio_risk(data, seed=-1)

    def test_wrong_way_risk_detects_exposure_rising_with_adverse_factor_moves(self):
        data = pd.DataFrame([
            {"Date":f"2026-01-{i:02d}","Counterparty":"BANK-A","Currency":"USD","Exposure":100+i*10,
             "Market Factor":"EQUITY","Factor Return":-i/100}
            for i in range(1, 8)
        ])
        result = analyze_wrong_way_risk(data)
        row = result["detail"].iloc[0]
        self.assertEqual(row["Diagnostic"], "POTENTIAL_WRONG_WAY")
        self.assertAlmostEqual(row["Pearson Exposure vs Adverse Move"], 1.0)
        self.assertEqual(result["potential_wrong_way_count"], 1)

    def test_wrong_way_risk_flags_insufficient_history_and_rejects_duplicate_dates(self):
        data = pd.DataFrame([
            {"Date":f"2026-01-0{i}","Counterparty":"BANK-A","Currency":"USD","Exposure":100+i,
             "Market Factor":"RATES","Factor Return":i/100}
            for i in range(1, 5)
        ])
        self.assertEqual(analyze_wrong_way_risk(data)["detail"].iloc[0]["Diagnostic"], "INSUFFICIENT_HISTORY")
        with self.assertRaisesRegex(ValueError, "must be unique"):
            analyze_wrong_way_risk(pd.concat([data, data.iloc[[0]]], ignore_index=True))


    def test_gaussian_copula_default_simulation_is_reproducible_and_currency_separated(self):
        data = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","EAD":800,"PD (%)":20,"LGD (%)":50,"Maturity (Years)":1,"Discount Rate (%)":5},
            {"Counterparty":"BANK-B","Currency":"IDR","EAD":200,"PD (%)":10,"LGD (%)":40,"Maturity (Years)":1,"Discount Rate (%)":5},
            {"Counterparty":"BANK-C","Currency":"USD","EAD":500,"PD (%)":5,"LGD (%)":30,"Maturity (Years)":1,"Discount Rate (%)":5},
        ])
        a = analyze_correlated_default_risk(data, simulations=5000, seed=19, asset_correlation=0.25, lgd_addon_pct=10)
        b = analyze_correlated_default_risk(data, simulations=5000, seed=19, asset_correlation=0.25, lgd_addon_pct=10)
        self.assertEqual(a["summary"].to_dict("records"), b["summary"].to_dict("records"))
        self.assertEqual(set(a["summary"]["Currency"]), {"IDR", "USD"})
        self.assertIn("IDR Simulated Loss", a["loss_distribution"])
        self.assertIn("USD Simulated Loss", a["loss_distribution"])
        self.assertTrue((a["summary"]["Expected Shortfall"] >= a["summary"]["VaR"]).all())
        self.assertEqual(a["controls"]["lgd_addon_pct"], 10.0)

    def test_gaussian_copula_rejects_invalid_correlation_and_recovery_stress(self):
        data = pd.DataFrame([{"Counterparty":"BANK-A","Currency":"IDR","EAD":100,"PD (%)":2,"LGD (%)":40,"Maturity (Years)":1,"Discount Rate (%)":5}])
        for rho in [-0.1, 1.0, float("inf"), True]:
            with self.subTest(rho=rho):
                with self.assertRaisesRegex(ValueError, "Asset correlation"):
                    analyze_correlated_default_risk(data, asset_correlation=rho)
        with self.assertRaisesRegex(ValueError, "LGD add-on"):
            analyze_correlated_default_risk(data, lgd_addon_pct=101)
        with self.assertRaisesRegex(ValueError, "Systemic stress Z"):
            analyze_correlated_default_risk(data, systemic_stress_z=-6)

    def test_gaussian_copula_systemic_stress_increases_expected_loss_with_negative_factor(self):
        data = pd.DataFrame([
            {"Counterparty":f"BANK-{i}","Currency":"IDR","EAD":1000,"PD (%)":5,"LGD (%)":50,"Maturity (Years)":1,"Discount Rate (%)":5}
            for i in range(8)
        ])
        result = analyze_correlated_default_risk(data, simulations=30000, seed=8, asset_correlation=0.35, systemic_stress_z=-2)
        row = result["summary"].iloc[0]
        self.assertGreater(row["Systemic Stress Expected Loss"], row["Expected Loss"])
        self.assertGreaterEqual(row["Probability Multiple Defaults %"], 0)


    def test_credit_rating_transition_matrix_and_portfolio_expected_loss(self):
        transitions = pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":90},
            {"From Rating":"AAA","To Rating":"AA","Count":8},
            {"From Rating":"AAA","To Rating":"D","Count":2},
            {"From Rating":"AA","To Rating":"AAA","Count":10},
            {"From Rating":"AA","To Rating":"AA","Count":80},
            {"From Rating":"AA","To Rating":"BBB","Count":8},
            {"From Rating":"AA","To Rating":"D","Count":2},
            {"From Rating":"BBB","To Rating":"BBB","Count":95},
            {"From Rating":"BBB","To Rating":"D","Count":5},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        portfolio = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","Current Rating":"AAA","EAD":1000,"LGD (%)":40},
            {"Counterparty":"BANK-B","Currency":"IDR","Current Rating":"AA","EAD":500,"LGD (%)":50},
        ])
        result = analyze_credit_rating_migration(transitions, portfolio, rating_order=("AAA","AA","BBB","D"))
        aaa = result["rating_metrics"].loc[result["rating_metrics"]["Current Rating"].eq("AAA")].iloc[0]
        self.assertAlmostEqual(aaa["Downgrade Probability %"], 10.0)
        self.assertAlmostEqual(aaa["Default Transition Probability %"], 2.0)
        self.assertAlmostEqual(result["portfolio_summary"].iloc[0]["Expected Default Loss"], 13.0)
        self.assertAlmostEqual(result["transition_matrix"].loc["AAA"].sum(), 1.0)

    def test_credit_rating_migration_rejects_missing_source_rows_and_invalid_counts(self):
        transitions = pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":10},
            {"From Rating":"AAA","To Rating":"D","Count":1},
        ])
        with self.assertRaisesRegex(ValueError, "positive observed transitions"):
            analyze_credit_rating_migration(transitions, rating_order=("AAA","AA","D"))
        bad = transitions.copy()
        bad.loc[0,"Count"] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            analyze_credit_rating_migration(bad, rating_order=("AAA","D"))


    def test_credit_portfolio_stress_and_economic_capital_proxy(self):
        transitions = pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":90},
            {"From Rating":"AAA","To Rating":"D","Count":10},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        matrix = analyze_credit_rating_migration(transitions, rating_order=("AAA","D"))["transition_matrix"]
        portfolio = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","Current Rating":"AAA","EAD":1000,"LGD (%)":40},
            {"Counterparty":"BANK-B","Currency":"IDR","Current Rating":"AAA","EAD":500,"LGD (%)":50},
        ])
        result = analyze_credit_portfolio_stress(portfolio,matrix,default_stress_multiplier=2,lgd_addon_pct=10)
        row=result["summary"].iloc[0]
        self.assertGreater(row["Stressed Expected Loss"],row["Base Expected Loss"])
        self.assertGreater(row["Incremental Stress Loss"],0)
        self.assertGreater(row["Independent Credit Risk Capital Proxy"],0)

    def test_credit_portfolio_stress_rejects_duplicate_obligor_and_invalid_shocks(self):
        transitions = pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":90},
            {"From Rating":"AAA","To Rating":"D","Count":10},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        matrix = analyze_credit_rating_migration(transitions, rating_order=("AAA","D"))["transition_matrix"]
        portfolio = pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","Current Rating":"AAA","EAD":100,"LGD (%)":40},
            {"Counterparty":"BANK-A","Currency":"IDR","Current Rating":"AAA","EAD":100,"LGD (%)":40},
        ])
        with self.assertRaisesRegex(ValueError,"unique"):
            analyze_credit_portfolio_stress(portfolio,matrix)
        portfolio=portfolio.iloc[:1]
        with self.assertRaisesRegex(ValueError,"between 1 and 20"):
            analyze_credit_portfolio_stress(portfolio,matrix,default_stress_multiplier=0.5)


    def test_sector_credit_stress_and_contagion_concentration(self):
        transitions=pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":90},
            {"From Rating":"AAA","To Rating":"D","Count":10},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        matrix=analyze_credit_rating_migration(transitions,rating_order=("AAA","D"))["transition_matrix"]
        portfolio=pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Current Rating":"AAA","EAD":1000,"LGD (%)":40},
            {"Counterparty":"BANK-B","Currency":"IDR","Sector":"ENERGY","Current Rating":"AAA","EAD":500,"LGD (%)":50},
        ])
        links=pd.DataFrame([{"Source Sector":"MINING","Affected Sector":"ENERGY","PD Uplift (pp)":15}])
        result=analyze_sector_credit_contagion(portfolio,matrix,sector_shock_pp=5,spillovers=links)
        energy=result["sector_summary"].loc[result["sector_summary"]["Sector"].eq("ENERGY")].iloc[0]
        self.assertAlmostEqual(energy["Contagion Uplift (pp)"],15.0)
        self.assertGreater(energy["Stressed Expected Loss"],energy["Base Expected Loss"])
        self.assertGreater(result["concentration"].iloc[0]["Sector HHI"],0)

    def test_sector_credit_stress_rejects_invalid_spillover(self):
        transitions=pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":90},
            {"From Rating":"AAA","To Rating":"D","Count":10},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        matrix=analyze_credit_rating_migration(transitions,rating_order=("AAA","D"))["transition_matrix"]
        portfolio=pd.DataFrame([{"Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Current Rating":"AAA","EAD":100,"LGD (%)":40}])
        links=pd.DataFrame([{"Source Sector":"MINING","Affected Sector":"ENERGY","PD Uplift (pp)":-1}])
        with self.assertRaisesRegex(ValueError,"non-negative"):
            analyze_sector_credit_contagion(portfolio,matrix,spillovers=links)


    def test_credit_early_warning_detects_downgrade_pd_jump_and_sector_breach(self):
        transitions=pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":98},
            {"From Rating":"AAA","To Rating":"D","Count":2},
            {"From Rating":"BBB","To Rating":"BBB","Count":90},
            {"From Rating":"BBB","To Rating":"D","Count":10},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        matrix=analyze_credit_rating_migration(transitions,rating_order=("AAA","BBB","D"))["transition_matrix"]
        history=pd.DataFrame([
            {"Snapshot Date":"2026-11-30","Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Rating":"AAA","EAD":100},
            {"Snapshot Date":"2026-11-30","Counterparty":"BANK-B","Currency":"IDR","Sector":"ENERGY","Rating":"AAA","EAD":50},
            {"Snapshot Date":"2026-12-15","Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Rating":"BBB","EAD":120},
            {"Snapshot Date":"2026-12-15","Counterparty":"BANK-B","Currency":"IDR","Sector":"ENERGY","Rating":"AAA","EAD":50},
        ])
        result=analyze_credit_early_warning(history,matrix,pd_increase_threshold_pp=1,sector_limit_pct=40)
        bank=result["watchlist"].loc[result["watchlist"]["Counterparty"].eq("BANK-A")].iloc[0]
        self.assertTrue(bank["Rating Downgrade"])
        self.assertIn("PD_INCREASE",bank["Alert Reasons"])
        self.assertTrue(result["sector_limits"]["Limit Status"].eq("LIMIT_BREACH").any())

    def test_credit_early_warning_requires_two_snapshots_and_unique_keys(self):
        transitions=pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":99},
            {"From Rating":"AAA","To Rating":"D","Count":1},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        matrix=analyze_credit_rating_migration(transitions,rating_order=("AAA","D"))["transition_matrix"]
        history=pd.DataFrame([{"Snapshot Date":"2026-12-15","Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Rating":"AAA","EAD":100}])
        with self.assertRaisesRegex(ValueError,"two distinct"):
            analyze_credit_early_warning(history,matrix)


    def test_institutional_credit_dashboard_consolidates_currency_metrics(self):
        transitions=pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":98},
            {"From Rating":"AAA","To Rating":"D","Count":2},
            {"From Rating":"BBB","To Rating":"BBB","Count":90},
            {"From Rating":"BBB","To Rating":"D","Count":10},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        matrix=analyze_credit_rating_migration(transitions,rating_order=("AAA","BBB","D"))["transition_matrix"]
        portfolio=pd.DataFrame([
            {"Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Current Rating":"BBB","EAD":1000,"LGD (%)":40},
            {"Counterparty":"BANK-B","Currency":"IDR","Sector":"ENERGY","Current Rating":"AAA","EAD":500,"LGD (%)":50},
        ])
        result=analyze_institutional_credit_dashboard(portfolio,matrix,sector_shock_pp=2,default_stress_multiplier=2)
        row=result["currency_dashboard"].loc[result["currency_dashboard"]["Currency"].eq("IDR")].iloc[0]
        self.assertAlmostEqual(row["Total EAD"],1500)
        self.assertAlmostEqual(row["Counterparty HHI"],(1000/1500)**2*10000+(500/1500)**2*10000)
        self.assertIn("Sector HHI",result["currency_dashboard"].columns)
        self.assertEqual(len(result["counterparty_concentration"]),2)

    def test_institutional_credit_dashboard_optional_watchlist(self):
        transitions=pd.DataFrame([
            {"From Rating":"AAA","To Rating":"AAA","Count":99},
            {"From Rating":"AAA","To Rating":"D","Count":1},
            {"From Rating":"D","To Rating":"D","Count":100},
        ])
        matrix=analyze_credit_rating_migration(transitions,rating_order=("AAA","D"))["transition_matrix"]
        portfolio=pd.DataFrame([{"Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Current Rating":"AAA","EAD":100,"LGD (%)":40}])
        history=pd.DataFrame([
            {"Snapshot Date":"2026-11-30","Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Rating":"AAA","EAD":100},
            {"Snapshot Date":"2026-12-15","Counterparty":"BANK-A","Currency":"IDR","Sector":"MINING","Rating":"AAA","EAD":110},
        ])
        result=analyze_institutional_credit_dashboard(portfolio,matrix,history=history)
        self.assertIsNotNone(result["early_warning"])
        self.assertEqual(len(result["early_warning"]["watchlist"]),1)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd

from streamlit_app.portfolio_concentration import calculate_concentration, calculate_concentration_history, normalize_holdings


class PortfolioConcentrationTests(unittest.TestCase):
    def setUp(self):
        self.holdings = pd.DataFrame({
            "Date": ["2026-01-01"] * 4 + ["2026-01-02"] * 4,
            "Symbol": ["AAA", "BBB", "CCC", "DDD"] * 2,
            "Market Value": [40, 30, 20, 10, 50, 25, 15, 10],
            "Sector": ["Tech", "Finance", "Tech", "Energy"] * 2,
            "Industry": ["Software", "Bank", "Hardware", "Oil"] * 2,
            "Issuer": ["A Corp", "B Corp", "C Corp", "D Corp"] * 2,
        })

    def test_latest_snapshot_and_concentration_metrics(self):
        result = calculate_concentration(self.holdings)
        self.assertEqual(result["holdings_count"], 4)
        self.assertAlmostEqual(result["total_market_value"], 100.0)
        self.assertAlmostEqual(result["hhi"], 3450.0)
        self.assertAlmostEqual(result["effective_holdings"], 1 / 0.345)
        self.assertAlmostEqual(result["top5_weight"], 1.0)
        self.assertAlmostEqual(float(result["sector"]["Weight"].sum()), 1.0)

    def test_rejects_mixed_currency_snapshot_instead_of_summing_incompatible_values(self):
        mixed = self.holdings.copy()
        mixed["Currency"] = ["IDR", "USD", "IDR", "USD"] * 2
        with self.assertRaisesRegex(ValueError, "beberapa mata uang"):
            calculate_concentration(mixed)

    def test_returns_single_snapshot_currency(self):
        single = self.holdings.copy()
        single["Currency"] = "IDR"
        result = calculate_concentration(single)
        self.assertEqual(result["currency"], "IDR")

    def test_rejects_duplicate_symbol_on_same_date(self):
        duplicate = pd.concat([self.holdings, self.holdings.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplikasi Symbol"):
            normalize_holdings(duplicate)

    def test_rejects_nonfinite_or_nonpositive_market_values(self):
        bad = self.holdings.copy()
        bad["Market Value"] = bad["Market Value"].astype(object)
        bad.loc[0, "Market Value"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_holdings(bad)
        bad.loc[0, "Market Value"] = 0
        with self.assertRaisesRegex(ValueError, "lebih besar dari nol"):
            normalize_holdings(bad)

    def test_optional_classifications_are_filled(self):
        bare = self.holdings[["Date", "Symbol", "Market Value"]]
        result = calculate_concentration(bare)
        self.assertEqual(result["sector"]["Sector"].iloc[0], "UNCLASSIFIED")


    def test_rejects_boolean_market_values_and_duplicate_columns(self):
        bad = self.holdings.copy()
        bad["Market Value"] = bad["Market Value"].astype(object)
        bad.loc[0, "Market Value"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            normalize_holdings(bad)
        duplicate = pd.DataFrame(
            [["2026-01-01", "AAA", 10, 20]],
            columns=["Date", "Symbol", "Market Value", "Market Value"]
        )
        with self.assertRaisesRegex(ValueError, "duplikat"):
            normalize_holdings(duplicate)

    def test_rejects_empty_holdings_and_total_overflow(self):
        with self.assertRaisesRegex(ValueError, "tidak kosong"):
            normalize_holdings(pd.DataFrame(columns=["Date", "Symbol", "Market Value"]))
        huge = self.holdings.iloc[:2].copy()
        huge["Market Value"] = [1e308, 1e308]
        with self.assertRaisesRegex(ValueError, "Total portfolio"):
            calculate_concentration(huge)

    def test_rejects_weighted_group_aggregation_overflow(self):
        frame = pd.DataFrame({
            "Date": ["2026-01-01"] * 2,
            "Symbol": ["AAA", "BBB"],
            "Market Value": [1e308, 1e308],
            "Sector": ["Tech", "Finance"],
            "Issuer": ["A", "B"],
        })
        with self.assertRaisesRegex(ValueError, "Total portfolio"):
            calculate_concentration(frame)


    def test_rejects_null_symbol_instead_of_stringifying_nan(self):
        bad = self.holdings.copy()
        bad.loc[0, "Symbol"] = None
        with self.assertRaisesRegex(ValueError, "tidak boleh kosong"):
            normalize_holdings(bad)

    def test_position_hhi_contributions_reconcile_and_rank_largest_positions(self):
        result = calculate_concentration(self.holdings)
        holdings = result["holdings"]
        self.assertIn("HHI Contribution", holdings.columns)
        self.assertAlmostEqual(float(holdings["HHI Contribution"].sum()), result["hhi"])
        self.assertAlmostEqual(float(holdings["HHI Contribution %"].sum()), 100.0)
        self.assertTrue(holdings["HHI Contribution"].is_monotonic_decreasing)
        self.assertAlmostEqual(float(holdings.iloc[0]["HHI Contribution"]), 2500.0)
        self.assertAlmostEqual(float(holdings.iloc[-1]["Cumulative HHI Contribution"]), result["hhi"])

    def test_position_and_classification_weights_reconcile(self):
        result = calculate_concentration(self.holdings)
        self.assertAlmostEqual(float(result["holdings"]["Weight"].sum()), 1.0)
        for key in ("sector", "industry", "issuer"):
            self.assertAlmostEqual(float(result[key]["Weight"].sum()), 1.0)
        self.assertLessEqual(result["top5_weight"], result["top10_weight"])
        self.assertLessEqual(result["top10_weight"], 1.0)
        self.assertGreaterEqual(result["hhi"], 10000 / result["holdings_count"])
        self.assertLessEqual(result["hhi"], 10000)



    def test_concentration_history_tracks_each_snapshot(self):
        history = calculate_concentration_history(self.holdings)
        self.assertEqual(len(history), 2)
        self.assertEqual(history["Holdings"].tolist(), [4, 4])
        self.assertAlmostEqual(history.iloc[0]["HHI"], 3000.0)
        self.assertAlmostEqual(history.iloc[1]["HHI"], 3450.0)
        self.assertTrue((history["Top 10 %"] <= 100.0 + 1e-9).all())

    def test_concentration_history_adds_period_changes_without_interpolation(self):
        history = calculate_concentration_history(self.holdings)
        self.assertIn("HHI Change", history.columns)
        self.assertIn("Top 5 Change (pp)", history.columns)
        self.assertEqual(history.iloc[0]["Concentration Trend"], "BASELINE")
        self.assertAlmostEqual(history.iloc[1]["HHI Change"], 450.0)
        self.assertAlmostEqual(
            history.iloc[1]["Top 5 Change (pp)"],
            history.iloc[1]["Top 5 %"] - history.iloc[0]["Top 5 %"],
        )
        self.assertEqual(history.iloc[1]["Concentration Trend"], "INCREASING")

    def test_concentration_history_first_snapshot_has_no_inferred_change(self):
        history = calculate_concentration_history(self.holdings.iloc[:4].copy())
        self.assertEqual(len(history), 1)
        self.assertTrue(pd.isna(history.iloc[0]["HHI Change"]))
        self.assertEqual(history.iloc[0]["Concentration Trend"], "BASELINE")

    def test_concentration_history_allows_currency_change_between_dates(self):
        frame = self.holdings.copy()
        frame["Currency"] = ["IDR"] * 4 + ["USD"] * 4
        history = calculate_concentration_history(frame)
        self.assertEqual(history["Currency"].tolist(), ["IDR", "USD"])
        self.assertEqual(len(history), 2)

    def test_concentration_history_rejects_mixed_currency_within_snapshot(self):
        frame = self.holdings.copy()
        frame["Currency"] = ["IDR", "USD", "IDR", "IDR"] * 2
        with self.assertRaisesRegex(ValueError, "beberapa mata uang"):
            calculate_concentration_history(frame)

    def test_reports_top_contributors_and_classification_hhi(self):
        result = calculate_concentration(self.holdings)
        self.assertAlmostEqual(result["top1_weight"], 0.50)
        self.assertAlmostEqual(result["top3_weight"], 0.90)
        self.assertAlmostEqual(result["top5_weight"], 1.0)
        self.assertTrue(0 <= result["sector_hhi"] <= 10000)
        self.assertTrue(0 <= result["industry_hhi"] <= 10000)
        self.assertTrue(0 <= result["issuer_hhi"] <= 10000)

    def test_account_concentration_and_history_reconcile(self):
        frame = self.holdings.copy()
        frame["Account"] = ["FUND-A", "FUND-A", "FUND-B", "FUND-B"] * 2
        result = calculate_concentration(frame)
        self.assertAlmostEqual(float(result["account"]["Weight"].sum()), 1.0)
        self.assertGreater(result["account_hhi"], 0.0)
        history = calculate_concentration_history(frame)
        self.assertIn("Account HHI", history.columns)
        self.assertTrue(np.isfinite(history["Account HHI"].to_numpy(dtype=float)).all())

    def test_entropy_effective_counts_are_bounded_by_group_counts(self):
        frame = self.holdings.copy()
        frame["Account"] = ["A", "A", "B", "B"] * 2
        result = calculate_concentration(frame)
        for group_key, count_key, entropy_key in (
            ("sector", "sector_entropy_effective_count", "sector_normalized_entropy"),
            ("industry", "industry_entropy_effective_count", "industry_normalized_entropy"),
            ("issuer", "issuer_entropy_effective_count", "issuer_normalized_entropy"),
            ("account", "account_entropy_effective_count", "account_normalized_entropy"),
        ):
            self.assertGreaterEqual(result[count_key], 1.0)
            self.assertLessEqual(result[count_key], len(result[group_key]) + 1e-10)
            self.assertGreaterEqual(result[entropy_key], 0.0)
            self.assertLessEqual(result[entropy_key], 1.0)

    def test_single_group_entropy_is_zero_with_one_effective_group(self):
        frame = self.holdings.copy()
        frame["Sector"] = "ONE SECTOR"
        result = calculate_concentration(frame)
        self.assertAlmostEqual(result["sector_entropy_effective_count"], 1.0)
        self.assertAlmostEqual(result["sector_normalized_entropy"], 0.0)

    def test_currency_codes_are_normalized_before_snapshot_check(self):
        frame = self.holdings.copy()
        frame["Currency"] = ["idr", "IDR", "Idr", "idr"] * 2
        result = calculate_concentration(frame)
        self.assertEqual(result["currency"], "IDR")


if __name__ == "__main__":
    unittest.main()


class ConcentrationLimitMonitorTests(unittest.TestCase):
    def setUp(self):
        frame = pd.DataFrame({
            "Date": ["2026-12-12"] * 4,
            "Symbol": ["AAA", "BBB", "CCC", "DDD"],
            "Market Value": [50, 25, 15, 10],
            "Sector": ["Tech", "Tech", "Energy", "Finance"],
            "Industry": ["Software", "Hardware", "Oil", "Bank"],
            "Issuer": ["A", "B", "C", "D"],
            "Account": ["Fund A", "Fund A", "Fund B", "Fund B"],
        })
        self.result = calculate_concentration(frame)

    def test_limit_monitor_identifies_breaches_and_headroom(self):
        from streamlit_app.portfolio_concentration import evaluate_concentration_limits
        report = evaluate_concentration_limits(self.result, {
            "top1_weight": 40, "top5_weight": 100, "top10_weight": 100,
            "sector": 80, "industry": 30, "issuer": 30, "account": 60,
        })
        top1 = report.loc[report["Metric"].eq("Top 1 holding")].iloc[0]
        sector = report.loc[report["Metric"].eq("Maximum Sector weight")].iloc[0]
        self.assertEqual(top1["Status"], "BREACH")
        self.assertAlmostEqual(top1["Headroom (pp)"], -10.0)
        self.assertEqual(sector["Status"], "WITHIN LIMIT")
        self.assertEqual(sector["Largest Group"], "Tech")

    def test_limit_monitor_accepts_exact_boundary(self):
        from streamlit_app.portfolio_concentration import evaluate_concentration_limits
        report = evaluate_concentration_limits(self.result, {"top1_weight": 50})
        self.assertEqual(report.iloc[0]["Status"], "WITHIN LIMIT")
        self.assertAlmostEqual(report.iloc[0]["Headroom (pp)"], 0.0)

    def test_limit_monitor_rejects_invalid_limits(self):
        from streamlit_app.portfolio_concentration import evaluate_concentration_limits
        for invalid in (True, float("nan"), float("inf"), -1, 101, "bad"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    evaluate_concentration_limits(self.result, {"top1_weight": invalid})
        with self.assertRaisesRegex(ValueError, "Unknown"):
            evaluate_concentration_limits(self.result, {"not_a_metric": 10})

    def test_limit_monitor_requires_group_breakdown(self):
        from streamlit_app.portfolio_concentration import evaluate_concentration_limits
        broken = dict(self.result)
        broken["sector"] = pd.DataFrame()
        with self.assertRaisesRegex(ValueError, "Missing concentration group"):
            evaluate_concentration_limits(broken, {"sector": 30})


    def test_historical_limit_monitor_tests_each_snapshot_independently(self):
        from streamlit_app.portfolio_concentration import evaluate_concentration_history_limits
        frame = pd.DataFrame({
            "Date": ["2026-01-01"] * 3 + ["2026-01-02"] * 3,
            "Symbol": ["A", "B", "C"] * 2,
            "Market Value": [34, 33, 33, 70, 20, 10],
            "Sector": ["Tech", "Finance", "Energy"] * 2,
            "Issuer": ["A", "B", "C"] * 2,
        })
        report = evaluate_concentration_history_limits(frame, {"top1_weight": 50, "sector": 60})
        self.assertEqual(report["Snapshot Date"].nunique(), 2)
        self.assertEqual(len(report), 4)
        first = report.loc[report["Snapshot Date"].eq(pd.Timestamp("2026-01-01", tz="UTC"))]
        second = report.loc[report["Snapshot Date"].eq(pd.Timestamp("2026-01-02", tz="UTC"))]
        self.assertTrue(first["Status"].eq("WITHIN LIMIT").all())
        self.assertTrue(second["Status"].eq("BREACH").any())

    def test_historical_limit_monitor_allows_currency_change_between_snapshots(self):
        from streamlit_app.portfolio_concentration import evaluate_concentration_history_limits
        frame = pd.DataFrame({
            "Date": ["2026-01-01"] * 2 + ["2026-01-02"] * 2,
            "Symbol": ["A", "B"] * 2,
            "Market Value": [60, 40, 55, 45],
            "Currency": ["IDR", "IDR", "USD", "USD"],
        })
        report = evaluate_concentration_history_limits(frame, {"top1_weight": 70})
        self.assertEqual(report.groupby("Snapshot Date")["Currency"].first().tolist(), ["IDR", "USD"])

    def test_historical_limit_monitor_rejects_empty_limits(self):
        from streamlit_app.portfolio_concentration import evaluate_concentration_history_limits
        frame = pd.DataFrame({
            "Date": ["2026-01-01", "2026-01-01"],
            "Symbol": ["A", "B"],
            "Market Value": [60, 40],
        })
        with self.assertRaises(ValueError):
            evaluate_concentration_history_limits(frame, {})

    def test_deleveraging_reports_reallocation_and_external_capital(self):
        from streamlit_app.portfolio_concentration import calculate_concentration_deleveraging
        report = calculate_concentration_deleveraging(
            self.result, {"top1_weight": 40, "sector": 50, "top5_weight": 100}
        )
        top1 = report.loc[report["Metric"].eq("Top 1 holdings")].iloc[0]
        sector = report.loc[report["Metric"].eq("Maximum Sector weight")].iloc[0]
        top5 = report.loc[report["Metric"].eq("Top 5 holdings")].iloc[0]
        self.assertAlmostEqual(top1["Required Reallocation"], 10.0)
        self.assertAlmostEqual(top1["Required External Capital"], 25.0)
        self.assertAlmostEqual(sector["Current Weight %"], 65.0)
        self.assertAlmostEqual(sector["Required Reallocation"], 15.0)
        self.assertAlmostEqual(sector["Required External Capital"], 30.0)
        self.assertEqual(top5["Status"], "WITHIN LIMIT")
        self.assertAlmostEqual(top5["Required Reallocation"], 0.0)
        self.assertAlmostEqual(top5["Required External Capital"], 0.0)

    def test_deleveraging_zero_limit_requires_full_divestment(self):
        from streamlit_app.portfolio_concentration import calculate_concentration_deleveraging
        report = calculate_concentration_deleveraging(self.result, {"top1_weight": 0})
        self.assertEqual(report.iloc[0]["Status"], "BREACH")
        self.assertAlmostEqual(report.iloc[0]["Required Reallocation"], 50.0)
        self.assertTrue(np.isnan(report.iloc[0]["Required External Capital"]))

    def test_deleveraging_rejects_invalid_limits(self):
        from streamlit_app.portfolio_concentration import calculate_concentration_deleveraging
        for invalid in (True, np.nan, np.inf, -1, 101, "bad"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    calculate_concentration_deleveraging(self.result, {"top1_weight": invalid})

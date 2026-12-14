import unittest

import numpy as np
import pandas as pd

from fundamental_research import build_fundamental_panel


class FundamentalQualityAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.periods = [pd.Timestamp("2024-12-31"), pd.Timestamp("2023-12-31"), pd.Timestamp("2022-12-31")]
        self.income = pd.DataFrame({
            self.periods[0]: {"Total Revenue": 300.0, "Gross Profit": 150.0, "Operating Income": 60.0,
                              "EBITDA": 80.0, "Net Income": 30.0},
            self.periods[1]: {"Total Revenue": 200.0, "Gross Profit": 90.0, "Operating Income": 30.0,
                              "EBITDA": 50.0, "Net Income": 20.0},
            self.periods[2]: {"Total Revenue": 100.0, "Gross Profit": 40.0, "Operating Income": 10.0,
                              "EBITDA": 25.0, "Net Income": 10.0},
        })
        self.balance = pd.DataFrame({
            self.periods[0]: {"Total Assets": 500.0, "Total Liabilities": 300.0,
                              "Stockholders Equity": 200.0, "Cash And Cash Equivalents": 40.0,
                              "Total Debt": 100.0, "Current Assets": 120.0, "Current Liabilities": 60.0},
            self.periods[1]: {"Total Assets": 400.0, "Total Liabilities": 250.0,
                              "Stockholders Equity": 150.0, "Cash And Cash Equivalents": 30.0,
                              "Total Debt": 80.0, "Current Assets": 100.0, "Current Liabilities": 50.0},
            self.periods[2]: {"Total Assets": 300.0, "Total Liabilities": 200.0,
                              "Stockholders Equity": 100.0, "Cash And Cash Equivalents": 20.0,
                              "Total Debt": 60.0, "Current Assets": 80.0, "Current Liabilities": 40.0},
        })
        self.cashflow = pd.DataFrame({
            self.periods[0]: {"Operating Cash Flow": 90.0, "Capital Expenditure": -20.0},
            self.periods[1]: {"Operating Cash Flow": 65.0, "Capital Expenditure": -15.0},
            self.periods[2]: {"Operating Cash Flow": 35.0, "Capital Expenditure": -5.0},
        })

    def test_derives_balance_sheet_and_cash_conversion_metrics(self):
        panel = build_fundamental_panel(self.income, self.balance, self.cashflow)
        latest = panel.iloc[0]
        self.assertEqual(latest["Period"], "2024-12-31 00:00:00")
        self.assertAlmostEqual(latest["Net Debt"], 60.0)
        self.assertAlmostEqual(latest["Net Debt / EBITDA (x)"], 0.75)
        self.assertAlmostEqual(latest["Liabilities / Assets (%)"], 60.0)
        self.assertAlmostEqual(latest["Cash Ratio (x)"], 40.0 / 60.0)
        self.assertAlmostEqual(latest["Working Capital"], 60.0)
        self.assertAlmostEqual(latest["Operating Cash Flow / Net Income (x)"], 3.0)
        self.assertAlmostEqual(latest["Free Cash Flow"], 70.0)
        self.assertAlmostEqual(latest["FCF Margin (%)"], 70.0 / 300.0 * 100.0)

    def test_period_growth_and_margin_changes_use_prior_period(self):
        panel = build_fundamental_panel(self.income, self.balance, self.cashflow)
        latest = panel.iloc[0]
        self.assertAlmostEqual(latest["Revenue Growth vs Prior Period (%)"], 50.0)
        self.assertAlmostEqual(latest["Net Income Growth vs Prior Period (%)"], 50.0)
        self.assertAlmostEqual(latest["FCF Growth vs Prior Period (%)"], 40.0)
        self.assertAlmostEqual(latest["Gross Margin Change (pp)"], 5.0)
        self.assertAlmostEqual(latest["Operating Margin Change (pp)"], 5.0)

    def test_balance_sheet_integrity_and_common_size_metrics(self):
        panel = build_fundamental_panel(self.income, self.balance, self.cashflow)
        latest = panel.iloc[0]
        self.assertAlmostEqual(latest["Balance Sheet Check Difference"], 0.0)
        self.assertAlmostEqual(latest["Balance Sheet Check (% Assets)"], 0.0)
        self.assertAlmostEqual(latest["Revenue Common Size Gross Profit (%)"], 50.0)
        self.assertAlmostEqual(latest["Revenue Common Size Operating Income (%)"], 20.0)
        self.assertAlmostEqual(latest["Revenue Common Size Net Income (%)"], 10.0)
        self.assertAlmostEqual(latest["Assets Common Size Cash (%)"], 8.0)
        self.assertAlmostEqual(latest["Assets Common Size Debt (%)"], 20.0)

    def test_three_factor_dupont_uses_average_balances_and_reconciles_to_roe(self):
        panel = build_fundamental_panel(self.income, self.balance, self.cashflow)
        latest = panel.iloc[0]
        # 2024 average assets = 450; average equity = 175.
        self.assertAlmostEqual(latest["DuPont Net Profit Margin (%)"], 10.0)
        self.assertAlmostEqual(latest["DuPont Asset Turnover (x)"], 300.0 / 450.0)
        self.assertAlmostEqual(latest["DuPont Equity Multiplier (x)"], 450.0 / 175.0)
        self.assertAlmostEqual(latest["DuPont ROE (%)"], 30.0 / 175.0 * 100.0)
        self.assertAlmostEqual(latest["Average Equity ROE (%)"], latest["DuPont ROE (%)"])
        self.assertAlmostEqual(latest["DuPont Reconciliation Difference (pp)"], 0.0)
        self.assertTrue(np.isnan(panel.iloc[-1]["DuPont ROE (%)"]))

    def test_dupont_does_not_invent_values_when_average_balance_is_unavailable(self):
        balance = self.balance.drop(index=["Stockholders Equity"])
        panel = build_fundamental_panel(self.income, balance, self.cashflow)
        self.assertTrue(panel["DuPont Equity Multiplier (x)"].isna().all())
        self.assertTrue(panel["DuPont ROE (%)"].isna().all())

    def test_balance_sheet_check_is_missing_when_required_statement_line_is_missing(self):
        balance = self.balance.drop(index=["Total Liabilities"])
        panel = build_fundamental_panel(self.income, balance, self.cashflow)
        self.assertTrue(panel["Balance Sheet Check Difference"].isna().all())
        self.assertTrue(panel["Balance Sheet Check (% Assets)"].isna().all())

    def test_missing_provider_values_remain_missing(self):
        income = self.income.drop(index=["Total Revenue"])
        balance = self.balance.drop(index=["Total Debt"])
        cashflow = self.cashflow.drop(index=["Capital Expenditure"])
        panel = build_fundamental_panel(income, balance, cashflow)
        self.assertTrue(panel["Revenue"].isna().all())
        self.assertTrue(panel["Net Debt"].isna().all())
        self.assertTrue(panel["Free Cash Flow"].isna().all())
        self.assertTrue(panel["Revenue Growth vs Prior Period (%)"].isna().all())

    def test_zero_prior_period_does_not_create_infinite_growth(self):
        income = self.income.copy()
        income.loc["Total Revenue", self.periods[1]] = 0.0
        panel = build_fundamental_panel(income, self.balance, self.cashflow)
        latest = panel.iloc[0]
        self.assertTrue(np.isnan(latest["Revenue Growth vs Prior Period (%)"]))

    def test_empty_statements_return_empty_panel(self):
        panel = build_fundamental_panel(pd.DataFrame(), None, None)
        self.assertTrue(panel.empty)


if __name__ == "__main__":
    unittest.main()

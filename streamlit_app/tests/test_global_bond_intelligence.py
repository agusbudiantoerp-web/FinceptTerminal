from __future__ import annotations

import io
import unittest

import numpy as np
import pandas as pd

from streamlit_app.global_bond_intelligence import parse_sovereign_debt


class GlobalBondIntelligenceTests(unittest.TestCase):
    def test_accepts_valid_sovereign_debt_history(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\n"
            "Indonesia,2024,39.5\n"
            "Japan,2024,250.0\n"
        )
        result = parse_sovereign_debt(raw)
        self.assertEqual(len(result), 2)
        self.assertTrue(result["Year"].isin([2024]).all())

    def test_rejects_infinite_debt_ratio(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\n"
            "A,2024,inf\n"
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            parse_sovereign_debt(raw)

    def test_rejects_fractional_year(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\n"
            "A,2024.5,50\n"
        )
        with self.assertRaisesRegex(ValueError, "integer years"):
            parse_sovereign_debt(raw)

    def test_rejects_blank_country(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\n"
            " ,2024,50\n"
        )
        with self.assertRaisesRegex(ValueError, "nonblank countries"):
            parse_sovereign_debt(raw)



    def test_credit_history_long_frame_handles_named_and_unnamed_indexes(self):
        from streamlit_app.global_bond_intelligence import credit_history_long_frame
        dates = pd.to_datetime(["2026-01-01", "2026-01-02"])
        for index in [dates.rename(None), dates.rename("observation_date"), dates.rename("DATE")]:
            history = pd.DataFrame({"HY OAS": [3.7, 3.8], "BBB OAS": [1.2, 1.3]}, index=index)
            long = credit_history_long_frame(history)
            self.assertEqual(set(long.columns), {"Date", "Spread", "Spread (%)"})
            self.assertEqual(len(long), 4)
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(long["Date"]))

    def test_credit_history_long_frame_rejects_empty_history(self):
        from streamlit_app.global_bond_intelligence import credit_history_long_frame
        with self.assertRaisesRegex(ValueError, "empty"):
            credit_history_long_frame(pd.DataFrame())

    def test_credit_history_rejects_duplicate_columns(self):
        frame = pd.DataFrame([[1.0, 2.0]], columns=["Spread", "Spread"],
                             index=pd.to_datetime(["2025-01-01"]))
        from streamlit_app.global_bond_intelligence import parse_credit_history
        with self.assertRaisesRegex(ValueError, "duplicate columns"):
            parse_credit_history(frame)

    def test_credit_history_rejects_duplicate_dates(self):
        frame = pd.DataFrame({"Spread": [1.0, 1.1]},
                             index=pd.to_datetime(["2025-01-01", "2025-01-01"]))
        from streamlit_app.global_bond_intelligence import parse_credit_history
        with self.assertRaisesRegex(ValueError, "duplicate observation dates"):
            parse_credit_history(frame)

    def test_credit_history_rejects_boolean_observations(self):
        frame = pd.DataFrame({"Spread": [True, 1.2]},
                             index=pd.to_datetime(["2025-01-01", "2025-01-02"]))
        from streamlit_app.global_bond_intelligence import parse_credit_history
        with self.assertRaisesRegex(ValueError, "boolean"):
            parse_credit_history(frame)

    def test_sovereign_yields_reject_boolean_values(self):
        raw = io.StringIO("Date,Country,Tenor,Yield (%)\n2025-01-01,Indonesia,10Y,True\n")
        from streamlit_app.global_bond_intelligence import parse_sovereign_yields
        with self.assertRaisesRegex(ValueError, "not booleans"):
            parse_sovereign_yields(raw)

    def test_sovereign_yields_reject_duplicate_observations(self):
        raw = io.StringIO(
            "Date,Country,Tenor,Yield (%)\n"
            "2025-01-01,Indonesia,10Y,6.1\n"
            "2025-01-01,Indonesia,10Y,6.2\n"
        )
        from streamlit_app.global_bond_intelligence import parse_sovereign_yields
        with self.assertRaisesRegex(ValueError, "duplicate Date/Country/Tenor"):
            parse_sovereign_yields(raw)

    def test_sovereign_debt_rejects_boolean_values(self):
        raw = io.StringIO("Country,Year,Government Debt (% GDP)\nIndonesia,True,39.5\n")
        with self.assertRaisesRegex(ValueError, "not booleans"):
            parse_sovereign_debt(raw)

    def test_sovereign_debt_rejects_duplicate_country_year(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\n"
            "Indonesia,2024,39.5\n"
            "Indonesia,2024,40.0\n"
        )
        with self.assertRaisesRegex(ValueError, "duplicate Country/Year"):
            parse_sovereign_debt(raw)


    def test_sovereign_spreads_use_exact_shared_dates_without_forward_fill(self):
        from streamlit_app.global_bond_intelligence import sovereign_spread_history, sovereign_spread_matrix
        frame = pd.DataFrame([
            {"Date": "2026-01-01", "Country": "Benchmark", "Tenor": "10Y", "Yield (%)": 4.0},
            {"Date": "2026-01-01", "Country": "Indonesia", "Tenor": "10Y", "Yield (%)": 6.0},
            {"Date": "2026-01-02", "Country": "Benchmark", "Tenor": "10Y", "Yield (%)": 4.1},
            {"Date": "2026-01-03", "Country": "Indonesia", "Tenor": "10Y", "Yield (%)": 6.3},
        ])
        history = sovereign_spread_history(frame, "Benchmark", "10Y")
        self.assertAlmostEqual(history.loc[pd.Timestamp("2026-01-01"), "Indonesia"], 200.0)
        self.assertTrue(pd.isna(history.loc[pd.Timestamp("2026-01-02"), "Indonesia"]))
        matrix = sovereign_spread_matrix(frame, "Benchmark", "10Y")
        indonesia = matrix.loc[matrix["Country"] == "Indonesia"].iloc[0]
        self.assertEqual(indonesia["Date"], pd.Timestamp("2026-01-01"))
        self.assertAlmostEqual(indonesia["Spread (bps)"], 200.0)

    def test_sovereign_spread_history_rejects_missing_benchmark(self):
        from streamlit_app.global_bond_intelligence import sovereign_spread_history
        frame = pd.DataFrame([
            {"Date": "2026-01-01", "Country": "Indonesia", "Tenor": "10Y", "Yield (%)": 6.0},
        ])
        with self.assertRaisesRegex(ValueError, "Benchmark country"):
            sovereign_spread_history(frame, "United States", "10Y")

    def test_sovereign_spread_history_rejects_duplicate_date_country(self):
        from streamlit_app.global_bond_intelligence import sovereign_spread_history
        frame = pd.DataFrame([
            {"Date": "2026-01-01", "Country": "Benchmark", "Tenor": "10Y", "Yield (%)": 4.0},
            {"Date": "2026-01-01", "Country": "Benchmark", "Tenor": "10Y", "Yield (%)": 4.1},
            {"Date": "2026-01-01", "Country": "Indonesia", "Tenor": "10Y", "Yield (%)": 6.0},
        ])
        with self.assertRaisesRegex(ValueError, "duplicate Date/Country"):
            sovereign_spread_history(frame, "Benchmark", "10Y")


    def test_credit_spread_risk_diagnostics_calculates_percentile_and_changes(self):
        from streamlit_app.global_bond_intelligence import credit_spread_risk_diagnostics
        dates = pd.bdate_range("2025-01-01", periods=260)
        history = pd.DataFrame({
            "HY OAS": np.linspace(3.0, 4.0, 260),
            "IG OAS": np.linspace(1.0, 1.2, 260),
        }, index=dates)
        result = credit_spread_risk_diagnostics(history, lookback=252)
        hy = result.loc[result["Spread"] == "HY OAS"].iloc[0]
        self.assertAlmostEqual(hy["Latest (%)"], 4.0)
        self.assertAlmostEqual(hy["Trailing Percentile (%)"], 100.0)
        self.assertEqual(hy["Observations"], 252)
        self.assertAlmostEqual(hy["21-Obs Change (bps)"], (4.0 - history["HY OAS"].iloc[-22]) * 100)
        self.assertTrue(np.isfinite(hy["Daily Change Volatility (bps)"]))

    def test_credit_spread_risk_diagnostics_preserves_short_history_gaps(self):
        from streamlit_app.global_bond_intelligence import credit_spread_risk_diagnostics
        history = pd.DataFrame(
            {"HY OAS": [3.1, np.nan, 3.4, 3.5]},
            index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-08"]),
        )
        result = credit_spread_risk_diagnostics(history, lookback=20).iloc[0]
        self.assertEqual(result["Observations"], 3)
        self.assertTrue(np.isnan(result["21-Obs Change (bps)"]))
        self.assertTrue(np.isnan(result["63-Obs Change (bps)"]))

    def test_credit_spread_risk_diagnostics_validates_lookback(self):
        from streamlit_app.global_bond_intelligence import credit_spread_risk_diagnostics
        history = pd.DataFrame({"HY OAS": [3.1, 3.2]},
                               index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
        with self.assertRaisesRegex(ValueError, "at least 20"):
            credit_spread_risk_diagnostics(history, lookback=10)
        with self.assertRaisesRegex(ValueError, "integer"):
            credit_spread_risk_diagnostics(history, lookback=True)


if __name__ == "__main__":
    unittest.main()

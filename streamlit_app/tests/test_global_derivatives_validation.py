from __future__ import annotations

from io import StringIO
import unittest

import numpy as np

from streamlit_app.global_derivatives import (
    bs_greeks,
    bs_price,
    parse_derivatives_chain,
    add_quote_quality_diagnostics,
    enrich_chain,
    put_call_parity_diagnostics,
    summarize_delta_skew,
)


class GlobalDerivativesValidationTests(unittest.TestCase):
    def test_valid_call_and_put_prices_are_finite(self):
        call = bs_price(100, 100, 30, 0.04, 0.25, "Call")
        put = bs_price(100, 100, 30, 0.04, 0.25, "Put")
        self.assertTrue(np.isfinite(call))
        self.assertTrue(np.isfinite(put))
        self.assertGreaterEqual(call, 0)
        self.assertGreaterEqual(put, 0)

    def test_rejects_nonfinite_and_extreme_inputs(self):
        cases = [
            (float("inf"), 100, 30, 0.04, 0.2, "Call"),
            (100, 100, float("nan"), 0.04, 0.2, "Call"),
            (100, 100, 30, 8.0, 0.2, "Call"),
            (100, 100, 30, 0.04, 6.0, "Call"),
            (100, 100, 40000, 0.04, 0.2, "Call"),
            (100, 100, 30, 0.04, 0.2, "Straddle"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                bs_price(*args)

    def test_greeks_are_finite_and_validate_inputs(self):
        result = bs_greeks(100, 105, 45, 0.03, 0.3, "Put")
        self.assertTrue(all(np.isfinite(value) for value in result.values()))
        with self.assertRaisesRegex(ValueError, "finite"):
            bs_greeks(100, 100, 30, 0.03, float("inf"), "Call")

    def test_rejects_invalid_underlying_and_rate_before_chain_parse(self):
        csv = StringIO("Expiry,DTE,OptionType,Strike,IV\n2027-01-15,30,Call,100,25\n")
        with self.assertRaisesRegex(ValueError, "underlying or rate"):
            parse_derivatives_chain(csv, float("nan"), 0.04)

    def test_rejects_nonfinite_and_negative_quote_fields(self):
        bad_cases = [
            ("OpenInterest", "inf"),
            ("Volume", "-1"),
            ("Bid", "-0.01"),
        ]
        for column, value in bad_cases:
            header = "Expiry,DTE,OptionType,Strike,IV,Bid,Ask,OpenInterest,Volume"
            row = f"2027-01-15,30,Call,100,25,1,1,10,10".split(",")
            row[header.split(",").index(column)] = value
            csv = StringIO(header + "\n" + ",".join(row) + "\n")
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                parse_derivatives_chain(csv, 100, 0.04)

    def test_accepts_valid_uploaded_chain(self):
        csv = StringIO(
            "Expiry,DTE,OptionType,Strike,IV,Bid,Ask,OpenInterest,Volume\n"
            "2027-01-15,30,Call,100,25,4.9,5.1,100,20\n"
        )
        frame = parse_derivatives_chain(csv, 100, 0.04)
        self.assertEqual(len(frame), 1)
        self.assertAlmostEqual(float(frame.iloc[0]["Mid"]), 5.0)
        self.assertTrue(np.isfinite(float(frame.iloc[0]["Moneyness"])))


    def test_quote_quality_classifies_tight_wide_locked_crossed_and_missing(self):
        import pandas as pd
        frame = pd.DataFrame({
            "Bid": [9.9, 8.0, 10.0, 11.0, float("nan"), 0.0],
            "Ask": [10.1, 12.0, 10.0, 10.0, float("nan"), 2.0],
        })
        result = add_quote_quality_diagnostics(frame, max_spread_pct=20)
        self.assertEqual(
            result["Quote Quality"].tolist(),
            ["TIGHT", "WIDE", "LOCKED", "CROSSED", "MISSING", "ZERO_BID"],
        )
        self.assertTrue(result.loc[0, "Quote Usable for Mid Analysis"])
        self.assertFalse(result.loc[1, "Quote Usable for Mid Analysis"])
        self.assertFalse(result.loc[3, "Quote Usable for Mid Analysis"])
        self.assertTrue(np.isnan(result.loc[3, "Quote Spread %"]))

    def test_quote_quality_rejects_invalid_spread_threshold_and_quotes(self):
        import pandas as pd
        frame = pd.DataFrame({"Bid": [1.0], "Ask": [1.1]})
        for threshold in [0, -1, 501, float("nan"), float("inf")]:
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                add_quote_quality_diagnostics(frame, threshold)
        with self.assertRaisesRegex(ValueError, "finite, non-negative"):
            add_quote_quality_diagnostics(pd.DataFrame({"Bid": [-1], "Ask": [2]}))

    def test_enriched_chain_includes_quote_quality_and_spread(self):
        csv = StringIO(
            "Expiry,DTE,OptionType,Strike,IV,Bid,Ask,OpenInterest,Volume\n"
            "2027-01-15,30,Call,100,25,4.9,5.1,100,20\n"
        )
        frame = parse_derivatives_chain(csv, 100, 0.04)
        enriched = enrich_chain(frame, 100, 0.04)
        self.assertEqual(enriched.iloc[0]["Quote Quality"], "TIGHT")
        self.assertAlmostEqual(float(enriched.iloc[0]["Quote Spread %"]), 4.0, places=6)



    def test_delta_skew_uses_nearest_observed_25_delta_wings(self):
        import pandas as pd
        rows = pd.DataFrame([
            {"Expiry": "2027-01-15", "DTE": 30, "OptionType": "Call", "Moneyness": 1.0, "IV (%)": 20.0, "Delta": 0.50},
            {"Expiry": "2027-01-15", "DTE": 30, "OptionType": "Call", "Moneyness": 1.1, "IV (%)": 24.0, "Delta": 0.27},
            {"Expiry": "2027-01-15", "DTE": 30, "OptionType": "Put", "Moneyness": 0.9, "IV (%)": 28.0, "Delta": -0.24},
        ])
        result = summarize_delta_skew(rows)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.iloc[0]["25D Risk Reversal (pp)"], -4.0)
        self.assertAlmostEqual(result.iloc[0]["25D Butterfly (pp)"], 6.0)
        self.assertAlmostEqual(result.iloc[0]["Call Delta Used"], 0.27)
        self.assertAlmostEqual(result.iloc[0]["Put Delta Used"], -0.24)

    def test_delta_skew_preserves_missing_wings_and_rejects_invalid_inputs(self):
        import pandas as pd
        rows = pd.DataFrame([
            {"Expiry": "2027-01-15", "DTE": 30, "OptionType": "Call", "Moneyness": 1.0, "IV (%)": 20.0, "Delta": 0.5},
        ])
        result = summarize_delta_skew(rows)
        self.assertTrue(np.isnan(result.iloc[0]["25D Put IV (%)"]))
        self.assertTrue(np.isnan(result.iloc[0]["25D Risk Reversal (pp)"]))
        for target in [0, -0.1, 0.6, float("nan"), float("inf")]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                summarize_delta_skew(rows, target)
        with self.assertRaisesRegex(ValueError, "requires"):
            summarize_delta_skew(pd.DataFrame({"Expiry": []}))

    def test_put_call_parity_diagnostics_reconciles_and_uses_quote_width(self):
        import pandas as pd
        expiry = pd.Timestamp("2027-01-15")
        dte = 30
        spot, strike, rate = 100.0, 100.0, 0.04
        years = dte / 365
        theoretical_cp = spot - strike * np.exp(-rate * years)
        rows = pd.DataFrame([
            {"Expiry": expiry, "DTE": dte, "Strike": strike, "OptionType": "Call",
             "Mid": 5.0, "Bid": 4.9, "Ask": 5.1},
            {"Expiry": expiry, "DTE": dte, "Strike": strike, "OptionType": "Put",
             "Mid": 5.0 - theoretical_cp, "Bid": 4.8, "Ask": 5.2},
        ])
        result = put_call_parity_diagnostics(rows, spot, rate)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.iloc[0]["Parity Residual"], 0.0, places=10)
        self.assertAlmostEqual(result.iloc[0]["Quote Width Tolerance"], 0.6, places=10)
        self.assertTrue(bool(result.iloc[0]["Within Quote Width"]))

    def test_put_call_parity_requires_matching_pairs_and_valid_inputs(self):
        import pandas as pd
        rows = pd.DataFrame([
            {"Expiry": "2027-01-15", "DTE": 30, "Strike": 100, "OptionType": "Call", "Mid": 5}
        ])
        self.assertTrue(put_call_parity_diagnostics(rows, 100, 0.04).empty)
        for spot in [0, float("nan"), float("inf")]:
            with self.subTest(spot=spot), self.assertRaises(ValueError):
                put_call_parity_diagnostics(rows, spot, 0.04)


if __name__ == "__main__":
    unittest.main()

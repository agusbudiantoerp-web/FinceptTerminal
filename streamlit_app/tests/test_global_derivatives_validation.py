from __future__ import annotations

from io import StringIO
import unittest

import numpy as np

from streamlit_app.global_derivatives import (
    bs_greeks,
    bs_price,
    parse_derivatives_chain,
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
            csv = StringIO(
                f"Expiry,DTE,OptionType,Strike,IV,Bid,Ask,OpenInterest,Volume\\n"
                f"2027-01-15,30,Call,100,25,1,1,10,10\\n"
            )
            frame_text = csv.getvalue().replace("1,1,10,10", "1,1,10,10")
            header = "Expiry,DTE,OptionType,Strike,IV,Bid,Ask,OpenInterest,Volume"
            row = f"2027-01-15,30,Call,100,25,1,1,10,10".split(",")
            row[header.split(",").index(column)] = value
            csv = StringIO(header + "\\n" + ",".join(row) + "\\n")
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                parse_derivatives_chain(csv, 100, 0.04)

    def test_accepts_valid_uploaded_chain(self):
        csv = StringIO(
            "Expiry,DTE,OptionType,Strike,IV,Bid,Ask,OpenInterest,Volume\\n"
            "2027-01-15,30,Call,100,25,4.9,5.1,100,20\\n"
        )
        frame = parse_derivatives_chain(csv, 100, 0.04)
        self.assertEqual(len(frame), 1)
        self.assertAlmostEqual(float(frame.iloc[0]["Mid"]), 5.0)
        self.assertTrue(np.isfinite(float(frame.iloc[0]["Moneyness"])))


if __name__ == "__main__":
    unittest.main()

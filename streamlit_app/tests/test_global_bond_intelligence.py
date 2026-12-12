from __future__ import annotations

import io
import unittest

import pandas as pd

from streamlit_app.global_bond_intelligence import parse_sovereign_debt


class GlobalBondIntelligenceTests(unittest.TestCase):
    def test_accepts_valid_sovereign_debt_history(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\\n"
            "Indonesia,2024,39.5\\n"
            "Japan,2024,250.0\\n"
        )
        result = parse_sovereign_debt(raw)
        self.assertEqual(len(result), 2)
        self.assertTrue(result["Year"].isin([2024]).all())

    def test_rejects_infinite_debt_ratio(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\\n"
            "A,2024,inf\\n"
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            parse_sovereign_debt(raw)

    def test_rejects_fractional_year(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\\n"
            "A,2024.5,50\\n"
        )
        with self.assertRaisesRegex(ValueError, "integer years"):
            parse_sovereign_debt(raw)

    def test_rejects_blank_country(self):
        raw = io.StringIO(
            "Country,Year,Government Debt (% GDP)\\n"
            " ,2024,50\\n"
        )
        with self.assertRaisesRegex(ValueError, "nonblank countries"):
            parse_sovereign_debt(raw)


if __name__ == "__main__":
    unittest.main()

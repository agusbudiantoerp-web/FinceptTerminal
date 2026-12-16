from __future__ import annotations

import unittest
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from excel_workbench import (
    _calculate_formula_column,
    _merge_sheets,
    _validate_join_output,
)


class ExcelFormulaValidationTests(unittest.TestCase):
    def test_vector_formula_preserves_missing_inputs_and_source(self):
        source = pd.DataFrame({"Close": [10.0, 20.0, None], "Volume": [2.0, 3.0, 4.0]})
        before = source.copy(deep=True)
        result = _calculate_formula_column(source, "round(Close * Volume / 2, 1)", "Notional")
        self.assertEqual(result["Notional"].iloc[:2].tolist(), [10.0, 30.0])
        self.assertTrue(pd.isna(result["Notional"].iloc[2]))
        pd.testing.assert_frame_equal(source, before)

    def test_formula_rejects_code_execution_and_attribute_access(self):
        for formula in ("__import__('os')", "Close.__class__", "Close[0]", "lambda: 1"):
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                _calculate_formula_column(pd.DataFrame({"Close": [1.0]}), formula, "Result")

    def test_formula_rejects_invalid_math(self):
        for formula, values in (("Close / 0", [1.0]), ("sqrt(Close)", [-1.0]), ("log(Close)", [-1.0, 0.0])):
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                _calculate_formula_column(pd.DataFrame({"Close": values}), formula, "Result")

    def test_formula_rejects_overwrite_and_unknown_fields(self):
        frame = pd.DataFrame({"Close": [10.0], "Result": [5.0]})
        with self.assertRaisesRegex(ValueError, "already exists"):
            _calculate_formula_column(frame, "Close * 2", "Result")
        with self.assertRaisesRegex(ValueError, "Unknown formula field"):
            _calculate_formula_column(frame, "Missing * 2", "Other")


class ExcelJoinReconciliationTests(unittest.TestCase):
    def test_reconciliation_classifies_every_output_row(self):
        left = pd.DataFrame({"Key": ["A", "B"]})
        right = pd.DataFrame({"Key": ["A", "C"]})
        result = _merge_sheets(left, right, "Key", "Key", "outer", "one_to_one")
        self.assertEqual(_validate_join_output(result, list(result.columns)),
                         {"both": 1, "left_only": 1, "right_only": 1})

    def test_reconciliation_rejects_missing_indicator_and_columns(self):
        with self.assertRaisesRegex(ValueError, "indicator"):
            _validate_join_output(pd.DataFrame({"Key": ["A"]}), ["Key"])
        result = _merge_sheets(pd.DataFrame({"Key": ["A"]}),
                               pd.DataFrame({"Key": ["A"]}), "Key", "Key")
        with self.assertRaisesRegex(ValueError, "missing expected columns"):
            _validate_join_output(result, ["Key", "Missing"])


if __name__ == "__main__":
    unittest.main()


class ExcelFinancialFormulaTests(unittest.TestCase):
    def test_financial_margin_return_and_cagr_formulas(self):
        frame = pd.DataFrame({
            "Revenue": [150.0, 240.0],
            "Cost": [90.0, 144.0],
            "Investment": [100.0, 200.0],
            "Profit": [15.0, 30.0],
            "Beginning": [100.0, 100.0],
            "Ending": [121.0, 146.4100],
        })
        margin = _calculate_formula_column(frame, "round((Revenue - Cost) / Revenue * 100, 2)", "GrossMarginPct")
        roi = _calculate_formula_column(margin, "round(Profit / Investment * 100, 2)", "ROIPct")
        cagr = _calculate_formula_column(roi, "round(((Ending / Beginning) ** 0.2 - 1) * 100, 2)", "CAGR5YPct")
        self.assertEqual(cagr["GrossMarginPct"].tolist(), [40.0, 40.0])
        self.assertEqual(cagr["ROIPct"].tolist(), [15.0, 15.0])
        self.assertEqual(cagr["CAGR5YPct"].tolist(), [3.88, 8.0])

    def test_financial_formula_rejects_zero_denominator_and_invalid_growth_base(self):
        zero_denominator = pd.DataFrame({"Revenue": [100.0], "Equity": [0.0]})
        with self.assertRaisesRegex(ValueError, "infinite|invalid mathematical"):
            _calculate_formula_column(zero_denominator, "Revenue / Equity", "ROE")
        invalid_growth = pd.DataFrame({"Beginning": [-100.0]})
        with self.assertRaisesRegex(ValueError, "invalid mathematical"):
            _calculate_formula_column(invalid_growth, "Beginning ** 0.5", "GrowthBase")

    def test_financial_formula_preserves_missing_source_values(self):
        frame = pd.DataFrame({"Profit": [20.0, None], "Revenue": [100.0, 200.0]})
        result = _calculate_formula_column(frame, "Profit / Revenue * 100", "MarginPct")
        self.assertEqual(result.loc[0, "MarginPct"], 20.0)
        self.assertTrue(pd.isna(result.loc[1, "MarginPct"]))

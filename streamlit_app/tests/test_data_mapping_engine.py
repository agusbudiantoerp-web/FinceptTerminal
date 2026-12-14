from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_mapping_engine import apply_mapping, parse_number


class DataMappingEngineTests(unittest.TestCase):
    def test_number_conventions_and_financial_notation(self):
        self.assertEqual(parse_number("1,234.50"), 1234.5)
        self.assertEqual(parse_number("1.234,50"), 1234.5)
        self.assertEqual(parse_number("(12.5)"), -12.5)
        self.assertEqual(parse_number("$ 1 000"), 1000.0)
        self.assertEqual(parse_number("1,5", "comma"), 1.5)
        with self.assertRaises(ValueError):
            parse_number("1.2.3,4,5")
        with self.assertRaises(ValueError):
            parse_number(float("inf"))

    def test_explicit_casts_defaults_and_required_cells(self):
        source = pd.DataFrame({"price": ["1,234.50", "bad", None], "active": ["yes", "off", "maybe"]})
        result = apply_mapping(
            source, {"Price": "price", "Active": "active"},
            field_types={"Price": "number", "Active": "boolean"},
            required_fields={"Price"},
        )
        self.assertEqual(result["data"].loc[0, "Price"], 1234.5)
        self.assertTrue(pd.isna(result["data"].loc[1, "Price"]))
        self.assertEqual(result["data"].loc[0, "Active"], True)
        self.assertEqual(result["error_cells"], 3)
        self.assertEqual(len(result["issues"]), 3)

    def test_default_values_are_cast_and_used_before_required_check(self):
        source = pd.DataFrame({"price": [None, "3.5"]})
        result = apply_mapping(
            source, {"Price": "price"}, field_types={"Price": "number"},
            defaults={"Price": "10.25"}, required_fields={"Price"},
        )
        self.assertEqual(result["data"].loc[0, "Price"], 10.25)
        self.assertEqual(result["error_cells"], 0)

    def test_constant_default_only_mapping(self):
        source = pd.DataFrame({"symbol": ["AAA", "BBB"]})
        result = apply_mapping(
            source, {"Symbol": "symbol", "Currency": ""},
            field_types={"Symbol": "string", "Currency": "string"},
            defaults={"Currency": "USD"}, required_fields={"Currency"},
        )
        self.assertEqual(result["data"]["Currency"].tolist(), ["USD", "USD"])
        self.assertEqual(result["error_cells"], 0)

    def test_period_date_and_integer_casts(self):
        source = pd.DataFrame({"period": ["FY2024", "2024Q2"], "date": ["2024-01-02", "bad"], "qty": ["2", "2.5"]})
        result = apply_mapping(
            source, {"Period": "period", "Date": "date", "Qty": "qty"},
            field_types={"Period": "period", "Date": "date", "Qty": "integer"},
        )
        self.assertEqual(result["data"].loc[0, "Period"], "2024")
        self.assertEqual(result["data"].loc[1, "Period"], "2024-Q2")
        self.assertEqual(result["data"].loc[0, "Qty"], 2)
        self.assertEqual(result["error_cells"], 2)

    def test_duplicate_detection_and_drop_policies(self):
        source = pd.DataFrame({"symbol": ["AAA", "AAA", "BBB"], "value": ["1", "2", "3"]})
        flagged = apply_mapping(source, {"Symbol": "symbol", "Value": "value"},
                                key_fields={"Symbol"}, duplicate_policy="flag")
        self.assertEqual(flagged["duplicate_rows"], 1)
        self.assertEqual(len(flagged["issues"]), 1)
        dropped = apply_mapping(source, {"Symbol": "symbol", "Value": "value"},
                                key_fields={"Symbol"}, duplicate_policy="drop")
        self.assertEqual(dropped["rows_out"], 2)

    def test_duplicate_keep_does_not_create_quality_issue(self):
        source = pd.DataFrame({"symbol": ["AAA", "AAA"], "value": [1, 2]})
        result = apply_mapping(source, {"Symbol": "symbol", "Value": "value"},
                               key_fields={"Symbol"}, duplicate_policy="keep")
        self.assertEqual(result["rows_out"], 2)
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertTrue(result["issues"].empty)

    def test_duplicate_flag_reports_but_retains_duplicate(self):
        source = pd.DataFrame({"symbol": ["AAA", "AAA"], "value": [1, 2]})
        result = apply_mapping(source, {"Symbol": "symbol", "Value": "value"},
                               key_fields={"Symbol"}, duplicate_policy="flag")
        self.assertEqual(result["rows_out"], 2)
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertEqual(result["issues"]["issue"].tolist(), ["duplicate key"])

    def test_rejects_non_finite_or_invalid_scales_and_decimal_mode(self):
        source = pd.DataFrame({"value": ["10"]})
        for scale in (float("inf"), float("nan"), "not-a-number"):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "finite"):
                apply_mapping(source, {"Value": "value"}, scales={"Value": scale})
        with self.assertRaisesRegex(ValueError, "decimal mode"):
            apply_mapping(source, {"Value": "value"}, decimal="locale")

    def test_rejects_boolean_or_unknown_scale_configuration(self):
        source = pd.DataFrame({"value": ["10"]})
        for scale in (True, False):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "finite"):
                apply_mapping(source, {"Value": "value"}, scales={"Value": scale})
        with self.assertRaisesRegex(ValueError, "not mapped"):
            apply_mapping(source, {"Value": "value"}, scales={"Missing": 2})
        with self.assertRaisesRegex(ValueError, "not mapped"):
            apply_mapping(source, {"Value": "value"}, transforms={"Missing": "upper"})

    def test_rejects_string_field_collections_and_invalid_transform_names(self):
        source = pd.DataFrame({"value": ["10"]})
        with self.assertRaisesRegex(ValueError, "collections"):
            apply_mapping(source, {"Value": "value"}, required_fields="Value")
        with self.assertRaisesRegex(ValueError, "collections"):
            apply_mapping(source, {"Value": "value"}, key_fields="Value")
        with self.assertRaisesRegex(ValueError, "Unsupported transform"):
            apply_mapping(source, {"Value": "value"}, transforms={"Value": "eval"})

    def test_rejects_non_string_source_references_and_invalid_decimal_types(self):
        source = pd.DataFrame({"value": ["10"]})
        with self.assertRaisesRegex(ValueError, "strings"):
            apply_mapping(source, {"Value": 1})
        with self.assertRaisesRegex(ValueError, "decimal mode"):
            apply_mapping(source, {"Value": "value"}, decimal=True)

    def test_required_fields_must_be_mapped(self):
        with self.assertRaisesRegex(ValueError, "Required fields"):
            apply_mapping(pd.DataFrame({"x": [1]}), {"X": "x"}, required_fields={"Missing"})

    def test_drop_invalid_rows_is_explicit(self):
        source = pd.DataFrame({"value": ["1", "invalid"]})
        result = apply_mapping(source, {"Value": "value"}, field_types={"Value": "number"},
                               drop_invalid_rows=True)
        self.assertEqual(result["rows_out"], 1)
        self.assertEqual(result["invalid_rows"], 1)

    def test_rejects_bad_specs_and_non_unique_columns(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            apply_mapping(pd.DataFrame([[1, 2]], columns=["x", "x"]), {"X": "x"})
        with self.assertRaisesRegex(ValueError, "existing source"):
            apply_mapping(pd.DataFrame({"x": [1]}), {"X": "missing"})
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            apply_mapping(pd.DataFrame({"x": [1]}), {"X": "x"}, key_fields={"missing"})


if __name__ == "__main__":
    unittest.main()

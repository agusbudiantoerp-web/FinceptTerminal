from __future__ import annotations

import unittest

import pandas as pd

from excel_workbench import _join_quality_summary, _merge_sheets, _validate_join_output


class ExcelJoinControlTests(unittest.TestCase):
    def setUp(self):
        self.left = pd.DataFrame({"Account": ["A", "B", "C"], "Balance": [10, 20, 30]})
        self.right = pd.DataFrame({"Code": ["A", "B", "D"], "Name": ["Alpha", "Beta", "Delta"]})

    def test_one_to_one_join_and_quality_summary(self):
        result = _merge_sheets(self.left, self.right, "Account", "Code", "outer", "one_to_one")
        quality = _join_quality_summary(self.left, self.right, "Account", "Code", result)
        self.assertEqual(len(result), 4)
        self.assertEqual(quality["matched_output_rows"], 2)
        self.assertEqual(quality["left_only_output_rows"], 1)
        self.assertEqual(quality["right_only_output_rows"], 1)
        self.assertEqual(quality["left_unmatched_keys"], 1)
        self.assertEqual(quality["right_unmatched_keys"], 1)

    def test_strict_cardinality_rejects_duplicate_keys(self):
        right = pd.DataFrame({"Code": ["A", "A"], "Name": ["Alpha", "Alias"]})
        with self.assertRaisesRegex(ValueError, "cardinality check failed"):
            _merge_sheets(self.left, right, "Account", "Code", "left", "many_to_one")

    def test_missing_join_keys_are_rejected(self):
        right = pd.DataFrame({"Code": ["A", None], "Name": ["Alpha", "Missing"]})
        with self.assertRaisesRegex(ValueError, "missing values"):
            _merge_sheets(self.left, right, "Account", "Code")

    def test_many_to_many_is_explicitly_permitted(self):
        left = pd.DataFrame({"Key": ["A", "A"], "Value": [1, 2]})
        right = pd.DataFrame({"Key": ["A", "A"], "Label": ["x", "y"]})
        result = _merge_sheets(left, right, "Key", "Key", "inner", "many_to_many")
        self.assertEqual(len(result), 4)

    def test_inputs_are_not_mutated(self):
        left_before, right_before = self.left.copy(deep=True), self.right.copy(deep=True)
        _merge_sheets(self.left, self.right, "Account", "Code")
        pd.testing.assert_frame_equal(self.left, left_before)
        pd.testing.assert_frame_equal(self.right, right_before)


if __name__ == "__main__":
    unittest.main()


class ExcelManyToManyReconciliationTests(unittest.TestCase):
    def test_many_to_many_outer_join_reconciles_cartesian_matches_and_unmatched_rows(self):
        left = pd.DataFrame({"Key": ["A", "A", "B"], "Holding": [10, 20, 30]})
        right = pd.DataFrame({"Key": ["A", "A", "A", "C"], "Sector": ["x", "y", "z", "w"]})
        left_before, right_before = left.copy(deep=True), right.copy(deep=True)
        result = _merge_sheets(left, right, "Key", "Key", "outer", "many_to_many")
        classified = _validate_join_output(result, ["Key", "Holding", "Sector"])
        quality = _join_quality_summary(left, right, "Key", "Key", result)
        self.assertEqual(len(result), 8)
        self.assertEqual(classified, {"both": 6, "left_only": 1, "right_only": 1})
        self.assertEqual(sum(classified.values()), len(result))
        self.assertEqual(quality["left_duplicate_key_rows"], 2)
        self.assertEqual(quality["right_duplicate_key_rows"], 3)
        self.assertEqual(quality["left_unmatched_keys"], 1)
        self.assertEqual(quality["right_unmatched_keys"], 1)
        self.assertEqual(quality["output_rows"], 8)
        pd.testing.assert_frame_equal(left, left_before)
        pd.testing.assert_frame_equal(right, right_before)

    def test_reconciliation_rejects_unclassified_output_rows(self):
        result = _merge_sheets(
            pd.DataFrame({"Key": ["A"]}),
            pd.DataFrame({"Key": ["B"]}),
            "Key", "Key", "outer", "many_to_many",
        )
        result["_merge"] = result["_merge"].astype(object)
        result.loc[0, "_merge"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "counts do not equal"):
            _validate_join_output(result, ["Key"])

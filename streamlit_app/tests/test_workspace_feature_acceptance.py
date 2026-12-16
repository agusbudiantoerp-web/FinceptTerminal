from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from node_editor import execute_workflow, validate_workflow_config
from code_editor import _run_readonly_query
from file_manager import _archive, _safe_name
from ulil_akshare_data import load_china_equities, normalize_china_equity_payload


class NodeEditorAcceptanceTests(unittest.TestCase):
    def test_workflow_runs_ordered_nodes_without_mutating_source(self):
        source = pd.DataFrame({"sector": ["A", "A", "B"], "revenue": [10, 20, 5], "cost": [4, 8, 2]})
        before = source.copy(deep=True)
        result, log = execute_workflow(source, [
            {"operation": "Create calculated column", "left": "revenue", "right": "cost",
             "operator": "subtract", "new_column": "profit"},
            {"operation": "Filter rows", "column": "profit", "operator": "greater than", "value": 5},
            {"operation": "Sort rows", "column": "profit", "ascending": False},
        ])
        self.assertEqual(result["profit"].tolist(), [12, 6])
        self.assertEqual(len(log), 4)
        pd.testing.assert_frame_equal(source, before)

    def test_workflow_rejects_unknown_nodes_and_nonfinite_filter(self):
        with self.assertRaisesRegex(ValueError, "unsupported operation"):
            validate_workflow_config({"format": "ulil-workflow-v1", "name": "bad",
                                      "operations": [{"operation": "Run Python"}]})
        source = pd.DataFrame({"x": [1, 2]})
        with self.assertRaisesRegex(ValueError, "finite"):
            execute_workflow(source, [{"operation": "Filter rows", "column": "x",
                                       "operator": "greater than", "value": float("inf")}])


class ReadOnlyCodeEditorAcceptanceTests(unittest.TestCase):
    def test_select_and_cte_queries_return_data(self):
        tables = {"prices": pd.DataFrame({"symbol": ["AAA", "BBB"], "close": [10, 20]})}
        result = _run_readonly_query(tables, "WITH selected AS (SELECT * FROM prices) SELECT symbol, close FROM selected ORDER BY close DESC")
        self.assertEqual(result["symbol"].tolist(), ["BBB", "AAA"])

    def test_mutating_and_multistatement_queries_are_rejected(self):
        tables = {"prices": pd.DataFrame({"close": [10]})}
        for query in ("DELETE FROM prices", "DROP TABLE prices", "SELECT 1; SELECT 2"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                _run_readonly_query(tables, query)


class FileManagerAcceptanceTests(unittest.TestCase):
    def test_archive_uses_safe_basenames_and_preserves_payload(self):
        payload = _archive({"folder/report.csv": b"a,b\n1,2\n"})
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(archive.namelist(), ["report.csv"])
            self.assertEqual(archive.read("report.csv"), b"a,b\n1,2\n")

    def test_safe_name_rejects_empty_names_and_strips_path_components(self):
        self.assertEqual(_safe_name("../../results.csv"), "results.csv")
        for name in ("", ".", "..", "///"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _safe_name(name)


class AkshareProviderAcceptanceTests(unittest.TestCase):
    def test_provider_payload_is_normalized_and_nonfinite_values_removed(self):
        frame = normalize_china_equity_payload({"data": {"diff": [
            {"f12": "600000", "f14": "Example Bank", "f2": "10.5", "f3": "1.2",
             "f4": "0.1", "f5": "100", "f6": "1000", "f9": "5", "f15": "11",
             "f16": "9", "f17": "10", "f18": "10.4", "f20": "inf", "f21": "500",
             "f23": "1.1"},
            {"f12": "", "f14": "Missing code", "f2": "10"},
        ]}})
        self.assertEqual(frame["Code"].tolist(), ["600000"])
        self.assertTrue(pd.isna(frame.iloc[0]["Market cap"]))
        self.assertEqual(frame.iloc[0]["Last"], 10.5)

    def test_provider_payload_shape_and_empty_data_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "data.diff"):
            normalize_china_equity_payload({"data": []})
        with self.assertRaisesRegex(ValueError, "no valid"):
            normalize_china_equity_payload({"data": {"diff": [{"f12": "", "f14": "X"}]}})

    def test_provider_bounds_are_checked_before_network(self):
        with patch("ulil_akshare_data.requests.get") as get:
            for page_size, sort_field in ((10, "f3"), (100, "f99"), (True, "f3")):
                with self.subTest(page_size=page_size, sort_field=sort_field), self.assertRaises(ValueError):
                    load_china_equities(page_size, sort_field)
            get.assert_not_called()

    def test_provider_redirects_are_blocked(self):
        class Response:
            status_code = 301

        with patch("ulil_akshare_data.requests.get", return_value=Response()):
            with self.assertRaisesRegex(RuntimeError, "redirects are blocked"):
                load_china_equities(100, "f3")


if __name__ == "__main__":
    unittest.main()

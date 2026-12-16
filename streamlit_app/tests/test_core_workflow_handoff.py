from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core_workflow_handoff import (consume_dataset_handoff, publish_dataset_handoff,
                                   get_dataset_handoff_provenance)


class CoreWorkflowHandoffTests(unittest.TestCase):
    def test_mapping_dataset_can_be_published_to_excel_and_report(self):
        source = pd.DataFrame({"symbol": ["BBCA.JK"], "close": [9000.0]})
        state = {}
        result = publish_dataset_handoff(state, source, "validated OHLCV")
        self.assertEqual(set(result), {"excel", "report"})
        for destination in ("excel", "report"):
            frame, label = consume_dataset_handoff(state, destination)
            self.assertEqual(label, "validated OHLCV")
            pd.testing.assert_frame_equal(frame, source)

    def test_handoff_isolated_from_source_and_consumer(self):
        source = pd.DataFrame({"value": [1, 2]})
        state = {}
        publish_dataset_handoff(state, source, "sample", ("excel",))
        source.loc[0, "value"] = 99
        frame, _ = consume_dataset_handoff(state, "excel")
        frame.loc[0, "value"] = 77
        again, _ = consume_dataset_handoff(state, "excel")
        self.assertEqual(int(again.loc[0, "value"]), 1)

    def test_rejects_empty_duplicate_and_unknown_destinations(self):
        state = {}
        with self.assertRaisesRegex(ValueError, "non-empty"):
            publish_dataset_handoff(state, pd.DataFrame(), "empty")
        duplicate = pd.DataFrame([[1, 2]], columns=["x", "x"])
        with self.assertRaisesRegex(ValueError, "unique"):
            publish_dataset_handoff(state, duplicate, "duplicate")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            publish_dataset_handoff(state, pd.DataFrame({"x": [1]}), "sample", ("mcp",))

    def test_handoff_manifest_tracks_fingerprint_and_provenance(self):
        frame = pd.DataFrame({"symbol": ["BBCA.JK"], "close": [9000.0]})
        state = {}
        publish_dataset_handoff(state, frame, "mapped.csv", ("excel",),
                                {"workflow": "Data Mapping", "mapping_fingerprint": "abc123"})
        manifest = get_dataset_handoff_provenance(state, "excel")
        self.assertEqual(manifest["row_count"], 1)
        self.assertEqual(manifest["column_count"], 2)
        self.assertEqual(len(manifest["dataset_sha256"]), 64)
        self.assertEqual(manifest["provenance"]["mapping_fingerprint"], "abc123")
        self.assertEqual(get_dataset_handoff_provenance(state, "report"), {})

    def test_handoff_rejects_non_finite_or_oversized_provenance(self):
        frame = pd.DataFrame({"value": [1]})
        with self.assertRaisesRegex(ValueError, "finite JSON"):
            publish_dataset_handoff({}, frame, "sample", ("excel",), {"bad": float("nan")})
        with self.assertRaisesRegex(ValueError, "20 KB"):
            publish_dataset_handoff({}, frame, "sample", ("excel",), {"large": "x" * 21000})

    def test_missing_handoff_is_non_destructive(self):
        state = {}
        self.assertIsNone(consume_dataset_handoff(state, "report"))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            consume_dataset_handoff(state, "unknown")


if __name__ == "__main__":
    unittest.main()

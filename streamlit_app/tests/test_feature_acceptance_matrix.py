from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = ROOT / "streamlit_app" / "feature_acceptance_matrix.json"
EXPECTED_GROUPS = {
    "markets", "trading", "portfolio_risk", "research_intelligence", "data_workspace"
}


class FeatureAcceptanceMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        cls.features = cls.matrix["features"]

    def test_matrix_covers_exactly_48_unique_features_in_five_groups(self):
        self.assertEqual(len(self.features), 48)
        ids = [item["id"] for item in self.features]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({item["group"] for item in self.features}, EXPECTED_GROUPS)

    def test_every_existing_evidence_reference_resolves_to_a_test_file(self):
        missing = []
        for feature in self.features:
            for relative in feature["test_files"]:
                if not (ROOT / relative).is_file():
                    missing.append((feature["id"], relative))
        self.assertEqual(missing, [], f"Acceptance evidence paths do not exist: {missing}")

    def test_features_without_dedicated_acceptance_evidence_remain_explicit_gaps(self):
        for feature in self.features:
            with self.subTest(feature=feature["id"]):
                if feature["test_files"]:
                    self.assertEqual(feature["acceptance_status"], "existing_test_evidence")
                    self.assertIsNone(feature["gap"])
                else:
                    self.assertEqual(feature["acceptance_status"], "gap_no_dedicated_test")
                    self.assertTrue(feature["gap"])


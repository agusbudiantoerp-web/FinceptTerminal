from __future__ import annotations

import unittest

from parity import load_feature_catalog


class FinceptParityInventoryTests(unittest.TestCase):
    def test_upstream_inventory_is_loaded_with_stable_identifiers(self):
        frame = load_feature_catalog()
        self.assertGreaterEqual(len(frame), 48)
        self.assertIn("id", frame.columns)
        self.assertTrue(frame["id"].astype(str).str.len().gt(0).all())
        self.assertEqual(frame["id"].nunique(), len(frame))

    def test_mapping_and_completion_are_distinct_statuses(self):
        frame = load_feature_catalog()
        self.assertTrue(set(frame["ulil_status"].dropna()).issubset({"complete", "partial", "missing"}))
        # A registered route is only mapped coverage; it must not silently
        # become a claim of complete native Fincept workflow parity.
        mapped = frame["ulil_status"].isin(["complete", "partial"])
        self.assertGreater(int(mapped.sum()), 0)
        self.assertIn("mapping_note", frame.columns)
        self.assertTrue(frame.loc[mapped, "mapping_note"].str.len().gt(0).all())


if __name__ == "__main__":
    unittest.main()

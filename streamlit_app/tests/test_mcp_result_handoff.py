from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_servers import _mcp_result_to_frame


class MCPResultHandoffTests(unittest.TestCase):
    def test_normalizes_structured_object_and_list(self):
        one = _mcp_result_to_frame({"structuredContent": {"symbol": "BBCA.JK", "quote": {"close": 9000}}})
        self.assertEqual(one.loc[0, "quote.close"], 9000)
        many = _mcp_result_to_frame({"structuredContent": [{"id": 1}, {"id": 2}]})
        self.assertEqual(many["id"].tolist(), [1, 2])

    def test_parses_text_json_and_preserves_plain_text(self):
        parsed = _mcp_result_to_frame({"content": [{"type": "text", "text": '[{"ticker":"BBCA.JK"}]'}]})
        self.assertEqual(parsed.loc[0, "ticker"], "BBCA.JK")
        plain = _mcp_result_to_frame({"content": [{"type": "text", "text": "status: ready"}]})
        self.assertEqual(plain.loc[0, "text"], "status: ready")

    def test_rejects_oversized_and_non_tabular_payloads(self):
        with self.assertRaisesRegex(ValueError, "2 MB"):
            _mcp_result_to_frame({"structuredContent": {"payload": "x" * 2_000_001}})
        with self.assertRaisesRegex(ValueError, "10,000-row"):
            _mcp_result_to_frame({"structuredContent": [{"x": 1}] * 10_001})


if __name__ == "__main__":
    unittest.main()

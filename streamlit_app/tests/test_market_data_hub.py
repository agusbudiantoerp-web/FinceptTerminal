from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_data_hub import normalize_uploaded_history


class UploadedMarketHistoryTests(unittest.TestCase):
    def test_normalizes_valid_multi_symbol_rows(self):
        source = pd.DataFrame([
            {"date": "2026-01-02", "symbol": "bbca.jk", "open": 100, "high": 110, "low": 95, "close": 105, "volume": 1000},
            {"date": "2026-01-02", "symbol": "AAPL", "open": 200, "high": 205, "low": 198, "close": 203, "volume": 2000},
        ])
        bars, diagnostics = normalize_uploaded_history(source)
        self.assertEqual(set(bars["Symbol"]), {"BBCA.JK", "AAPL"})
        self.assertEqual(len(bars), 2)
        self.assertEqual(diagnostics.iloc[0]["Status"], "OK")
        self.assertIn("Adj Close", bars.columns)

    def test_rejects_invalid_ohlc_and_keeps_valid_rows(self):
        source = pd.DataFrame([
            {"date": "2026-01-02", "symbol": "GOOD", "open": 100, "high": 110, "low": 95, "close": 105},
            {"date": "2026-01-03", "symbol": "BAD", "open": 100, "high": 90, "low": 95, "close": 105},
        ])
        bars, diagnostics = normalize_uploaded_history(source)
        self.assertEqual(bars["Symbol"].tolist(), ["GOOD"])
        self.assertEqual(diagnostics.iloc[0]["Status"], "PARTIAL")
        self.assertIn("rejected invalid rows: 1", diagnostics.iloc[0]["Message"])

    def test_removes_duplicate_symbol_timestamp(self):
        row = {"date": "2026-01-02", "symbol": "TEST", "open": 100, "high": 110, "low": 95, "close": 105}
        bars, diagnostics = normalize_uploaded_history(pd.DataFrame([row, row]))
        self.assertEqual(len(bars), 1)
        self.assertIn("duplicate rows removed: 1", diagnostics.iloc[0]["Message"])

    def test_requires_ohlc_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            normalize_uploaded_history(pd.DataFrame([{"date": "2026-01-02", "close": 100}]))


if __name__ == "__main__":
    unittest.main()

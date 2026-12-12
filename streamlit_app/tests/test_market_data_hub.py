from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_data_hub import normalize_history, normalize_uploaded_history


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

    def test_rejects_negative_uploaded_volume(self):
        source = pd.DataFrame([
            {"date": "2026-01-02", "symbol": "GOOD", "open": 100, "high": 110, "low": 95, "close": 105, "volume": 10},
            {"date": "2026-01-03", "symbol": "BAD", "open": 100, "high": 110, "low": 95, "close": 105, "volume": -1},
        ])
        bars, diagnostics = normalize_uploaded_history(source)
        self.assertEqual(bars["Symbol"].tolist(), ["GOOD"])
        self.assertIn("rejected invalid rows: 1", diagnostics.iloc[0]["Message"])

    def test_requires_ohlc_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            normalize_uploaded_history(pd.DataFrame([{"date": "2026-01-02", "close": 100}]))


class ProviderMarketHistoryTests(unittest.TestCase):
    def _history(self, rows):
        return pd.DataFrame(rows, index=pd.date_range("2026-01-01", periods=len(rows), freq="D"))

    def test_rejects_rows_with_missing_open_high_or_low(self):
        source = self._history([
            {"Open": 100, "High": 110, "Low": 95, "Close": 105, "Volume": 1000},
            {"Open": None, "High": 110, "Low": 95, "Close": 105, "Volume": 1000},
        ])
        normalized = normalize_history(source, "TEST")
        self.assertEqual(len(normalized), 1)

    def test_rejects_nonpositive_ohlc_and_negative_volume(self):
        source = self._history([
            {"Open": 100, "High": 110, "Low": 95, "Close": 105, "Volume": 1000},
            {"Open": 100, "High": 110, "Low": 95, "Close": 105, "Volume": -1},
            {"Open": 0, "High": 110, "Low": 0, "Close": 105, "Volume": 1000},
        ])
        normalized = normalize_history(source, "TEST")
        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized.iloc[0]["Close"], 105)

    def test_raises_when_all_provider_rows_fail_ohlcv_checks(self):
        source = self._history([
            {"Open": 100, "High": 90, "Low": 95, "Close": 105, "Volume": 1000},
        ])
        with self.assertRaisesRegex(ValueError, "no valid positive and internally consistent OHLCV"):
            normalize_history(source, "TEST")


if __name__ == "__main__":
    unittest.main()

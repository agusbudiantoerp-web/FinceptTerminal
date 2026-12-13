import os
import tempfile
import unittest
import pandas as pd
from streamlit_app.market_data_warehouse import normalize_ohlcv, ingest_bars, read_bars, ingest_quotes, read_quotes

class WarehouseQueryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.temp.name, "market.sqlite3")
        frame = pd.DataFrame([
            {"Date": "2026-01-01", "Open": 10, "High": 12, "Low": 9, "Close": 11, "Volume": 100},
            {"Date": "2026-01-02", "Open": 11, "High": 13, "Low": 10, "Close": 12, "Volume": 120},
            {"Date": "2026-01-03", "Open": 12, "High": 14, "Low": 11, "Close": 13, "Volume": 130},
        ])
        ingest_bars(normalize_ohlcv(frame, "AAPL", "1d"), self.db)
        ingest_bars(normalize_ohlcv(frame, "MSFT", "1d"), self.db)

    def tearDown(self):
        self.temp.cleanup()

    def test_bounded_date_filtered_query(self):
        result = read_bars(["AAPL"], "1d", self.db, start="2026-01-02", end="2026-01-03", limit=1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["symbol"], "AAPL")
        self.assertIn("2026-01-03", result.iloc[0]["timestamp"])

    def test_query_rejects_bad_dates_limits_and_reversed_range(self):
        with self.assertRaisesRegex(ValueError, "date is invalid"):
            read_bars(["AAPL"], path=self.db, start="not-a-date")
        with self.assertRaisesRegex(ValueError, "must not be after"):
            read_bars(["AAPL"], path=self.db, start="2026-01-03", end="2026-01-01")
        with self.assertRaisesRegex(ValueError, "row limit"):
            read_bars(["AAPL"], path=self.db, limit=0)

    def test_empty_symbol_filter_returns_empty_without_full_table_scan(self):
        self.assertTrue(read_bars([], path=self.db).empty)
        self.assertTrue(read_quotes([], path=self.db).empty)

    def test_quote_history_reader_filters_and_limits(self):
        quotes = pd.DataFrame([
            {"Symbol": "AAPL", "Timestamp UTC": "2026-01-01T00:00:00Z", "Last": 10, "Provider": "Mock"},
            {"Symbol": "MSFT", "Timestamp UTC": "2026-01-01T00:00:00Z", "Last": 20, "Provider": "Mock"},
        ])
        ingest_quotes(quotes, self.db)
        result = read_quotes(["MSFT"], self.db, limit=1)
        self.assertEqual(result["symbol"].tolist(), ["MSFT"])

if __name__ == "__main__":
    unittest.main()

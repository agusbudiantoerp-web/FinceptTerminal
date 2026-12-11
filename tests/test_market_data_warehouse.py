import os
import tempfile
import unittest
import pandas as pd
from streamlit_app.market_data_warehouse import (
    normalize_ohlcv, ingest_bars, read_bars, ingest_quotes, store_inventory
)


class MarketDataWarehouseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.temp.name, "market.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def sample(self):
        return pd.DataFrame([
            {"Date": "2026-01-01", "Open": 10, "High": 12, "Low": 9, "Close": 11, "Volume": 100},
            {"Date": "2026-01-02", "Open": 11, "High": 13, "Low": 10, "Close": 12, "Volume": 120},
        ])

    def test_normalize_ohlcv_and_sort(self):
        result = normalize_ohlcv(self.sample(), "aapl", "1d")
        self.assertEqual(list(result.columns), ["symbol", "interval", "timestamp", "open", "high", "low", "close", "volume", "provider"])
        self.assertEqual(result.iloc[0]["symbol"], "AAPL")
        self.assertEqual(len(result), 2)

    def test_invalid_ohlc_range_removed(self):
        frame = self.sample()
        frame.loc[0, "High"] = 8
        result = normalize_ohlcv(frame, "AAPL", "1d")
        self.assertEqual(len(result), 1)

    def test_ingest_is_idempotent_by_symbol_interval_timestamp(self):
        clean = normalize_ohlcv(self.sample(), "AAPL", "1d")
        ingest_bars(clean, self.db)
        ingest_bars(clean, self.db)
        self.assertEqual(len(read_bars(["AAPL"], "1d", self.db)), 2)

    def test_read_filters_symbols(self):
        ingest_bars(normalize_ohlcv(self.sample(), "AAPL", "1d"), self.db)
        ingest_bars(normalize_ohlcv(self.sample(), "MSFT", "1d"), self.db)
        self.assertEqual(set(read_bars(["MSFT"], path=self.db)["symbol"]), {"MSFT"})

    def test_quote_archive(self):
        frame = pd.DataFrame([{"Symbol":"AAPL","Timestamp UTC":"2026-01-01T00:00:00Z","Last":10,"Provider":"Mock","Change":1,"Change %":10,"Volume":100}])
        self.assertEqual(ingest_quotes(frame, self.db), 1)
        bars, quotes = store_inventory(self.db)
        self.assertEqual(len(quotes), 1)
        self.assertEqual(quotes.iloc[0]["snapshots"], 1)

    def test_missing_ohlc_columns_rejected(self):
        with self.assertRaises(ValueError):
            normalize_ohlcv(pd.DataFrame([{"Date":"2026-01-01","Close":10}]), "AAPL", "1d")


if __name__ == "__main__":
    unittest.main()

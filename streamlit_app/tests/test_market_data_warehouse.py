import tempfile
import unittest
from pathlib import Path

import pandas as pd

from streamlit_app.market_data_warehouse import (
    BAR_COLUMNS,
    build_warehouse_quality_report,
    ingest_bars,
    ingest_quotes,
    normalize_ohlcv,
    read_bars,
    store_inventory,
    warehouse_integrity_check,
)


class MarketDataWarehouseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "market.sqlite3")

    def tearDown(self):
        self.tmp.cleanup()

    def sample(self):
        return pd.DataFrame({
            "Date": ["2026-01-01", "2026-01-02"],
            "Open": [100.0, 101.0],
            "High": [105.0, 106.0],
            "Low": [99.0, 100.0],
            "Close": [103.0, 104.0],
            "Volume": [1000, 1200],
        })

    def test_normalize_ohlcv_and_store_roundtrip(self):
        clean = normalize_ohlcv(self.sample(), " aapl ", "1d", "Yahoo")
        self.assertEqual(list(clean.columns), BAR_COLUMNS)
        self.assertEqual(clean["symbol"].unique().tolist(), ["AAPL"])
        self.assertEqual(ingest_bars(clean, self.db), 2)
        stored = read_bars(["AAPL"], "1d", self.db)
        self.assertEqual(len(stored), 2)
        self.assertAlmostEqual(float(stored.iloc[-1]["close"]), 104.0)


    def test_identical_bar_upsert_is_idempotent_and_changed_values_update(self):
        clean = normalize_ohlcv(self.sample(), "AAPL", "1d", "Yahoo")
        self.assertEqual(ingest_bars(clean, self.db), 2)
        self.assertEqual(ingest_bars(clean.copy(), self.db), 0)
        changed = clean.copy()
        changed.loc[0, "close"] = 103.5
        changed.loc[0, "high"] = 105.0
        self.assertEqual(ingest_bars(changed, self.db), 1)
        stored = read_bars(["AAPL"], "1d", self.db)
        self.assertAlmostEqual(float(stored.iloc[0]["close"]), 103.5)

    def test_normalize_rejects_blank_instrument_identity(self):
        with self.assertRaisesRegex(ValueError, "symbol"):
            normalize_ohlcv(self.sample(), " ", "1d")

    def test_normalize_filters_nonfinite_prices(self):
        frame = self.sample()
        frame.loc[0, "Close"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_ohlcv(frame, "AAPL", "1d")

    def test_ingest_rejects_duplicate_keys_and_invalid_ohlc(self):
        clean = normalize_ohlcv(self.sample(), "AAPL", "1d")
        duplicate = pd.concat([clean, clean.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ingest_bars(duplicate, self.db)
        invalid = clean.copy()
        invalid.loc[0, "high"] = 1.0
        with self.assertRaisesRegex(ValueError, "range"):
            ingest_bars(invalid, self.db)

    def test_quote_ingestion_skips_bad_identity_price_and_volume(self):
        quotes = pd.DataFrame([
            {"Symbol": "AAPL", "Timestamp UTC": "2026-01-01T00:00:00Z", "Last": 100, "Provider": "Yahoo", "Volume": 50},
            {"Symbol": "MSFT", "Timestamp UTC": "2026-01-01T00:00:00Z", "Last": float("inf"), "Provider": "Yahoo", "Volume": 50},
            {"Symbol": " ", "Timestamp UTC": "2026-01-01T00:00:00Z", "Last": 100, "Provider": "Yahoo", "Volume": 50},
            {"Symbol": "NVDA", "Timestamp UTC": "2026-01-01T00:00:00Z", "Last": 100, "Provider": "Yahoo", "Volume": -1},
        ])
        self.assertEqual(ingest_quotes(quotes, self.db), 1)
        with self.assertRaises(ValueError):
            ingest_quotes(pd.DataFrame([{"Symbol": "A", "Timestamp UTC": "x", "Last": 1}]), self.db)

    def test_quality_report_flags_large_return_and_time_gap(self):
        frame = normalize_ohlcv(self.sample(), "AAPL", "1d")
        frame.loc[1, "timestamp"] = "2026-01-05T00:00:00.000000Z"
        frame.loc[1, "close"] = 200.0
        report = build_warehouse_quality_report(frame)
        self.assertGreaterEqual(int(report.iloc[0]["Return Outliers"]), 1)
        self.assertGreaterEqual(int(report.iloc[0]["Estimated Gaps"]), 1)

    def test_integrity_and_inventory_after_ingestion(self):
        ingest_bars(normalize_ohlcv(self.sample(), "AAPL", "1d"), self.db)
        integrity = warehouse_integrity_check(self.db)
        self.assertEqual(integrity["SQLite quick_check"], "ok")
        bars, quotes = store_inventory(self.db)
        self.assertEqual(int(bars.iloc[0]["rows"]), 2)
        self.assertTrue(quotes.empty)


if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import unittest
import pandas as pd
from streamlit_app.market_data_warehouse import (
    normalize_ohlcv, ingest_bars, read_bars, ingest_quotes, store_inventory, build_warehouse_quality_report, warehouse_integrity_check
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


    def test_quality_report_flags_gap_and_large_return(self):
        frame = pd.DataFrame([
            {"Date":"2026-01-01","Open":10,"High":11,"Low":9,"Close":10,"Volume":100},
            {"Date":"2026-01-04","Open":20,"High":22,"Low":19,"Close":21,"Volume":120},
        ])
        clean = normalize_ohlcv(frame, "AAPL", "1d")
        report = build_warehouse_quality_report(clean).iloc[0]
        self.assertGreater(report["Estimated Gaps"], 0)
        self.assertEqual(report["Return Outliers"], 1)
        self.assertIn("TIME_GAPS", report["Quality Status"])
        self.assertIn("LARGE_RETURN", report["Quality Status"])

    def test_quality_report_handles_empty_input(self):
        report = build_warehouse_quality_report(pd.DataFrame())
        self.assertTrue(report.empty)
        self.assertIn("Quality Status", report.columns)

    def test_sqlite_integrity_check_reports_counts(self):
        clean = normalize_ohlcv(self.sample(), "AAPL", "1d")
        ingest_bars(clean, self.db)
        result = warehouse_integrity_check(self.db)
        self.assertEqual(result["SQLite quick_check"], "ok")
        self.assertEqual(result["OHLCV rows"], "2")
        self.assertEqual(result["Foreign-key check"], "PASS")


if __name__ == "__main__":
    unittest.main()


    def test_normalize_rejects_duplicate_normalized_columns_and_boolean_prices(self):
        duplicate = pd.DataFrame([["2026-01-01", 10, 12, 9, 11, 100, 12]],
                                 columns=["Date", "Open", "High", "Low", "Close", "Volume", " open "])
        with self.assertRaisesRegex(ValueError, "unique"):
            normalize_ohlcv(duplicate, "AAPL", "1d")
        boolean = self.sample()
        boolean.loc[0, "Open"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            normalize_ohlcv(boolean, "AAPL", "1d")

    def test_ingest_rejects_boolean_values_and_invalid_timestamps(self):
        clean = normalize_ohlcv(self.sample(), "AAPL", "1d")
        clean.loc[0, "close"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            ingest_bars(clean, self.db)
        clean = normalize_ohlcv(self.sample(), "AAPL", "1d")
        clean.loc[0, "timestamp"] = "not-a-date"
        with self.assertRaisesRegex(ValueError, "timestamps"):
            ingest_bars(clean, self.db)

    def test_quote_archive_rejects_boolean_price_and_invalid_timestamp(self):
        boolean_price = pd.DataFrame([{"Symbol":"AAPL","Timestamp UTC":"2026-01-01T00:00:00Z","Last":True,"Provider":"Mock"}])
        self.assertEqual(ingest_quotes(boolean_price, self.db), 0)
        invalid_date = pd.DataFrame([{"Symbol":"AAPL","Timestamp UTC":"bad-date","Last":10,"Provider":"Mock"}])
        self.assertEqual(ingest_quotes(invalid_date, self.db), 0)


    def test_archive_market_feed_snapshot_to_quote_warehouse(self):
        quotes = pd.DataFrame([
            {"Symbol": "AAPL", "Provider": "Yahoo Finance", "Last": 190.5,
             "Change": 1.5, "Change %": 0.79, "Volume": 1000,
             "Timestamp UTC": "2026-12-13T09:30:00Z", "Status": "FRESH"},
            {"Symbol": "MSFT", "Provider": "Yahoo Finance", "Last": float("nan"),
             "Change": float("nan"), "Change %": float("nan"), "Volume": float("nan"),
             "Timestamp UTC": "—", "Status": "UNAVAILABLE"},
        ])
        self.assertEqual(archive_feed_snapshot(quotes, self.db), 1)
        stored = read_quotes(["AAPL", "MSFT"], self.db)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored.iloc[0]["symbol"], "AAPL")
        self.assertEqual(stored.iloc[0]["provider"], "Yahoo Finance")
        self.assertAlmostEqual(float(stored.iloc[0]["last"]), 190.5)

    def test_archive_market_feed_rejects_malformed_valid_quote(self):
        quotes = pd.DataFrame([{
            "Symbol": "AAPL", "Provider": "Yahoo Finance", "Last": float("inf"),
            "Timestamp UTC": "2026-12-13T09:30:00Z",
        }])
        with self.assertRaisesRegex(ValueError, "finite positive price"):
            archive_feed_snapshot(quotes, self.db)

    def test_archive_market_feed_is_idempotent_on_same_provider_timestamp_key(self):
        quotes = pd.DataFrame([{
            "Symbol": "AAPL", "Provider": "Yahoo Finance", "Last": 190.5,
            "Timestamp UTC": "2026-12-13T09:30:00Z",
        }])
        archive_feed_snapshot(quotes, self.db)
        archive_feed_snapshot(quotes, self.db)
        stored = read_quotes(["AAPL"], self.db)
        self.assertEqual(len(stored), 1)

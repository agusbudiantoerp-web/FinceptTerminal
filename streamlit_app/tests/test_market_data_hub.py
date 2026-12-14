from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_data_hub import (normalize_history, normalize_uploaded_history, build_close_matrix, normalize_performance, calculate_cross_asset_risk, annualization_for_interval, summarize_market_data_health)



class MarketHistoryWarehouseBridgeTests(unittest.TestCase):
    def test_archives_multi_symbol_history_into_shared_warehouse(self):
        import tempfile
        from pathlib import Path
        from market_data_hub import archive_market_history_to_warehouse
        from market_data_warehouse import read_bars
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "market.sqlite3")
            bars = pd.DataFrame([
                {"Date":"2026-01-02","Symbol":"AAA","Open":100,"High":110,"Low":95,"Close":105,"Volume":1000},
                {"Date":"2026-01-03","Symbol":"AAA","Open":105,"High":112,"Low":103,"Close":110,"Volume":1200},
                {"Date":"2026-01-02","Symbol":"BBB","Open":50,"High":55,"Low":48,"Close":53,"Volume":2000},
            ])
            result = archive_market_history_to_warehouse(bars, "1d", path=db)
            self.assertEqual(result["instruments"], 2)
            self.assertEqual(result["bars_validated"], 3)
            self.assertEqual(result["rows_inserted_or_updated"], 3)
            stored = read_bars(["AAA", "BBB"], "1d", path=db)
            self.assertEqual(len(stored), 3)
            self.assertEqual(set(stored["provider"]), {"Yahoo Finance"})

    def test_archive_is_idempotent_and_rejects_empty_history(self):
        import tempfile
        from pathlib import Path
        from market_data_hub import archive_market_history_to_warehouse
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "market.sqlite3")
            bars = pd.DataFrame([{"Date":"2026-01-02","Symbol":"AAA","Open":100,"High":110,"Low":95,"Close":105}])
            first = archive_market_history_to_warehouse(bars, "1d", path=db)
            second = archive_market_history_to_warehouse(bars, "1d", path=db)
            self.assertEqual(first["rows_inserted_or_updated"], 1)
            self.assertEqual(second["rows_inserted_or_updated"], 0)
            with self.assertRaisesRegex(ValueError, "no market bars"):
                archive_market_history_to_warehouse(pd.DataFrame(), "1d", path=db)


class MappedOHLCVWarehouseHandoffTests(unittest.TestCase):
    def test_converts_target_schema_to_warehouse_columns(self):
        from market_data_hub import prepare_mapped_ohlcv_for_warehouse
        mapped = pd.DataFrame([{
            "symbol": "bbca.jk", "timestamp": "2026-01-02", "open": 100,
            "high": 110, "low": 95, "close": 105, "volume": 1000,
            "__ulil_target_schema": "OHLCV",
        }])
        result = prepare_mapped_ohlcv_for_warehouse(mapped)
        self.assertEqual(result.columns.tolist(), ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"])
        self.assertEqual(result.loc[0, "Symbol"], "BBCA.JK")
        self.assertEqual(result.loc[0, "Close"], 105)

    def test_blocks_invalid_ohlcv_and_duplicate_keys(self):
        from market_data_hub import prepare_mapped_ohlcv_for_warehouse
        invalid = pd.DataFrame([{
            "symbol": "AAA", "timestamp": "2026-01-02", "open": 100,
            "high": 90, "low": 95, "close": 105, "volume": 100,
        }])
        with self.assertRaisesRegex(ValueError, "invalid row"):
            prepare_mapped_ohlcv_for_warehouse(invalid)
        duplicate = pd.DataFrame([{
            "symbol": "AAA", "timestamp": "2026-01-02", "open": 100,
            "high": 110, "low": 95, "close": 105, "volume": 100,
        }] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare_mapped_ohlcv_for_warehouse(duplicate)

    def test_rejects_missing_required_fields(self):
        from market_data_hub import prepare_mapped_ohlcv_for_warehouse
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            prepare_mapped_ohlcv_for_warehouse(pd.DataFrame([{"symbol": "AAA"}]))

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

    def test_rejects_nonfinite_ohlc_and_volume_with_accurate_diagnostics(self):
        source = pd.DataFrame([
            {"date": "2026-01-02", "symbol": "GOOD", "open": 100, "high": 110, "low": 95, "close": 105, "volume": 10},
            {"date": "2026-01-03", "symbol": "BAD_PRICE", "open": 100, "high": float("inf"), "low": 95, "close": 105, "volume": 10},
            {"date": "2026-01-04", "symbol": "BAD_VOLUME", "open": 100, "high": 110, "low": 95, "close": 105, "volume": float("inf")},
        ])
        bars, diagnostics = normalize_uploaded_history(source)
        self.assertEqual(bars["Symbol"].tolist(), ["GOOD"])
        self.assertIn("rejected invalid rows: 2", diagnostics.iloc[0]["Message"])
        self.assertEqual(diagnostics.iloc[0]["Status"], "PARTIAL")

    def test_rejects_boolean_values_in_uploaded_numeric_columns(self):
        source = pd.DataFrame([
            {"date": "2026-01-02", "symbol": "GOOD", "open": 100, "high": 110, "low": 95, "close": 105, "volume": 10},
            {"date": "2026-01-03", "symbol": "BAD_OHLC", "open": True, "high": 110, "low": 95, "close": 105, "volume": 10},
            {"date": "2026-01-04", "symbol": "BAD_VOLUME", "open": 100, "high": 110, "low": 95, "close": 105, "volume": True},
            {"date": "2026-01-05", "symbol": "BAD_ADJ", "open": 100, "high": 110, "low": 95, "close": 105, "adj_close": False},
        ])
        bars, diagnostics = normalize_uploaded_history(source)
        self.assertEqual(bars["Symbol"].tolist(), ["GOOD"])
        self.assertIn("rejected invalid rows: 3", diagnostics.iloc[0]["Message"])
        self.assertEqual(diagnostics.iloc[0]["Status"], "PARTIAL")

    def test_invalid_adjusted_close_is_included_in_rejected_row_count(self):
        source = pd.DataFrame([
            {"date": "2026-01-02", "symbol": "GOOD", "open": 100, "high": 110, "low": 95, "close": 105, "adj_close": 104},
            {"date": "2026-01-03", "symbol": "BAD_ADJ", "open": 100, "high": 110, "low": 95, "close": 105, "adj_close": float("inf")},
        ])
        bars, diagnostics = normalize_uploaded_history(source)
        self.assertEqual(bars["Symbol"].tolist(), ["GOOD"])
        self.assertIn("rejected invalid rows: 1", diagnostics.iloc[0]["Message"])
        self.assertEqual(diagnostics.iloc[0]["Status"], "PARTIAL")

    def test_requires_ohlc_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            normalize_uploaded_history(pd.DataFrame([{"date": "2026-01-02", "close": 100}]))

    def test_rejects_null_symbol_instead_of_creating_nan_ticker(self):
        source = pd.DataFrame([{"date": "2026-01-02", "symbol": None,
            "open": 100, "high": 110, "low": 95, "close": 105}])
        with self.assertRaisesRegex(ValueError, "No valid OHLCV"):
            normalize_uploaded_history(source)

    def test_rejects_duplicate_normalized_headers(self):
        source = pd.DataFrame([["2026-01-02", 100, 110, 95, 105, 100]],
            columns=["date", "open", "high", "low", "close", " Open "])
        with self.assertRaisesRegex(ValueError, "duplicate columns"):
            normalize_uploaded_history(source)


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

    def test_rejects_invalid_provider_timestamps(self):
        source = pd.DataFrame(
            [{"Open": 100, "High": 110, "Low": 95, "Close": 105}],
            index=["not-a-date"],
        )
        with self.assertRaisesRegex(ValueError, "invalid timestamps"):
            normalize_history(source, "TEST")


class CrossAssetRiskTests(unittest.TestCase):

    def test_interval_annualization_matches_selected_bar_frequency(self):
        self.assertEqual(annualization_for_interval("1d"), 252)
        self.assertEqual(annualization_for_interval("1wk"), 52)
        self.assertEqual(annualization_for_interval("1mo"), 12)
        with self.assertRaisesRegex(ValueError, "Interval must be one of"):
            annualization_for_interval("5m")

    def test_close_matrix_and_rebased_performance_do_not_backfill(self):
        bars = pd.DataFrame([
            {"Date": "2026-01-01", "Symbol": "AAA", "Close": 100},
            {"Date": "2026-01-02", "Symbol": "AAA", "Close": 110},
            {"Date": "2026-01-02", "Symbol": "BBB", "Close": 50},
            {"Date": "2026-01-03", "Symbol": "BBB", "Close": 55},
        ])
        matrix = build_close_matrix(bars)
        performance = normalize_performance(matrix)
        self.assertTrue(pd.isna(performance.loc[pd.Timestamp("2026-01-01"), "BBB"]))
        self.assertAlmostEqual(performance.loc[pd.Timestamp("2026-01-02"), "AAA"], 110)

    def test_risk_statistics_and_invalid_annualization(self):
        close = pd.DataFrame({"AAA": [100, 101, 99, 102, 104], "BBB": [50, 51, 52, 51, 53]})
        risk = calculate_cross_asset_risk(close, annualization=252)
        self.assertEqual(set(risk["Symbol"]), {"AAA", "BBB"})
        with self.assertRaisesRegex(ValueError, "positive integer"):
            calculate_cross_asset_risk(close, annualization=True)

    def test_rejects_cumulative_wealth_overflow(self):
        close = pd.DataFrame({"AAA": [1e-300, 1e300, 1e-300, 1e300]})
        with self.assertRaisesRegex(ValueError, "overflowed"):
            calculate_cross_asset_risk(close)



class MarketDataHealthSummaryTests(unittest.TestCase):
    def test_reports_coverage_stale_and_failed_symbols(self):
        bars = pd.DataFrame([
            {"Date": "2026-01-01", "Symbol": "AAA", "Close": 100},
            {"Date": "2026-01-02", "Symbol": "AAA", "Close": 101},
            {"Date": "2026-01-01", "Symbol": "BBB", "Close": 50},
        ])
        diagnostics = pd.DataFrame([
            {"Symbol": "AAA", "Status": "OK"},
            {"Symbol": "BBB", "Status": "STALE"},
            {"Symbol": "CCC", "Status": "ERROR"},
            {"Symbol": "DDD", "Status": "NO DATA"},
        ])
        result = summarize_market_data_health(bars, diagnostics)
        self.assertEqual(result["requested_instruments"], 4)
        self.assertEqual(result["loaded_instruments"], 2)
        self.assertEqual(result["failed_instruments"], 2)
        self.assertEqual(result["stale_instruments"], 1)
        self.assertEqual(result["coverage_percent"], 50.0)
        self.assertEqual(result["validated_bars"], 3)
        self.assertEqual(result["date_range"], "2026-01-01 → 2026-01-02")

    def test_uploaded_aggregate_diagnostics_use_loaded_symbol_count(self):
        bars = pd.DataFrame([
            {"Date": "2026-01-01", "Symbol": "AAA"},
            {"Date": "2026-01-01", "Symbol": "BBB"},
        ])
        diagnostics = pd.DataFrame([{"Symbol": "ALL UPLOADED", "Status": "OK"}])
        result = summarize_market_data_health(bars, diagnostics)
        self.assertEqual(result["requested_instruments"], 2)
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_handles_empty_inputs_without_division_errors(self):
        result = summarize_market_data_health(pd.DataFrame(), pd.DataFrame())
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["loaded_instruments"], 0)
        self.assertEqual(result["date_range"], "Unavailable")


if __name__ == "__main__":
    unittest.main()

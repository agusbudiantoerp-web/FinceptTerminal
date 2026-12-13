from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from market_data_warehouse import ingest_bars, normalize_ohlcv
from performance_attribution import build_warehouse_performance_attribution


class WarehousePerformanceAttributionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "warehouse.sqlite3"

    def tearDown(self):
        self.temp_dir.cleanup()

    def seed_warehouse(self, symbols=("AAA", "BBB", "IDX"), rows=75):
        dates = pd.date_range("2025-01-01", periods=rows, freq="B", tz="UTC")
        for offset, symbol in enumerate(symbols):
            close = 100.0 * np.cumprod(
                1.0 + 0.0005 + (offset + 1) * 0.0001 * np.sin(np.arange(rows) / 4)
            )
            frame = pd.DataFrame({
                "Date": dates, "Open": close, "High": close * 1.01,
                "Low": close * 0.99, "Close": close, "Volume": 1000.0,
            })
            ingest_bars(normalize_ohlcv(frame, symbol, "1d", "TEST"), str(self.db_path))

    def test_builds_aligned_nav_and_holdings_contributions(self):
        self.seed_warehouse()
        nav, detail, summary = build_warehouse_performance_attribution(
            ["AAA", "BBB"], "IDX", path=str(self.db_path), min_observations=60
        )
        self.assertEqual(len(nav), 74)
        self.assertTrue({"Date", "Portfolio NAV", "Benchmark NAV"}.issubset(nav.columns))
        weight_sums = detail.groupby("Date")["Weight"].sum()
        self.assertTrue(weight_sums.between(0.999999, 1.000001).all())
        self.assertEqual(set(summary["Symbol"]), {"AAA", "BBB"})
        self.assertTrue(np.isfinite(nav[["Portfolio NAV", "Benchmark NAV"]].to_numpy()).all())
        self.assertTrue((nav[["Portfolio NAV", "Benchmark NAV"]] > 0).all().all())

    def test_rejects_boolean_weights(self):
        self.seed_warehouse()
        with self.assertRaisesRegex(ValueError, "not boolean"):
            build_warehouse_performance_attribution(
                ["AAA", "BBB"], "IDX", weights={"AAA": True, "BBB": 0.0},
                path=str(self.db_path), min_observations=60,
            )

    def test_requires_distinct_benchmark(self):
        self.seed_warehouse()
        with self.assertRaisesRegex(ValueError, "separate"):
            build_warehouse_performance_attribution(
                ["AAA", "BBB"], "AAA", path=str(self.db_path), min_observations=60
            )

    def test_rejects_insufficient_common_history(self):
        self.seed_warehouse(rows=20)
        with self.assertRaisesRegex(ValueError, "synchronized return observations"):
            build_warehouse_performance_attribution(
                ["AAA", "BBB"], "IDX", path=str(self.db_path), min_observations=60
            )

    def test_rejects_missing_instrument(self):
        self.seed_warehouse(symbols=("AAA", "IDX"))
        with self.assertRaisesRegex(ValueError, "missing selected instruments"):
            build_warehouse_performance_attribution(
                ["AAA", "BBB"], "IDX", path=str(self.db_path), min_observations=2
            )


if __name__ == "__main__":
    unittest.main()

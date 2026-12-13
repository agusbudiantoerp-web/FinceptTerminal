import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from streamlit_app.market_data_warehouse import ingest_bars, normalize_ohlcv
from streamlit_app.institutional_portfolio_optimization import build_optimizer_returns_from_warehouse


class OptimizerWarehouseBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "market.sqlite3")

    def tearDown(self):
        self.tmp.cleanup()

    def seed(self, count=90):
        dates = pd.bdate_range("2025-01-01", periods=count)
        for symbol, drift, phase in (("AAPL", 0.001, 0.0), ("MSFT", 0.0007, 0.4)):
            close = 100 * np.cumprod(1 + drift + 0.004 * np.sin(np.arange(count) / 5 + phase))
            frame = pd.DataFrame({
                "Date": dates, "Open": close * 0.999, "High": close * 1.01,
                "Low": close * 0.99, "Close": close, "Volume": 1000,
            })
            ingest_bars(normalize_ohlcv(frame, symbol, "1d", "TEST"), self.db)

    def test_builds_synchronized_decimal_returns_from_warehouse(self):
        self.seed()
        result = build_optimizer_returns_from_warehouse(
            ["AAPL", "MSFT"], "1d", "2025-01-01", "2026-01-01",
            path=self.db, min_observations=60,
        )
        self.assertEqual(list(result.columns), ["Date", "AAPL", "MSFT"])
        self.assertGreaterEqual(len(result), 60)
        self.assertTrue(np.isfinite(result[["AAPL", "MSFT"]].to_numpy()).all())
        self.assertTrue((result[["AAPL", "MSFT"]].to_numpy() > -1).all())

    def test_rejects_missing_symbol_and_unsupported_interval(self):
        self.seed()
        with self.assertRaisesRegex(ValueError, "No warehouse prices"):
            build_optimizer_returns_from_warehouse(["AAPL", "NVDA"], path=self.db, min_observations=10)
        with self.assertRaisesRegex(ValueError, "interval"):
            build_optimizer_returns_from_warehouse(["AAPL", "MSFT"], "5m", path=self.db)

    def test_rejects_insufficient_synchronized_history(self):
        self.seed(count=20)
        with self.assertRaisesRegex(ValueError, "need at least 60"):
            build_optimizer_returns_from_warehouse(["AAPL", "MSFT"], path=self.db)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from streamlit_app.market_data_warehouse import normalize_ohlcv, ingest_bars
from streamlit_app.black_litterman import build_black_litterman_returns_from_warehouse


class BlackLittermanWarehouseBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.temp.name) / "market.sqlite3")
        dates = pd.date_range("2024-01-01", periods=125, freq="B", tz="UTC")
        frames = []
        for symbol, drift, scale in (("AAA", 0.001, 0.01), ("BBB", 0.0005, 0.015), ("CCC", 0.0008, 0.008)):
            close = 100 * np.cumprod(1 + drift + scale * np.sin(np.arange(len(dates)) / 5))
            frame = pd.DataFrame({"Date": dates, "Open": close, "High": close * 1.01,
                                  "Low": close * 0.99, "Close": close, "Volume": 1000})
            frames.append(normalize_ohlcv(frame, symbol, "1d", "TEST"))
        ingest_bars(pd.concat(frames, ignore_index=True), self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_builds_complete_case_decimal_returns_from_warehouse(self):
        result = build_black_litterman_returns_from_warehouse(
            ["AAA", "BBB", "CCC"], path=self.path, min_observations=60
        )
        self.assertEqual(list(result.columns), ["Date", "AAA", "BBB", "CCC"])
        self.assertGreaterEqual(len(result), 60)
        values = result[["AAA", "BBB", "CCC"]].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values > -1).all())

    def test_rejects_missing_symbol_and_insufficient_history(self):
        with self.assertRaisesRegex(ValueError, "No warehouse prices"):
            build_black_litterman_returns_from_warehouse(["AAA", "MISSING"], path=self.path)
        with self.assertRaisesRegex(ValueError, "at least two"):
            build_black_litterman_returns_from_warehouse(["AAA"], path=self.path)

    def test_rejects_unsupported_interval(self):
        with self.assertRaisesRegex(ValueError, "interval"):
            build_black_litterman_returns_from_warehouse(["AAA", "BBB"], interval="5m", path=self.path)


if __name__ == "__main__":
    unittest.main()

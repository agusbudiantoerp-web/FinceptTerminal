import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from streamlit_app.market_data_warehouse import normalize_ohlcv, ingest_bars
from streamlit_app.factor_risk_model import build_factor_returns_from_warehouse, calculate_factor_decomposition


class FactorRiskWarehouseBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.temp.name) / "factor.sqlite3")
        dates = pd.date_range("2023-01-01", periods=150, freq="B", tz="UTC")
        frames = []
        for i, symbol in enumerate(("ASSET_A", "ASSET_B", "MKT", "VALUE")):
            close = 100 * np.cumprod(1 + 0.0002 * (i + 1) + 0.008 * np.sin(np.arange(len(dates)) / (4 + i)))
            frame = pd.DataFrame({"Date": dates, "Open": close, "High": close * 1.01,
                                  "Low": close * 0.99, "Close": close, "Volume": 1000})
            frames.append(normalize_ohlcv(frame, symbol, "1d", "TEST"))
        ingest_bars(pd.concat(frames, ignore_index=True), self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_builds_synchronized_asset_and_factor_returns(self):
        assets, factors = build_factor_returns_from_warehouse(
            ["ASSET_A", "ASSET_B"], ["MKT", "VALUE"], path=self.path
        )
        self.assertEqual(list(assets.columns), ["ASSET_A", "ASSET_B"])
        self.assertEqual(list(factors.columns), ["MKT", "VALUE"])
        self.assertTrue(assets.index.equals(factors.index))
        self.assertGreaterEqual(len(assets), 60)
        result = calculate_factor_decomposition(assets, factors)
        self.assertEqual(len(result["summary"]), 2)

    def test_rejects_overlap_and_missing_symbol(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            build_factor_returns_from_warehouse(["ASSET_A"], ["ASSET_A"], path=self.path)
        with self.assertRaisesRegex(ValueError, "No warehouse prices"):
            build_factor_returns_from_warehouse(["ASSET_A"], ["MISSING"], path=self.path)

    def test_rejects_insufficient_assets_or_invalid_interval(self):
        with self.assertRaisesRegex(ValueError, "at least one factor"):
            build_factor_returns_from_warehouse(["ASSET_A"], [], path=self.path)
        with self.assertRaisesRegex(ValueError, "interval"):
            build_factor_returns_from_warehouse(["ASSET_A"], ["MKT"], interval="5m", path=self.path)


if __name__ == "__main__":
    unittest.main()

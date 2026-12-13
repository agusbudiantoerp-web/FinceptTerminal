import unittest
import pandas as pd

from streamlit_app.market_data_warehouse import build_synchronized_returns, normalize_ohlcv


class SynchronizedReturnsTests(unittest.TestCase):
    def _frame(self):
        rows = []
        for symbol, stamps, closes in [
            ("AAA", ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"], [100, 101, 102, 103]),
            ("BBB", ["2026-01-01", "2026-01-03", "2026-01-04"], [50, 52, 53]),
        ]:
            for stamp, close in zip(stamps, closes):
                rows.append({"symbol":symbol,"interval":"1d","timestamp":pd.Timestamp(stamp,tz="UTC").isoformat(),
                             "open":close,"high":close,"low":close,"close":close,"volume":100,"provider":"test"})
        return pd.DataFrame(rows)

    def test_strict_mode_uses_only_common_timestamps_without_filling(self):
        closes, returns = build_synchronized_returns(self._frame(), "strict", 2)
        self.assertEqual(len(closes), 3)
        self.assertEqual(len(returns), 2)
        self.assertNotIn(pd.Timestamp("2026-01-02", tz="UTC"), closes.index)
        self.assertAlmostEqual(float(returns.iloc[0]["BBB"]), 52 / 50 - 1)

    def test_forward_fill_is_explicit_and_alignment_is_validated(self):
        _, returns = build_synchronized_returns(self._frame(), "forward_fill", 2)
        self.assertGreaterEqual(len(returns), 2)
        with self.assertRaisesRegex(ValueError, "Alignment"):
            build_synchronized_returns(self._frame(), "guess", 2)

    def test_rejects_duplicate_bars_and_invalid_prices(self):
        frame = self._frame()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_synchronized_returns(pd.concat([frame, frame.iloc[[0]]]), "strict", 2)
        frame.loc[0, "close"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            build_synchronized_returns(frame, "strict", 2)

    def test_rejects_insufficient_common_history(self):
        with self.assertRaisesRegex(ValueError, "observations"):
            build_synchronized_returns(self._frame(), "strict", 10)


if __name__ == "__main__":
    unittest.main()

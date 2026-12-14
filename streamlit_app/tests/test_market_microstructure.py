from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from market_microstructure import liquidity_stress, microstructure_metrics, parse_ohlcv, parse_orderbook


class MarketMicrostructureInputTests(unittest.TestCase):
    def test_ohlcv_parser_normalizes_symbol_and_validates_bar(self):
        csv = io.StringIO(
            "Date,Symbol,Open,High,Low,Close,Volume\n"
            "2026-01-01,bbca.jk,100,105,98,103,1000\n"
        )
        result = parse_ohlcv(csv)
        self.assertEqual(result.iloc[0]["Symbol"], "BBCA.JK")
        self.assertEqual(result.iloc[0]["Volume"], 1000)

    def test_ohlcv_parser_rejects_infinite_and_inconsistent_bars(self):
        infinite = io.StringIO(
            "Date,Symbol,Open,High,Low,Close,Volume\n"
            "2026-01-01,AAA,100,105,98,103,inf\n"
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            parse_ohlcv(infinite)
        inconsistent = io.StringIO(
            "Date,Symbol,Open,High,Low,Close,Volume\n"
            "2026-01-01,AAA,100,99,98,103,1000\n"
        )
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            parse_ohlcv(inconsistent)

    def test_ohlcv_parser_rejects_duplicate_symbol_timestamp(self):
        csv = io.StringIO(
            "Date,Symbol,Open,High,Low,Close,Volume\n"
            "2026-01-01,AAA,100,105,98,103,1000\n"
            "2026-01-01,aaa,100,105,98,103,1000\n"
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_ohlcv(csv)

    def test_orderbook_parser_calculates_spread_depth_and_imbalance(self):
        csv = io.StringIO(
            "Timestamp,Symbol,BidPrice,BidSize,AskPrice,AskSize\n"
            "2026-01-01T09:00:00,bbca.jk,99,100,101,50\n"
        )
        result = parse_orderbook(csv)
        row = result.iloc[0]
        self.assertEqual(row["Symbol"], "BBCA.JK")
        self.assertEqual(row["Spread"], 2)
        self.assertEqual(row["Top Depth"], 150)
        self.assertAlmostEqual(row["Top Imbalance"], 1 / 3)

    def test_orderbook_parser_rejects_crossed_and_nonfinite_snapshots(self):
        crossed = io.StringIO(
            "Timestamp,Symbol,BidPrice,BidSize,AskPrice,AskSize\n"
            "2026-01-01T09:00:00,AAA,101,100,100,50\n"
        )
        with self.assertRaisesRegex(ValueError, "Crossed"):
            parse_orderbook(crossed)
        infinite = io.StringIO(
            "Timestamp,Symbol,BidPrice,BidSize,AskPrice,AskSize\n"
            "2026-01-01T09:00:00,AAA,99,inf,101,50\n"
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            parse_orderbook(infinite)


    def test_orderbook_parser_rejects_derived_depth_overflow(self):
        csv = io.StringIO(
            "Timestamp,Symbol,BidPrice,BidSize,AskPrice,AskSize\n"
            "2026-01-01T09:00:00,AAA,99,1e308,101,1e308\n"
        )
        with self.assertRaisesRegex(ValueError, "Derived order-book"):
            parse_orderbook(csv)

    def test_orderbook_parser_rejects_microprice_overflow(self):
        csv = io.StringIO(
            "Timestamp,Symbol,BidPrice,BidSize,AskPrice,AskSize\n"
            "2026-01-01T09:00:00,AAA,1e308,1e308,1.1e308,1e308\n"
        )
        with self.assertRaisesRegex(ValueError, "Derived order-book"):
            parse_orderbook(csv)


    def test_microstructure_metrics_rejects_invalid_bins_and_empty_data(self):
        empty = pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            microstructure_metrics(empty)
        bars = pd.DataFrame([{
            "Date": "2026-01-01", "Open": 100, "High": 105,
            "Low": 98, "Close": 103, "Volume": 1000,
        }])
        with self.assertRaisesRegex(ValueError, "bins"):
            microstructure_metrics(bars, bins=1)

    def test_microstructure_metrics_rejects_dollar_volume_overflow(self):
        bars = pd.DataFrame([{
            "Date": "2026-01-01", "Open": 1e200, "High": 1.1e200,
            "Low": 0.9e200, "Close": 1e200, "Volume": 1e200,
        }])
        with self.assertRaisesRegex(ValueError, "Dollar volume"):
            microstructure_metrics(bars)


    def test_orderbook_parser_allows_zero_displayed_depth(self):
        csv = io.StringIO(
            "Timestamp,Symbol,BidPrice,BidSize,AskPrice,AskSize\n"
            "2026-01-01T09:00:00,AAA,99,0,101,0\n"
        )
        result = parse_orderbook(csv)
        self.assertEqual(result.iloc[0]["Top Depth"], 0)
        self.assertTrue(pd.isna(result.iloc[0]["Top Imbalance"]))
        self.assertEqual(result.iloc[0]["Microprice"], 100)

    def test_orderbook_parser_rejects_duplicate_snapshots(self):
        csv = io.StringIO(
            "Timestamp,Symbol,BidPrice,BidSize,AskPrice,AskSize\n"
            "2026-01-01T09:00:00,AAA,99,100,101,50\n"
            "2026-01-01T09:00:00,AAA,99,110,101,50\n"
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_orderbook(csv)


    def test_orderbook_parser_adds_notional_depth_and_quote_diagnostics(self):
        csv = io.StringIO(
            "Timestamp,Symbol,BidPrice,BidSize,AskPrice,AskSize\n"
            "2026-01-01T09:00:00,AAA,99,100,101,50\n"
            "2026-01-01T09:00:01,AAA,100,200,102,50\n"
        )
        result = parse_orderbook(csv)
        first = result.iloc[0]
        self.assertEqual(first["Bid Notional"], 9900)
        self.assertEqual(first["Ask Notional"], 5050)
        self.assertAlmostEqual(first["Depth Imbalance"], (9900 - 5050) / (9900 + 5050))
        self.assertEqual(result.iloc[1]["Spread Percentile"], 50)
        self.assertGreater(result.iloc[1]["Mid Return (bps)"], 0)

    def test_microstructure_metrics_rejects_boolean_and_inconsistent_ohlcv(self):
        boolean = pd.DataFrame([{
            "Date": "2026-01-01", "Open": True, "High": 105,
            "Low": 98, "Close": 103, "Volume": 1000,
        }])
        with self.assertRaisesRegex(ValueError, "boolean"):
            microstructure_metrics(boolean)
        inconsistent = pd.DataFrame([{
            "Date": "2026-01-01", "Open": 100, "High": 99,
            "Low": 98, "Close": 103, "Volume": 1000,
        }])
        with self.assertRaisesRegex(ValueError, "high/low"):
            microstructure_metrics(inconsistent)


    def test_liquidity_stress_rejects_boolean_assumptions(self):
        bars = pd.DataFrame([{"Close": 100.0, "Volume": 1000.0}])
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            liquidity_stress(None, bars, True, 1.0, 8.0)

    def test_liquidity_stress_rejects_invalid_bar_inputs(self):
        cases = [
            pd.DataFrame([{"Close": True, "Volume": 10}]),
            pd.DataFrame([{"Close": 100.0, "Volume": -1.0}]),
            pd.DataFrame([{"Close": float("inf"), "Volume": 10.0}]),
            pd.DataFrame([{"Close": 1e200, "Volume": 1e200}]),
        ]
        for bars in cases:
            with self.subTest(bars=bars.to_dict()):
                with self.assertRaisesRegex(ValueError, "Liquidity stress|Average daily"):
                    liquidity_stress(None, bars, 1000.0, 1.0, 8.0)

    def test_liquidity_stress_rejects_invalid_orderbook_numeric_fields(self):
        bars = pd.DataFrame([{"Close": 100.0, "Volume": 1000.0}])
        for value in (True, float("inf"), -1.0):
            book = pd.DataFrame([{
                "Spread (bps)": value, "Top Depth": 100.0, "Depth Notional": 10000.0,
            }])
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Order-book stress"):
                    liquidity_stress(book, bars, 1000.0, 1.0, 8.0)

    def test_liquidity_stress_uses_validated_depth_notional(self):
        bars = pd.DataFrame([
            {"Close": 100.0, "Volume": 1000.0},
            {"Close": 101.0, "Volume": 1200.0},
        ])
        book = pd.DataFrame([{
            "Spread (bps)": 10.0, "Top Depth": 150.0, "Depth Notional": 15000.0,
        }])
        result = liquidity_stress(book, bars, 10000.0, 1.0, 8.0)
        self.assertEqual(result.loc[0, "Top Depth Notional"], 15000.0)
        self.assertTrue((result["Total Cost Estimate (bps)"].diff().dropna() > 0).all())


    def test_trade_print_parser_normalizes_side_and_derives_signed_flow(self):
        from market_microstructure import parse_trade_prints, trade_flow_metrics
        csv = io.StringIO(
            "Timestamp,Symbol,Price,Size,Side\n"
            "2026-01-01T09:00:02,bbca.jk,101,5,sell\n"
            "2026-01-01T09:00:01,bbca.jk,100,10,buy\n"
        )
        trades = parse_trade_prints(csv)
        self.assertEqual(trades.iloc[0]["Side"], "BUY")
        self.assertEqual(trades.iloc[0]["Cumulative Volume Delta"], 10)
        flow, metrics = trade_flow_metrics(trades, window=2)
        self.assertEqual(metrics["Trade Count"], 2)
        self.assertEqual(metrics["Net Aggressive Volume"], 5)
        self.assertAlmostEqual(metrics["Volume Imbalance (%)"], 100 * 5 / 15)
        self.assertAlmostEqual(metrics["Trade VWAP"], (100 * 10 + 101 * 5) / 15)
        self.assertEqual(flow.iloc[-1]["Cumulative Volume Delta"], 5)

    def test_trade_print_parser_rejects_invalid_side_and_nonfinite_values(self):
        from market_microstructure import parse_trade_prints
        invalid_side = io.StringIO(
            "Timestamp,Symbol,Price,Size,Side\n"
            "2026-01-01T09:00:00,AAA,100,10,UNKNOWN\n"
        )
        with self.assertRaisesRegex(ValueError, "BUY or SELL"):
            parse_trade_prints(invalid_side)
        infinite = io.StringIO(
            "Timestamp,Symbol,Price,Size,Side\n"
            "2026-01-01T09:00:00,AAA,100,inf,BUY\n"
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            parse_trade_prints(infinite)

    def test_trade_flow_metrics_rejects_boolean_window_and_bad_numeric_fields(self):
        from market_microstructure import parse_trade_prints, trade_flow_metrics
        csv = io.StringIO(
            "Timestamp,Symbol,Price,Size,Side\n"
            "2026-01-01T09:00:00,AAA,100,10,BUY\n"
        )
        trades = parse_trade_prints(csv)
        with self.assertRaisesRegex(ValueError, "rolling window"):
            trade_flow_metrics(trades, window=True)
        trades.loc[0, "Signed Size"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            trade_flow_metrics(trades)

    def test_trade_print_parser_rejects_notional_overflow(self):
        from market_microstructure import parse_trade_prints
        csv = io.StringIO(
            "Timestamp,Symbol,Price,Size,Side\n"
            "2026-01-01T09:00:00,AAA,1e200,1e200,BUY\n"
        )
        with self.assertRaisesRegex(ValueError, "notional overflowed"):
            parse_trade_prints(csv)



    def test_multi_level_depth_ladder_validates_and_builds_snapshot_summary(self):
        from market_microstructure import parse_orderbook_ladder
        csv = io.StringIO(
            "Timestamp,Symbol,Side,Level,Price,Size\\n"
            "2026-01-01T09:00:00,AAA,BID,1,100,10\\n"
            "2026-01-01T09:00:00,AAA,BID,2,99,20\\n"
            "2026-01-01T09:00:00,AAA,ASK,1,101,5\\n"
            "2026-01-01T09:00:00,AAA,ASK,2,102,15\\n"
        )
        ladder, summary = parse_orderbook_ladder(csv)
        self.assertEqual(len(ladder), 4)
        self.assertEqual(summary.iloc[0]["Total Depth"], 50)
        self.assertEqual(summary.iloc[0]["Bid Levels"], 2)
        self.assertEqual(summary.iloc[0]["Ask Levels"], 2)
        self.assertAlmostEqual(summary.iloc[0]["Spread (bps)"], 10000 / 100.5)
        self.assertAlmostEqual(summary.iloc[0]["Microprice"], (101 * 10 + 100 * 5) / 15)
        bid = ladder[ladder["Side"].eq("BID")].sort_values("Level")
        self.assertEqual(bid.iloc[-1]["Cumulative Depth"], 30)

    def test_multi_level_depth_ladder_rejects_crossed_duplicate_and_nonmonotonic_levels(self):
        from market_microstructure import parse_orderbook_ladder
        header = "Timestamp,Symbol,Side,Level,Price,Size\\n"
        crossed = io.StringIO(header +
            "2026-01-01T09:00:00,AAA,BID,1,102,10\\n"
            "2026-01-01T09:00:00,AAA,ASK,1,101,10\\n")
        with self.assertRaisesRegex(ValueError, "Crossed"):
            parse_orderbook_ladder(crossed)
        duplicate = io.StringIO(header +
            "2026-01-01T09:00:00,AAA,BID,1,100,10\\n"
            "2026-01-01T09:00:00,AAA,BID,1,99,20\\n"
            "2026-01-01T09:00:00,AAA,ASK,1,101,10\\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_orderbook_ladder(duplicate)
        unordered = io.StringIO(header +
            "2026-01-01T09:00:00,AAA,BID,1,99,10\\n"
            "2026-01-01T09:00:00,AAA,BID,2,100,20\\n"
            "2026-01-01T09:00:00,AAA,ASK,1,101,10\\n")
        with self.assertRaisesRegex(ValueError, "descend"):
            parse_orderbook_ladder(unordered)

    def test_multi_level_depth_ladder_requires_both_sides_and_contiguous_levels(self):
        from market_microstructure import parse_orderbook_ladder
        one_side = io.StringIO(
            "Timestamp,Symbol,Side,Level,Price,Size\\n"
            "2026-01-01T09:00:00,AAA,BID,1,100,10\\n"
        )
        with self.assertRaisesRegex(ValueError, "both BID and ASK"):
            parse_orderbook_ladder(one_side)
        gap = io.StringIO(
            "Timestamp,Symbol,Side,Level,Price,Size\\n"
            "2026-01-01T09:00:00,AAA,BID,1,100,10\\n"
            "2026-01-01T09:00:00,AAA,BID,3,99,20\\n"
            "2026-01-01T09:00:00,AAA,ASK,1,101,10\\n"
        )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            parse_orderbook_ladder(gap)



if __name__ == "__main__":
    unittest.main()

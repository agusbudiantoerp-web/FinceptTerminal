from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from execution_intelligence import parse_fills, summarize_fills, summarize_execution_quality, summarize_execution_timing, build_execution_schedule, execution_summary, build_rebalance_execution_preview, validate_pretrade_orders


class ExecutionTcaTests(unittest.TestCase):
    def _csv(self, rows: str):
        return io.StringIO(rows)

    def test_parent_order_tca_uses_fill_weighting_and_fees(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity,Fees\n"
            "O-1,bbca.jk,BUY,100,100,101,25,2\n"
            "O-1,BBCA.JK,BUY,100,100,102,25,3\n"
            "O-2,TLKM.JK,SELL,50,50,49,50,1\n"
        )
        fills = parse_fills(raw)
        self.assertEqual(fills.iloc[0]["Symbol"], "BBCA.JK")
        summary = summarize_fills(fills)
        buy = summary[summary["OrderID"] == "O-1"].iloc[0]
        self.assertEqual(buy["Filled Qty"], 50)
        self.assertEqual(buy["Unfilled Qty"], 50)
        self.assertEqual(buy["Fill Rate (%)"], 50)
        self.assertAlmostEqual(buy["Average Fill Price"], 101.5)
        self.assertAlmostEqual(buy["Implementation Shortfall"], 75.0)
        self.assertAlmostEqual(buy["Fees"], 5.0)
        self.assertAlmostEqual(buy["All-in Shortfall"], 80.0)
        self.assertAlmostEqual(buy["All-in Shortfall (bps)"], 160.0)

    def test_rejects_aggregate_fills_above_parent_quantity(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity\n"
            "O-1,AAA,BUY,100,10,10,60\n"
            "O-1,AAA,BUY,100,10,10,50\n"
        )
        with self.assertRaisesRegex(ValueError, "exceed parent order"):
            parse_fills(raw)

    def test_rejects_inconsistent_order_level_arrival_prices(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity\n"
            "O-1,AAA,BUY,100,10,10,20\n"
            "O-1,AAA,BUY,100,11,10,20\n"
        )
        with self.assertRaisesRegex(ValueError, "consistent"):
            parse_fills(raw)

    def test_rejects_negative_fees_and_invalid_side(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity,Fees\n"
            "O-1,AAA,BUY,100,10,10,20,-1\n"
        )
        with self.assertRaisesRegex(ValueError, "Fees cannot be negative"):
            parse_fills(raw)


    def test_execution_summary_decomposes_spread_impact_and_window_vwap(self):
        bars = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=2, freq="D"),
            "Close": [100.0, 110.0],
            "Volume": [100.0, 300.0],
        })
        schedule = build_execution_schedule(
            bars, "BUY", 20.0, "TWAP", half_spread_bps=2.0, impact_bps=5.0
        )
        summary = execution_summary(schedule)
        expected_proxy = (100.0 * 100.0 + 110.0 * 300.0) / 400.0
        self.assertAlmostEqual(summary["Execution-Window Close-Volume VWAP Proxy"], expected_proxy)
        self.assertAlmostEqual(
            summary["Slippage vs Close-Volume VWAP Proxy (bps)"],
            (summary["Average Fill Price"] / expected_proxy - 1) * 10000,
        )
        self.assertGreater(summary["Estimated Spread Cost"], 0)
        self.assertGreater(summary["Estimated Market Impact Cost"], 0)
        self.assertAlmostEqual(
            summary["Estimated Spread Cost"],
            (100.0 * 10.0 + 110.0 * 10.0) * 2.0 / 10000,
        )
        self.assertAlmostEqual(summary["Fill Rate (%)"], 100.0)

    def test_vwap_schedule_fully_allocates_parent_order(self):
        bars = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=3, freq="D"),
            "Close": [100.0, 101.0, 102.0],
            "Volume": [100.0, 200.0, 300.0],
        })
        schedule = build_execution_schedule(bars, "BUY", 120.0, "VWAP")
        self.assertAlmostEqual(schedule["Filled Qty"].sum(), 120.0)
        self.assertAlmostEqual(schedule.iloc[0]["Filled Qty"], 20.0)
        self.assertAlmostEqual(schedule.iloc[1]["Filled Qty"], 40.0)
        self.assertAlmostEqual(schedule.iloc[2]["Filled Qty"], 60.0)
        self.assertAlmostEqual(schedule.attrs["unfilled_qty"], 0.0)

    def test_pov_schedule_respects_bar_participation_and_reports_unfilled(self):
        bars = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=2, freq="D"),
            "Close": [100.0, 101.0],
            "Volume": [100.0, 200.0],
        })
        schedule = build_execution_schedule(bars, "SELL", 100.0, "POV", participation=0.1)
        self.assertTrue((schedule["Participation (%)"] <= 10.0 + 1e-9).all())
        self.assertAlmostEqual(schedule["Filled Qty"].sum(), 30.0)
        self.assertAlmostEqual(schedule.attrs["unfilled_qty"], 70.0)

    def test_execution_schedule_rejects_nonfinite_prices_and_negative_costs(self):
        bars = pd.DataFrame({"Date": ["2026-01-01"], "Close": [float("nan")], "Volume": [100.0]})
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            build_execution_schedule(bars, "BUY", 10.0, "TWAP")
        bars["Close"] = 100.0
        with self.assertRaisesRegex(ValueError, "non-negative"):
            build_execution_schedule(bars, "BUY", 10.0, "TWAP", half_spread_bps=-1.0)

    def test_parse_fills_rejects_overflowing_derived_shortfall(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity\n"
            "O-1,AAA,BUY,1e308,1,1e308,1e308\n"
        )
        with self.assertRaisesRegex(ValueError, "Derived fill"):
            parse_fills(raw)

    def test_summarize_fills_rejects_overflowing_weighted_notional(self):
        fills = pd.DataFrame([{
            "OrderID": "O-1", "Symbol": "AAA", "Side": "BUY",
            "Quantity": 10.0, "ArrivalPrice": 1.0, "FillPrice": 1e308,
            "FilledQuantity": 2.0, "Shortfall": 1.0, "Fees": 0.0,
        }])
        with self.assertRaisesRegex(ValueError, "overflowed"):
            summarize_fills(fills)

    def test_missing_fees_default_to_zero(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity\n"
            "O-1,AAA,SELL,10,20,19,10\n"
        )
        summary = summarize_fills(parse_fills(raw))
        self.assertEqual(summary.iloc[0]["Fees"], 0.0)
        self.assertEqual(summary.iloc[0]["Fill Rate (%)"], 100.0)


    def test_ohlcv_parser_rejects_infinite_values_and_invalid_candles(self):
        infinite = self._csv(
            "Date,Symbol,Open,High,Low,Close,Volume\n"
            "2026-01-01,AAA,10,12,9,11,inf\n"
        )
        with self.assertRaisesRegex(ValueError, "No valid OHLCV"):
            from execution_intelligence import parse_ohlcv
            parse_ohlcv(infinite)
        invalid_candle = self._csv(
            "Date,Symbol,Open,High,Low,Close,Volume\n"
            "2026-01-01,AAA,10,10.5,9,11,100\n"
        )
        with self.assertRaisesRegex(ValueError, "No valid OHLCV"):
            parse_ohlcv(invalid_candle)

    def test_execution_schedule_rejects_non_numeric_quantity_and_bad_dates(self):
        bars = pd.DataFrame({
            "Date": ["2026-01-01"], "Close": [100.0], "Volume": [100.0]
        })
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            build_execution_schedule(bars, "BUY", "not-a-number", "TWAP")
        bars["Date"] = ["not-a-date"]
        with self.assertRaisesRegex(ValueError, "valid"):
            build_execution_schedule(bars, "BUY", 10.0, "TWAP")

    def test_execution_schedule_rejects_overflowing_total_volume(self):
        bars = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=2, freq="D"),
            "Close": [100.0, 101.0],
            "Volume": [1e308, 1e308],
        })
        with self.assertRaisesRegex(ValueError, "Total market volume"):
            build_execution_schedule(bars, "BUY", 10.0, "VWAP")

    def test_execution_schedule_rejects_boolean_numeric_assumptions(self):
        bars = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=2, freq="D"),
            "Close": [100.0, 101.0], "Volume": [100.0, 200.0],
        })
        with self.assertRaisesRegex(ValueError, "not boolean"):
            build_execution_schedule(bars, "BUY", True, "TWAP")
        with self.assertRaisesRegex(ValueError, "not boolean"):
            build_execution_schedule(bars, "BUY", 10.0, "TWAP", participation=True)

    def test_execution_schedule_rejects_duplicate_market_timestamps(self):
        bars = pd.DataFrame({
            "Date": ["2026-01-01", "2026-01-01"],
            "Close": [100.0, 101.0], "Volume": [100.0, 200.0],
        })
        with self.assertRaisesRegex(ValueError, "unique timestamps"):
            build_execution_schedule(bars, "BUY", 10.0, "TWAP")

    def test_execution_schedule_rejects_impact_model_overflow(self):
        bars = pd.DataFrame({
            "Date": ["2026-01-01"], "Close": [1e308], "Volume": [100.0],
        })
        with self.assertRaisesRegex(ValueError, "impact model"):
            build_execution_schedule(bars, "BUY", 10.0, "TWAP", half_spread_bps=1e308)



    def test_optional_benchmarks_calculate_decision_vwap_and_close_slippage(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity,Fees,DecisionPrice,VWAPPrice,ClosePrice,Venue,Algo\n"
            "O-1,AAA,BUY,100,100,102,50,2,99,101,103,XIDX,VWAP\n"
            "O-1,AAA,BUY,100,100,104,50,3,99,103,105,XIDX,VWAP\n"
        )
        fills = parse_fills(raw)
        summary = summarize_fills(fills).iloc[0]
        self.assertAlmostEqual(summary["Decision Benchmark Price"], 99.0)
        self.assertAlmostEqual(summary["Decision Slippage (bps)"], (103 / 99 - 1) * 10000)
        self.assertAlmostEqual(summary["Market VWAP Benchmark Price"], 102.0)
        self.assertAlmostEqual(summary["Market Close Benchmark Price"], 104.0)
        self.assertEqual(summary["Venues"], "XIDX")
        self.assertEqual(summary["Algorithms"], "VWAP")

    def test_optional_benchmark_prices_must_be_finite_and_positive(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity,VWAPPrice\n"
            "O-1,AAA,BUY,10,100,101,10,inf\n"
        )
        with self.assertRaisesRegex(ValueError, "VWAPPrice"):
            parse_fills(raw)

if __name__ == "__main__":
    unittest.main()



class RebalancingExecutionHandoffTests(unittest.TestCase):
    def test_builds_value_based_buy_sell_preview_and_omits_hold(self):
        source = {"trades": pd.DataFrame({
            "Ticker": ["BBCA.JK", "TLKM.JK", "ASII.JK"],
            "Trade Value": [250000.0, -100000.0, 0.0],
            "Action": ["BUY", "SELL", "HOLD"],
            "Estimated Cost": [250.0, 100.0, 0.0],
        })}
        preview = build_rebalance_execution_preview(source)
        self.assertEqual(preview["Symbol"].tolist(), ["BBCA.JK", "TLKM.JK"])
        self.assertEqual(preview["Side"].tolist(), ["BUY", "SELL"])
        self.assertEqual(preview["Estimated Notional"].tolist(), [250000.0, 100000.0])
        self.assertEqual(preview["Estimated Cost"].tolist(), [250.0, 100.0])

    def test_rejects_action_value_mismatch_and_nonfinite_trade_values(self):
        mismatch = {"trades": pd.DataFrame({
            "Ticker": ["AAA"], "Trade Value": [100.0], "Action": ["SELL"]
        })}
        with self.assertRaisesRegex(ValueError, "does not reconcile"):
            build_rebalance_execution_preview(mismatch)
        invalid = {"trades": pd.DataFrame({
            "Ticker": ["AAA"], "Trade Value": [float("inf")], "Action": ["BUY"]
        })}
        with self.assertRaisesRegex(ValueError, "finite"):
            build_rebalance_execution_preview(invalid)

    def test_rejects_duplicate_tickers_and_boolean_trade_values(self):
        duplicate = {"trades": pd.DataFrame({
            "Ticker": ["aaa", "AAA"], "Trade Value": [1.0, -1.0],
            "Action": ["BUY", "SELL"]
        })}
        with self.assertRaisesRegex(ValueError, "unique"):
            build_rebalance_execution_preview(duplicate)
        boolean = {"trades": pd.DataFrame({
            "Ticker": ["AAA"], "Trade Value": [True], "Action": ["BUY"]
        })}
        with self.assertRaisesRegex(ValueError, "boolean"):
            build_rebalance_execution_preview(boolean)


class ExecutionQualityAttributionTests(unittest.TestCase):
    def test_attributes_fills_by_venue_and_algorithm_with_filled_notional_weights(self):
        raw = io.StringIO(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity,Fees,Venue,Algo\n"
            "O-1,AAA,BUY,100,100,101,25,1,XIDX,VWAP\n"
            "O-1,AAA,BUY,100,100,102,25,2,XIDX,TWAP\n"
            "O-2,BBB,SELL,50,50,49,50,1,NYSE,VWAP\n"
        )
        fills = parse_fills(raw)
        venue = summarize_execution_quality(fills, "Venue").set_index("Venue")
        self.assertEqual(venue.loc["XIDX", "Parent Orders"], 1)
        self.assertEqual(venue.loc["XIDX", "Fill Records"], 2)
        self.assertEqual(venue.loc["XIDX", "Filled Quantity"], 50)
        self.assertAlmostEqual(venue.loc["XIDX", "Slippage (bps)"], 150.0)
        algo = summarize_execution_quality(fills, "Algo").set_index("Algo")
        self.assertEqual(algo.loc["VWAP", "Parent Orders"], 2)
        self.assertEqual(algo.loc["VWAP", "Filled Quantity"], 75)
        self.assertAlmostEqual(algo.loc["VWAP", "Fees"], 2.0)

    def test_missing_attribution_is_reported_and_invalid_dimensions_rejected(self):
        fills = parse_fills(io.StringIO(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity\n"
            "O-1,AAA,BUY,10,100,101,10\n"
        ))
        fills["Venue"] = ""
        result = summarize_execution_quality(fills, "Venue")
        self.assertEqual(result.iloc[0]["Venue"], "UNSPECIFIED")
        with self.assertRaisesRegex(ValueError, "dimension"):
            summarize_execution_quality(fills, "Symbol")

    def test_rejects_missing_columns_and_numeric_overflow(self):
        with self.assertRaisesRegex(ValueError, "Missing execution quality columns"):
            summarize_execution_quality(pd.DataFrame(), "Venue")
        fills = pd.DataFrame([{
            "OrderID": "O-1", "ArrivalPrice": 1e308, "FilledQuantity": 1e308,
            "Shortfall": 1.0, "Fees": 0.0, "FillPrice": 1.0, "Venue": "X",
        }])
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_execution_quality(fills, "Venue")


class ExecutionTimingAnalyticsTests(unittest.TestCase):
    def test_execution_timing_groups_utc_hours_and_side_with_notional_weights(self):
        fills = parse_fills(io.StringIO(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity,Fees,Timestamp\n"
            "O-1,AAA,BUY,100,100,101,50,1,2026-01-05T09:10:00Z\n"
            "O-1,AAA,BUY,100,100,102,50,2,2026-01-05T09:45:00Z\n"
            "O-2,BBB,SELL,50,50,49,50,1,2026-01-05T10:15:00Z\n"
        ))
        result = summarize_execution_timing(fills, "Hour").set_index(["Time Bucket", "Side"])
        self.assertEqual(result.loc[("09:00 UTC", "BUY"), "Parent Orders"], 1)
        self.assertEqual(result.loc[("09:00 UTC", "BUY"), "Fill Records"], 2)
        self.assertAlmostEqual(result.loc[("09:00 UTC", "BUY"), "Slippage (bps)"], 150.0)
        self.assertAlmostEqual(result.loc[("09:00 UTC", "BUY"), "Fee Rate (bps)"], 3.0)
        self.assertIn(("10:00 UTC", "SELL"), result.index)

    def test_execution_timing_rejects_invalid_bucket_and_timestamp(self):
        fills = pd.DataFrame([{"Timestamp":"bad","OrderID":"O1","Side":"BUY","ArrivalPrice":10,
                               "FilledQuantity":1,"Shortfall":1,"Fees":0,"FillPrice":11}])
        with self.assertRaisesRegex(ValueError, "bucket"):
            summarize_execution_timing(fills, "Month")
        with self.assertRaisesRegex(ValueError, "timestamps"):
            summarize_execution_timing(fills, "Hour")



class PreTradeOrderControlTests(unittest.TestCase):
    def test_approves_orders_within_notional_and_price_collar(self):
        orders = pd.DataFrame([
            {"OrderID": "P-1", "Symbol": "bbca.jk", "Side": "BUY", "Quantity": 100,
             "ReferencePrice": 100, "LimitPrice": 100.2},
            {"OrderID": "P-2", "Symbol": "tlkm.jk", "Side": "SELL", "Quantity": 50,
             "ReferencePrice": 50, "LimitPrice": 49.9},
        ])
        result = validate_pretrade_orders(orders, max_order_notional=20000, price_collar_bps=50)
        self.assertEqual(result["Symbol"].tolist(), ["BBCA.JK", "TLKM.JK"])
        self.assertTrue((result["Pre-trade Status"] == "APPROVED FOR REVIEW").all())
        self.assertTrue((result["Control Reasons"] == "NONE").all())

    def test_blocks_notional_and_price_collar_breaches_with_reasons(self):
        orders = pd.DataFrame([
            {"OrderID": "P-1", "Symbol": "AAA", "Side": "BUY", "Quantity": 100,
             "ReferencePrice": 100, "LimitPrice": 102},
        ])
        result = validate_pretrade_orders(orders, max_order_notional=5000, price_collar_bps=50)
        self.assertEqual(result.iloc[0]["Pre-trade Status"], "BLOCKED")
        self.assertEqual(result.iloc[0]["Control Reasons"], "ORDER_NOTIONAL_LIMIT; PRICE_COLLAR_BREACH")

    def test_rejects_duplicate_ids_invalid_sides_and_boolean_numeric_values(self):
        duplicate = pd.DataFrame([
            {"OrderID": "P-1", "Symbol": "AAA", "Side": "BUY", "Quantity": 1, "ReferencePrice": 1, "LimitPrice": 1},
            {"OrderID": "P-1", "Symbol": "BBB", "Side": "SELL", "Quantity": 1, "ReferencePrice": 1, "LimitPrice": 1},
        ])
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_pretrade_orders(duplicate)
        invalid = pd.DataFrame([
            {"OrderID": "P-1", "Symbol": "AAA", "Side": "HOLD", "Quantity": 1, "ReferencePrice": 1, "LimitPrice": 1},
        ])
        with self.assertRaisesRegex(ValueError, "BUY or SELL"):
            validate_pretrade_orders(invalid)
        boolean = pd.DataFrame([
            {"OrderID": "P-1", "Symbol": "AAA", "Side": "BUY", "Quantity": True, "ReferencePrice": 1, "LimitPrice": 1},
        ])
        with self.assertRaisesRegex(ValueError, "boolean"):
            validate_pretrade_orders(boolean)

    def test_rejects_nonfinite_prices_and_invalid_control_parameters(self):
        orders = pd.DataFrame([
            {"OrderID": "P-1", "Symbol": "AAA", "Side": "BUY", "Quantity": 1, "ReferencePrice": float("inf"), "LimitPrice": 1},
        ])
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            validate_pretrade_orders(orders)
        orders["ReferencePrice"] = 1
        with self.assertRaisesRegex(ValueError, "positive and price collar"):
            validate_pretrade_orders(orders, max_order_notional=0)

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trading_desk import (
    _paper_submit,
    crypto_order_book,
    normalize_binance_crypto_snapshot,
    normalize_binance_order_book,
)


class BinanceCryptoSnapshotTests(unittest.TestCase):
    def test_snapshot_filters_invalid_and_non_usdt_instruments(self):
        payload = [
            {"symbol": "BTCUSDT", "lastPrice": "100", "priceChangePercent": "2",
             "highPrice": "110", "lowPrice": "90", "volume": "10",
             "quoteVolume": "1000", "count": 50},
            {"symbol": "ETHBTC", "lastPrice": "0.05", "priceChangePercent": "1",
             "highPrice": "0.06", "lowPrice": "0.04", "volume": "10",
             "quoteVolume": "0.5", "count": 20},
            {"symbol": "BADUSDT", "lastPrice": "NaN", "priceChangePercent": "0",
             "highPrice": "10", "lowPrice": "1", "volume": "10",
             "quoteVolume": "100", "count": 2},
            {"symbol": "CROSSEDUSDT", "lastPrice": "100", "priceChangePercent": "0",
             "highPrice": "90", "lowPrice": "110", "volume": "10",
             "quoteVolume": "100", "count": 2},
        ]
        frame = normalize_binance_crypto_snapshot(payload)
        self.assertEqual(frame["Symbol"].tolist(), ["BTCUSDT"])
        self.assertEqual(frame.iloc[0]["Last"], 100.0)

    def test_snapshot_rejects_wrong_payload_and_empty_valid_universe(self):
        with self.assertRaisesRegex(ValueError, "list"):
            normalize_binance_crypto_snapshot({})
        with self.assertRaisesRegex(ValueError, "no valid"):
            normalize_binance_crypto_snapshot([{"symbol": "BTCUSDT", "lastPrice": "inf"}])


class BinanceOrderBookTests(unittest.TestCase):
    def test_order_book_normalizes_order_and_rejects_invalid_levels(self):
        bids, asks = normalize_binance_order_book({
            "bids": [["99", "2"], ["100", "1"], ["98", "0"], ["bad", "4"]],
            "asks": [["102", "2"], ["101", "3"]],
        }, 5)
        self.assertEqual(bids["Price"].tolist(), [100.0, 99.0])
        self.assertEqual(asks["Price"].tolist(), [101.0, 102.0])

    def test_order_book_rejects_crossed_book_and_invalid_depth(self):
        with self.assertRaisesRegex(ValueError, "crossed"):
            normalize_binance_order_book({"bids": [["102", "1"]], "asks": [["101", "1"]]}, 5)
        for limit in (0, 7, 2000, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                normalize_binance_order_book({"bids": [["99", "1"]], "asks": [["100", "1"]]}, limit)

    def test_order_book_api_rejects_invalid_symbol_before_network(self):
        with patch("trading_desk.requests.get") as get:
            with self.assertRaisesRegex(ValueError, "symbol"):
                crypto_order_book("BTC/USDT", 20)
            get.assert_not_called()

    def test_order_book_api_blocks_redirects(self):
        class Response:
            status_code = 302

            def raise_for_status(self):
                raise AssertionError("redirect must be rejected before status handling")

        with patch("trading_desk.requests.get", return_value=Response()):
            with self.assertRaisesRegex(RuntimeError, "redirects are blocked"):
                crypto_order_book("BTCUSDT", 20)


class PaperCryptoOrderValidationTests(unittest.TestCase):
    def test_paper_order_rejects_boolean_numeric_values(self):
        with self.assertRaisesRegex(ValueError, "cannot be boolean"):
            _paper_submit("Crypto", "BTCUSDT", "BUY", "MARKET", True, 100, None, 0)
        with self.assertRaisesRegex(ValueError, "cannot be boolean"):
            _paper_submit("Crypto", "BTCUSDT", "BUY", "LIMIT", 1, 100, True, 0)

    def test_paper_limit_order_never_fills_above_buy_limit(self):
        order = _paper_submit("Crypto", "BTCUSDT", "BUY", "LIMIT", 1, 100, 101, 500)
        self.assertEqual(order["Status"], "PAPER FILLED")
        self.assertLessEqual(order["Paper fill price"], 101)


if __name__ == "__main__":
    unittest.main()

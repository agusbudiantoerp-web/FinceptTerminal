import unittest
from unittest.mock import Mock, patch

from streamlit_app.intelligence_expansion import (
    _crypto_pair, _binance_public_get, fetch_binance_spot_microstructure
)


class CryptoPublicMarketTests(unittest.TestCase):
    def test_normalizes_pair(self):
        self.assertEqual(_crypto_pair(" btc/usdt "), "BTCUSDT")

    def test_rejects_invalid_pair(self):
        for value in ("", "BTC-USDT", "BTC USDT", "BTC/USDT/ETH"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _crypto_pair(value)

    def test_endpoint_allowlist_blocks_unknown_path(self):
        with self.assertRaises(ValueError):
            _binance_public_get("https://api.binance.com", "/api/v3/account", {})

    @patch("streamlit_app.intelligence_expansion.requests.get")
    def test_public_get_blocks_redirect(self, mocked_get):
        response = Mock(status_code=302)
        mocked_get.return_value = response
        with self.assertRaises(RuntimeError):
            _binance_public_get("https://api.binance.com", "/api/v3/depth", {"symbol": "BTCUSDT"})
        self.assertFalse(mocked_get.call_args.kwargs["allow_redirects"])

    @patch("streamlit_app.intelligence_expansion._binance_public_get")
    def test_microstructure_calculates_spread_and_imbalance(self, mocked):
        mocked.side_effect = [
            {"lastPrice": "100", "priceChangePercent": "2", "quoteVolume": "1000"},
            {"bids": [["99", "2"], ["98", "1"]], "asks": [["101", "1"], ["102", "1"]]},
            [{"price": "100", "qty": "0.5", "isBuyerMaker": False}],
        ]
        result = fetch_binance_spot_microstructure.__wrapped__("BTCUSDT")
        self.assertAlmostEqual(result["spread_bps"], (2 / 100) * 10000)
        self.assertGreater(result["imbalance"], 0)
        self.assertEqual(result["trades"].iloc[0]["side"], "BUYER-INITIATED")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import market_data_hub
from market_data_hub import validate_market_data_request, fetch_market_history, _symbols
from intelligence import _validate_groq_endpoint, _call_research_ai


class MarketProviderLimitTests(unittest.TestCase):
    def test_market_request_enforces_unique_symbol_limit_and_allowed_periods(self):
        symbols = [f"T{i}.JK" for i in range(30)]
        self.assertEqual(len(validate_market_data_request(symbols, "1y", "1d")), 30)
        with self.assertRaisesRegex(ValueError, "limited to 30"):
            validate_market_data_request(symbols + ["EXTRA.JK"], "1y", "1d")
        with self.assertRaisesRegex(ValueError, "period"):
            validate_market_data_request(["BBCA.JK"], "max", "1d")
        with self.assertRaisesRegex(ValueError, "interval"):
            validate_market_data_request(["BBCA.JK"], "1y", "1m")

    def test_market_ui_does_not_silently_truncate_over_limit_symbols(self):
        raw = ",".join(f"T{i}.JK" for i in range(31))
        parsed = _symbols(raw)
        self.assertEqual(len(parsed), 31)
        with patch.object(market_data_hub.yf, "Ticker") as ticker:
            with self.assertRaisesRegex(ValueError, "limited to 30"):
                fetch_market_history(parsed, "1y", "1d")
            ticker.assert_not_called()

    def test_market_request_rejects_unsafe_or_malformed_symbols(self):
        for symbols in ([], ["https://example.com"], ["A" * 33], ["BBCA.JK;DROP"]):
            with self.subTest(symbols=symbols), self.assertRaises(ValueError):
                validate_market_data_request(symbols, "1y", "1d")

    def test_market_history_diagnostics_redact_provider_exception_text(self):
        class FakeTicker:
            def __init__(self, symbol):
                self.symbol = symbol

            def history(self, **kwargs):
                raise RuntimeError("https://provider.example/?token=secret-value")

        with patch.object(market_data_hub.yf, "Ticker", FakeTicker):
            _, diagnostics = fetch_market_history(("BBCA.JK",), "1y", "1d")
        self.assertEqual(diagnostics.iloc[0]["Status"], "ERROR")
        self.assertNotIn("secret-value", diagnostics.iloc[0]["Message"])
        self.assertIn("details redacted", diagnostics.iloc[0]["Message"])


class GroqEndpointGuardTests(unittest.TestCase):
    def test_only_canonical_https_groq_endpoint_is_accepted(self):
        canonical = "https://api.groq.com/openai/v1/chat/completions"
        self.assertEqual(_validate_groq_endpoint(canonical), canonical)
        invalid = [
            "http://api.groq.com/openai/v1/chat/completions",
            "https://attacker.example/openai/v1/chat/completions",
            "https://api.groq.com.evil.example/openai/v1/chat/completions",
            "https://user:pass@api.groq.com/openai/v1/chat/completions",
            "https://api.groq.com/openai/v1/chat/completions?key=leak",
            "https://api.groq.com/openai/v1/chat/completions/redirect",
        ]
        for endpoint in invalid:
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                _validate_groq_endpoint(endpoint)

    def test_ai_request_does_not_send_credentials_to_custom_host(self):
        with patch("intelligence.requests.post") as post:
            with self.assertRaisesRegex(ValueError, "canonical HTTPS"):
                _call_research_ai("prompt", "system", "secret-key", "model", "https://attacker.example/chat")
            post.assert_not_called()

    def test_ai_provider_error_does_not_echo_response_body(self):
        class FakeResponse:
            status_code = 401

            def json(self):
                return {}

        with patch("intelligence.requests.post", return_value=FakeResponse()) as post:
            with self.assertRaisesRegex(RuntimeError, "details redacted") as caught:
                _call_research_ai("prompt", "system", "secret-key", "model",
                                  "https://api.groq.com/openai/v1/chat/completions")
            self.assertNotIn("secret-key", str(caught.exception))
            self.assertIs(post.call_args.kwargs["allow_redirects"], False)


if __name__ == "__main__":
    unittest.main()

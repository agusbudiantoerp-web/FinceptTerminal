import unittest
from unittest.mock import Mock
from streamlit_app.broker_connectivity import (
    PaperBrokerAdapter, AlpacaAdapter, BinancePublicAdapter, run_diagnostics,
    _alpaca_paper_endpoint
)

class BrokerConnectivityTests(unittest.TestCase):
    def test_paper_adapter_ready_without_credentials(self):
        result = PaperBrokerAdapter().check()
        self.assertEqual(result.status, "READY")
        self.assertEqual(result.mode, "SIMULATED")

    def test_alpaca_missing_credentials_is_not_configured(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {}, clear=True):
            result = AlpacaAdapter().check()
        self.assertEqual(result.status, "NOT CONFIGURED")

    def test_alpaca_success_does_not_expose_account_payload(self):
        from unittest.mock import patch
        response = Mock(status_code=200)
        response.json.return_value = {"status": "ACTIVE", "cash": "123456"}
        session = Mock()
        session.get.return_value = response
        with patch.dict("os.environ", {"ALPACA_API_KEY":"key", "ALPACA_SECRET_KEY":"secret"}, clear=True):
            result = AlpacaAdapter(session=session).check()
        self.assertEqual(result.status, "CONNECTED")
        self.assertNotIn("123456", result.detail)


    def test_alpaca_endpoint_allowlist_accepts_official_paper_host(self):
        self.assertEqual(
            _alpaca_paper_endpoint("https://paper-api.alpaca.markets"),
            "https://paper-api.alpaca.markets",
        )

    def test_alpaca_endpoint_allowlist_rejects_lookalike_hosts_and_paths(self):
        for endpoint in (
            "http://paper-api.alpaca.markets",
            "https://evil-paper-api.alpaca.markets",
            "https://paper-api.alpaca.markets.attacker.example",
            "https://user:secret@paper-api.alpaca.markets",
            "https://paper-api.alpaca.markets:8443",
            "https://paper-api.alpaca.markets/v2",
        ):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ValueError):
                    _alpaca_paper_endpoint(endpoint)

    def test_alpaca_redirect_is_blocked(self):
        from unittest.mock import patch
        response = Mock(status_code=302)
        session = Mock()
        session.get.return_value = response
        with patch.dict("os.environ", {
            "ALPACA_API_KEY": "key",
            "ALPACA_SECRET_KEY": "secret",
        }, clear=True):
            result = AlpacaAdapter(session=session).check()
        self.assertEqual(result.status, "BLOCKED")
        self.assertIn("redirect", result.detail.lower())
        self.assertFalse(session.get.call_args.kwargs.get("allow_redirects", True))

    def test_binance_public_api_status(self):
        response = Mock(status_code=200)
        session = Mock()
        session.get.return_value = response
        result = BinancePublicAdapter(session=session).check()
        self.assertEqual(result.status, "CONNECTED")

    def test_diagnostic_registry_dataframe(self):
        frame = run_diagnostics([PaperBrokerAdapter()])
        self.assertEqual(len(frame), 1)
        self.assertIn("Provider", frame.columns)

if __name__ == "__main__":
    unittest.main()

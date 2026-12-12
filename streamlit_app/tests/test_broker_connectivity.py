from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from broker_connectivity import IBKRAdapter, _ibkr_loopback_endpoint


class NoRequestSession:
    def __init__(self):
        self.called = False

    def get(self, *args, **kwargs):
        self.called = True
        raise AssertionError("Blocked URL must not trigger a network request.")


class BrokerConnectivitySecurityTests(unittest.TestCase):
    def test_accepts_localhost_and_ipv6_loopback_origins(self):
        self.assertEqual(
            _ibkr_loopback_endpoint("https://127.0.0.1:5000/"),
            "https://127.0.0.1:5000",
        )
        self.assertEqual(
            _ibkr_loopback_endpoint("https://[::1]:5000"),
            "https://[::1]:5000",
        )
        self.assertEqual(
            _ibkr_loopback_endpoint("http://localhost:5000"),
            "http://localhost:5000",
        )

    def test_rejects_remote_hosts_and_url_injection_components(self):
        invalid = [
            "https://example.com:5000",
            "https://localhost.evil.test:5000",
            "https://user:secret@localhost:5000",
            "https://localhost:5000/v1/api",
            "https://localhost:5000?next=https://evil.test",
            "https://localhost:5000#fragment",
            "ftp://localhost:5000",
            "https://localhost:0",
            "https://localhost:not-a-port",
        ]
        for value in invalid:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _ibkr_loopback_endpoint(value)

    def test_adapter_blocks_invalid_gateway_before_network_access(self):
        session = NoRequestSession()
        adapter = IBKRAdapter(session=session)
        import os
        previous = os.environ.get("IBKR_GATEWAY_URL")
        try:
            os.environ["IBKR_GATEWAY_URL"] = "https://user:pass@localhost:5000"
            result = adapter.check()
        finally:
            if previous is None:
                os.environ.pop("IBKR_GATEWAY_URL", None)
            else:
                os.environ["IBKR_GATEWAY_URL"] = previous
        self.assertEqual(result.status, "BLOCKED")
        self.assertFalse(session.called)


if __name__ == "__main__":
    unittest.main()

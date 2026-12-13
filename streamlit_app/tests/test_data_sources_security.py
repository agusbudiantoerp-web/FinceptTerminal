from __future__ import annotations

import unittest

import requests

from data_sources import safe_connector_error


class ConnectorDiagnosticSecurityTests(unittest.TestCase):
    def test_error_message_never_includes_request_url_or_secret(self):
        secret = "test-secret-do-not-leak"
        exc = requests.HTTPError(
            f"401 Client Error: Unauthorized for url: https://example.test/api?apikey={secret}"
        )
        message = safe_connector_error(exc)
        self.assertNotIn(secret, message)
        self.assertNotIn("apikey=", message)
        self.assertIn("details redacted", message)

    def test_http_status_is_reported_without_response_body(self):
        response = requests.Response()
        response.status_code = 429
        exc = requests.HTTPError("rate limit", response=response)
        message = safe_connector_error(exc)
        self.assertIn("HTTP 429", message)
        self.assertNotIn("rate limit", message)


if __name__ == "__main__":
    unittest.main()

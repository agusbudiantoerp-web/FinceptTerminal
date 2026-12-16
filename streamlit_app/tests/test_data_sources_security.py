from __future__ import annotations

import unittest

import requests

from data_sources import connector_health_grade, safe_connector_error, summarize_connector_health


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

    def test_gemini_probe_uses_secret_parameter_and_never_returns_it(self):
        from unittest.mock import Mock, patch
        from data_sources import probe_gemini

        response = Mock()
        response.status_code = 200
        response.json.return_value = {"models": [{"name": "models/gemini-test"}]}
        with patch("data_sources.requests.get", return_value=response) as get:
            detail = probe_gemini("private-gemini-key")
        self.assertEqual(get.call_args.kwargs["params"]["key"], "private-gemini-key")
        self.assertNotIn("private-gemini-key", detail)
        self.assertIn("1 model entries", detail)

    def test_gemini_probe_rejects_missing_key(self):
        from data_sources import probe_gemini
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            probe_gemini("")


class ConnectorHealthSummaryTests(unittest.TestCase):
    def test_health_summary_uses_latest_result_and_observed_history(self):
        history = [
            {"Provider": "Yahoo Finance", "Result": "PASSED", "Latency (s)": 0.2},
            {"Provider": "GDELT", "Result": "FAILED", "Latency (s)": 1.0},
            {"Provider": "Yahoo Finance", "Result": "FAILED", "Latency (s)": 0.4},
            {"Provider": "Yahoo Finance", "Result": "PASSED", "Latency (s)": 0.3},
        ]
        result = summarize_connector_health(history)
        yahoo = next(row for row in result if row["Provider"] == "Yahoo Finance")
        gdelt = next(row for row in result if row["Provider"] == "GDELT")
        self.assertEqual(yahoo["Latest result"], "PASSED")
        self.assertEqual(yahoo["Checks"], 3)
        self.assertEqual(yahoo["Passed"], 2)
        self.assertEqual(yahoo["Health"], "DEGRADED")
        self.assertEqual(yahoo["Median latency (s)"], 0.3)
        self.assertEqual(gdelt["Health"], "UNAVAILABLE")

    def test_connector_health_grade_rejects_inconsistent_or_invalid_counts(self):
        self.assertEqual(connector_health_grade({"checks": 0, "passed": 0}), "NOT TESTED")
        self.assertEqual(connector_health_grade({"checks": 2, "passed": 2}), "HEALTHY")
        for summary in [
            {"checks": -1, "passed": 0},
            {"checks": 1, "passed": 2},
            {"checks": True, "passed": 0},
            {"checks": 2, "passed": 1.0},
            None,
        ]:
            with self.subTest(summary=summary), self.assertRaises(ValueError):
                connector_health_grade(summary)

    def test_empty_health_history_is_empty_and_invalid_rows_rejected(self):
        self.assertEqual(summarize_connector_health([]), [])
        for history in [
            [{"Provider": "", "Result": "PASSED", "Latency (s)": 0.1}],
            [{"Provider": "X", "Result": "UNKNOWN", "Latency (s)": 0.1}],
            [{"Provider": "X", "Result": "PASSED", "Latency (s)": float("inf")}],
            [{"Provider": "X", "Result": "PASSED", "Latency (s)": -0.1}],
        ]:
            with self.subTest(history=history), self.assertRaises(ValueError):
                summarize_connector_health(history)


if __name__ == "__main__":
    unittest.main()

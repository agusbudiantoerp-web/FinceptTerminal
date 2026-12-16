import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_servers import _append_mcp_audit, _mcp_permission_key, _validate_mcp_timeout

def test_timeout_bounds():
    assert _validate_mcp_timeout(5) == 5 and _validate_mcp_timeout(120) == 120
    for value in (True, 4, 121, 5.5, "30"):
        with pytest.raises(ValueError): _validate_mcp_timeout(value)

def test_permission_is_scoped_to_endpoint_and_tool():
    key = _mcp_permission_key("https://example.com/mcp", "lookup")
    assert key == "https://example.com/mcp::lookup"
    assert _mcp_permission_key("https://example.com/mcp", "other") != key

def test_audit_is_bounded_and_metadata_only():
    audit = []
    for i in range(205): _append_mcp_audit(audit, "https://example.com/mcp", "lookup", "success", i)
    assert len(audit) == 200 and audit[-1]["duration_ms"] == 204
    assert set(audit[-1]) == {"timestamp", "endpoint", "tool", "status", "duration_ms", "error"}

def test_audit_rejects_invalid_records():
    with pytest.raises(ValueError): _append_mcp_audit([], "https://example.com/mcp", "x", "pending", 1)
    with pytest.raises(ValueError): _append_mcp_audit([], "https://example.com/mcp", "x", "error", -1)


def test_tool_arguments_reject_non_finite_json_numbers_at_any_depth():
    from mcp_servers import _validate_tool_arguments

    schema = {
        "type": "object",
        "properties": {
            "price": {"type": "number"},
            "nested": {"type": "object", "properties": {
                "weights": {"type": "array", "items": {"type": "number"}}
            }},
        },
    }
    for arguments in (
        {"price": float("nan")},
        {"price": float("inf")},
        {"nested": {"weights": [1.0, float("-inf")]}},
    ):
        with pytest.raises(ValueError, match="finite JSON numbers"):
            _validate_tool_arguments(arguments, schema)


def test_tool_arguments_reject_non_json_values_even_when_schema_is_open():
    from mcp_servers import _validate_tool_arguments

    with pytest.raises(ValueError, match="non-JSON"):
        _validate_tool_arguments({"payload": object()}, {"type": "object"})


def test_mcp_result_requires_structured_content_and_blocks_errors():
    from mcp_servers import _validate_mcp_tool_result
    with pytest.raises(ValueError, match="structuredContent"):
        _validate_mcp_tool_result({"content": [{"type": "text", "text": "{}"}]})
    with pytest.raises(ValueError, match="isError"):
        _validate_mcp_tool_result({"isError": True, "structuredContent": {"price": 1}})


def test_mcp_result_checks_advertised_output_schema_and_fingerprint():
    from mcp_servers import _validate_mcp_tool_result
    schema = {"type": "object", "required": ["price"], "properties": {"price": {"type": "number", "minimum": 0}}}
    valid = _validate_mcp_tool_result({"structuredContent": {"price": 12.5}}, schema)
    assert valid["schema_status"] == "passed"
    assert len(valid["result_sha256"]) == 64
    with pytest.raises(ValueError, match="price"):
        _validate_mcp_tool_result({"structuredContent": {"price": -1}}, schema)


def test_mcp_result_rejects_non_finite_and_oversized_payloads():
    from mcp_servers import _validate_mcp_tool_result
    with pytest.raises(ValueError, match="non-finite"):
        _validate_mcp_tool_result({"structuredContent": {"price": float("nan")}})
    with pytest.raises(ValueError, match="2 MB"):
        _validate_mcp_tool_result({"structuredContent": {"payload": "x" * 2_000_001}})

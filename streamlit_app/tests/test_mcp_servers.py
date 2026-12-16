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

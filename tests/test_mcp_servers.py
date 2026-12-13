from types import SimpleNamespace

import pytest

import mcp_servers


def test_endpoint_requires_https():
    with pytest.raises(ValueError):
        mcp_servers._validate_endpoint("http://example.com/mcp")


@pytest.mark.parametrize("url", [
    "https://localhost/mcp",
    "https://127.0.0.1/mcp",
    "https://10.0.0.5/mcp",
    "https://[::1]/mcp",
    "https://service.internal/mcp",
])
def test_endpoint_blocks_local_and_private_targets(url):
    with pytest.raises(ValueError):
        mcp_servers._validate_endpoint(url)


def test_endpoint_rejects_embedded_credentials_and_fragment():
    with pytest.raises(ValueError):
        mcp_servers._validate_endpoint("https://user:pass@example.com/mcp")
    with pytest.raises(ValueError):
        mcp_servers._validate_endpoint("https://example.com/mcp#fragment")


def test_endpoint_accepts_public_https_hostname():
    assert mcp_servers._validate_endpoint("https://mcp.example.com/rpc") == "https://mcp.example.com/rpc"


def test_decode_json_rpc_result():
    response = SimpleNamespace(
        status_code=200,
        content=b'{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}',
        headers={"Content-Type": "application/json"},
        json=lambda: {"jsonrpc": "2.0", "id": 1, "result": {"tools": []}},
        text="",
    )
    assert mcp_servers._decode_response(response)["result"]["tools"] == []


def test_decode_sse_json_rpc_result():
    response = SimpleNamespace(
        status_code=200,
        content=b'data: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"ping"}]}}\n\n',
        headers={"Content-Type": "text/event-stream"},
        text='event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"ping"}]}}\n\n',
    )
    result = mcp_servers._decode_response(response)
    assert result["result"]["tools"][0]["name"] == "ping"


def test_decode_json_rpc_error_is_reported():
    response = SimpleNamespace(
        status_code=200,
        content=b'{"error":{"code":-32601,"message":"Method not found"}}',
        headers={"Content-Type": "application/json"},
        json=lambda: {"error": {"code": -32601, "message": "Method not found"}},
        text="",
    )
    with pytest.raises(RuntimeError, match="Method not found"):
        mcp_servers._decode_response(response)



def test_tool_schema_validation_accepts_valid_nested_arguments():
    schema = {
        "type": "object",
        "required": ["symbol", "options"],
        "additionalProperties": False,
        "properties": {
            "symbol": {"type": "string", "minLength": 1, "maxLength": 12},
            "options": {
                "type": "object",
                "required": ["limit"],
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "enabled": {"type": "boolean"},
                },
            },
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        },
    }
    mcp_servers._validate_tool_arguments(
        {"symbol": "BBCA.JK", "options": {"limit": 20, "enabled": True}, "tags": ["idx"]},
        schema,
    )


@pytest.mark.parametrize("arguments, message", [
    ({"options": {"limit": 2}}, "Missing required"),
    ({"symbol": "BBCA.JK", "options": {"limit": 101}}, "exceeds its maximum"),
    ({"symbol": "BBCA.JK", "options": {"limit": True}}, "must be integer"),
    ({"symbol": "BBCA.JK", "options": {"limit": 2}, "unexpected": 1}, "Unsupported argument"),
    ({"symbol": "", "options": {"limit": 2}}, "shorter than allowed"),
])
def test_tool_schema_validation_rejects_invalid_arguments(arguments, message):
    schema = {
        "type": "object",
        "required": ["symbol", "options"],
        "additionalProperties": False,
        "properties": {
            "symbol": {"type": "string", "minLength": 1},
            "options": {
                "type": "object",
                "required": ["limit"],
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100}},
            },
        },
    }
    with pytest.raises(ValueError, match=message):
        mcp_servers._validate_tool_arguments(arguments, schema)


def test_tool_schema_validation_rejects_non_object_schema():
    with pytest.raises(ValueError, match="JSON object"):
        mcp_servers._validate_tool_arguments({"x": 1}, {"type": "array"})



def test_tool_call_surfaces_remote_is_error(monkeypatch):
    def fake_post_rpc(*args, **kwargs):
        return {
            "jsonrpc": "2.0",
            "id": 100,
            "result": {
                "isError": True,
                "content": [{"type": "text", "text": "Permission denied by remote server"}],
            },
        }, "session-1"

    monkeypatch.setattr(mcp_servers, "_post_rpc", fake_post_rpc)
    with pytest.raises(RuntimeError, match="Permission denied"):
        mcp_servers._call_remote_tool(
            "https://mcp.example.com/rpc", "", "session-1", "restricted_tool", {}
        )


def test_tool_call_returns_success_payload(monkeypatch):
    expected = {"content": [{"type": "text", "text": "pong"}], "isError": False}

    def fake_post_rpc(*args, **kwargs):
        return {"jsonrpc": "2.0", "id": 100, "result": expected}, "session-2"

    monkeypatch.setattr(mcp_servers, "_post_rpc", fake_post_rpc)
    result, session_id = mcp_servers._call_remote_tool(
        "https://mcp.example.com/rpc", "", None, "ping", {}
    )
    assert result == expected
    assert session_id == "session-2"

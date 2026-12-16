from __future__ import annotations

import ipaddress
import math
import json
import socket
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
import pandas as pd
import streamlit as st


PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "Ulil Financial Terminal", "version": "1.1.0"}


def _validate_endpoint(endpoint: str) -> str:
    value = endpoint.strip()
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname or not parsed.netloc:
        raise ValueError("Remote MCP endpoint must use a valid HTTPS URL.")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("Credentials and URL fragments are not allowed in the endpoint.")
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError("Local and internal network endpoints are blocked in the hosted terminal.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise ValueError("Private, loopback, link-local and reserved IP addresses are blocked.")
    return value


def _assert_public_dns(endpoint: str) -> None:
    host = urlparse(_validate_endpoint(endpoint)).hostname
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)}
    except OSError as exc:
        raise RuntimeError(f"Could not resolve MCP host: {exc}") from exc
    if not addresses:
        raise RuntimeError("MCP host did not resolve to an IP address.")
    for raw in addresses:
        if not ipaddress.ip_address(raw).is_global:
            raise ValueError("MCP host resolves to a private or reserved network address; connection blocked.")


def _decode_response(response: requests.Response):
    if response.status_code == 202 or not response.content:
        return None
    content_type = response.headers.get("Content-Type", "").lower()
    if "application/json" in content_type:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("error"):
            error = payload["error"]
            raise RuntimeError(f"MCP JSON-RPC error {error.get('code', '')}: {error.get('message', error)}")
        return payload
    if "text/event-stream" in content_type:
        messages = []
        for line in response.text.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw and raw != "[DONE]":
                    try:
                        messages.append(json.loads(raw))
                    except json.JSONDecodeError:
                        continue
        if not messages:
            return {"event_stream": response.text[:8000]}
        last = messages[-1]
        if isinstance(last, dict) and last.get("error"):
            error = last["error"]
            raise RuntimeError(f"MCP JSON-RPC error {error.get('code', '')}: {error.get('message', error)}")
        return last
    return {"transport_response": response.text[:8000], "content_type": content_type}


def _post_rpc(endpoint: str, body: dict, token: str = "", session_id: str | None = None,
              timeout: int = 20):
    _assert_public_dns(endpoint)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": PROTOCOL_VERSION,
    }
    if token.strip():
        headers["Authorization"] = "Bearer " + token.strip()
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    response = requests.post(endpoint, json=body, headers=headers, timeout=timeout,
                             allow_redirects=False)
    if 300 <= response.status_code < 400:
        raise RuntimeError("MCP endpoint redirects are blocked; use its canonical HTTPS endpoint.")
    response.raise_for_status()
    return _decode_response(response), response.headers.get("Mcp-Session-Id") or session_id


def _initialize_remote(endpoint: str, token: str = "", timeout: int = 20) -> dict:
    url = _validate_endpoint(endpoint)
    payload, session_id = _post_rpc(url, {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": CLIENT_INFO,
        },
    }, token, timeout=timeout)
    if not isinstance(payload, dict) or "result" not in payload:
        raise RuntimeError("MCP server did not return a valid initialize result.")
    result = payload["result"]
    _post_rpc(url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, token,
              session_id=session_id, timeout=timeout)
    return {
        "endpoint": url,
        "session_id": session_id,
        "protocol_version": result.get("protocolVersion", PROTOCOL_VERSION),
        "server_info": result.get("serverInfo", {}),
        "capabilities": result.get("capabilities", {}),
        "instructions": result.get("instructions", ""),
    }


def _list_remote_tools(endpoint: str, token: str, session_id: str | None = None,
                       timeout: int = 20) -> tuple[list[dict], str | None]:
    tools: list[dict] = []
    cursor = None
    next_id = 10
    for _ in range(20):
        params = {"cursor": cursor} if cursor else {}
        payload, session_id = _post_rpc(endpoint, {
            "jsonrpc": "2.0", "id": next_id, "method": "tools/list", "params": params,
        }, token, session_id=session_id, timeout=timeout)
        next_id += 1
        if not isinstance(payload, dict) or "result" not in payload:
            raise RuntimeError("MCP server did not return a valid tools/list result.")
        result = payload["result"]
        tools.extend(result.get("tools", []))
        cursor = result.get("nextCursor")
        if not cursor:
            break
    if cursor:
        raise RuntimeError("MCP tool catalogue exceeded the 20-page safety limit.")
    return tools, session_id


def _call_remote_tool(endpoint: str, token: str, session_id: str | None,
                      tool_name: str, arguments: dict, timeout: int = 60) -> tuple[dict, str | None]:
    payload, session_id = _post_rpc(endpoint, {
        "jsonrpc": "2.0", "id": 100, "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }, token, session_id=session_id, timeout=timeout)
    if not isinstance(payload, dict) or "result" not in payload:
        raise RuntimeError("MCP server did not return a valid tools/call result.")
    result = payload["result"]
    if not isinstance(result, dict):
        raise RuntimeError("MCP tools/call result must be a JSON object.")
    if result.get("isError") is True:
        blocks = result.get("content", [])
        messages = [
            str(block.get("text", "")).strip()
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
        ] if isinstance(blocks, list) else []
        detail = "; ".join(messages)[:1200] or "The remote tool reported an execution error."
        raise RuntimeError(f"MCP tool execution error: {detail}")
    return result, session_id



def _validate_tool_arguments(arguments: dict, schema: dict) -> None:
    """Validate the JSON object against the MCP tool's advertised input schema.

    This intentionally supports the common JSON Schema constraints used by MCP
    tools without evaluating arbitrary schema extensions or remote references.
    """
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    def ensure_finite_json(value, path="arguments"):
        if value is None or isinstance(value, (str, bool, int)):
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"{path} must contain only finite JSON numbers.")
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                ensure_finite_json(item, f"{path}[{index}]")
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError(f"{path} contains a non-string object key.")
                ensure_finite_json(item, f"{path}.{key}")
            return
        raise ValueError(f"{path} contains a non-JSON value.")

    ensure_finite_json(arguments)
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        raise ValueError("MCP tool input schema must describe a JSON object.")
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        raise ValueError("MCP tool input schema is malformed.")
    missing = [key for key in required if isinstance(key, str) and key not in arguments]
    if missing:
        raise ValueError("Missing required argument(s): " + ", ".join(missing))
    if schema.get("additionalProperties") is False:
        extra = sorted(set(arguments) - set(properties))
        if extra:
            raise ValueError("Unsupported argument(s): " + ", ".join(extra))

    def check(value, rule, path):
        if not isinstance(rule, dict):
            raise ValueError(f"Invalid schema for {path}.")
        kind = rule.get("type")
        checks = {
            "object": lambda v: isinstance(v, dict),
            "array": lambda v: isinstance(v, list),
            "string": lambda v: isinstance(v, str),
            "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
            "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
            "boolean": lambda v: isinstance(v, bool),
            "null": lambda v: v is None,
        }
        if kind in checks and not checks[kind](value):
            raise ValueError(f"{path} must be {kind}.")
        if "enum" in rule and value not in rule["enum"]:
            raise ValueError(f"{path} must be one of the advertised enum values.")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in rule and value < rule["minimum"]:
                raise ValueError(f"{path} is below its minimum.")
            if "maximum" in rule and value > rule["maximum"]:
                raise ValueError(f"{path} exceeds its maximum.")
        if isinstance(value, str):
            if "minLength" in rule and len(value) < rule["minLength"]:
                raise ValueError(f"{path} is shorter than allowed.")
            if "maxLength" in rule and len(value) > rule["maxLength"]:
                raise ValueError(f"{path} exceeds the maximum length.")
        if isinstance(value, list):
            if "minItems" in rule and len(value) < rule["minItems"]:
                raise ValueError(f"{path} has too few items.")
            if "maxItems" in rule and len(value) > rule["maxItems"]:
                raise ValueError(f"{path} has too many items.")
            item_rule = rule.get("items")
            if isinstance(item_rule, dict):
                for index, item in enumerate(value):
                    check(item, item_rule, f"{path}[{index}]")
        if isinstance(value, dict):
            child_props = rule.get("properties", {})
            child_required = rule.get("required", [])
            if not isinstance(child_props, dict) or not isinstance(child_required, list):
                raise ValueError(f"{path} has a malformed object schema.")
            absent = [key for key in child_required if isinstance(key, str) and key not in value]
            if absent:
                raise ValueError(f"{path} is missing: " + ", ".join(absent))
            if rule.get("additionalProperties") is False:
                extra = sorted(set(value) - set(child_props))
                if extra:
                    raise ValueError(f"{path} contains unsupported field(s): " + ", ".join(extra))
            for key, child in value.items():
                if key in child_props:
                    check(child, child_props[key], f"{path}.{key}")

    for key, value in arguments.items():
        if key in properties:
            check(value, properties[key], key)





def _mcp_permission_key(endpoint, tool_name):
    clean = _validate_endpoint(endpoint).rstrip("/").lower()
    name = str(tool_name or "").strip()
    if not name or len(name) > 200: raise ValueError("MCP tool name is invalid.")
    return "{}::{}".format(clean, name)

def _validate_mcp_timeout(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 5 <= value <= 120:
        raise ValueError("MCP timeout must be an integer between 5 and 120 seconds.")
    return value

def _append_mcp_audit(audit, endpoint, tool_name, status, duration_ms, error=""):
    if not isinstance(audit, list) or status not in {"success", "error"}: raise ValueError("Invalid MCP audit record.")
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or duration_ms < 0: raise ValueError("Invalid MCP audit duration.")
    audit.append({"timestamp": datetime.now(timezone.utc).isoformat(), "endpoint": _validate_endpoint(endpoint), "tool": str(tool_name)[:200], "status": status, "duration_ms": duration_ms, "error": str(error)[:400] if status == "error" else ""})
    del audit[:-200]
    return audit



def _validate_mcp_tool_result(result: dict, output_schema: dict | None = None) -> dict:
    """Validate MCP result envelope and structured payload before Data Mapping."""
    if not isinstance(result, dict):
        raise ValueError("MCP tool result must be a JSON object.")
    if result.get("isError") is True:
        raise ValueError("MCP tool returned isError=true; result cannot be used as evidence.")
    try:
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("MCP tool result contains non-finite or non-JSON values.") from exc
    size = len(encoded.encode("utf-8"))
    if size > 2_000_000:
        raise ValueError("MCP result exceeds the 2 MB validation limit.")
    structured = result.get("structuredContent")
    if not isinstance(structured, (dict, list)):
        raise ValueError("MCP result has no structuredContent object or array; unstructured text cannot be promoted as evidence.")
    if isinstance(structured, list) and len(structured) > 10_000:
        raise ValueError("MCP result exceeds the 10,000-row validation limit.")
    schema_status = "structural_only"
    if output_schema is not None:
        if not isinstance(output_schema, dict):
            raise ValueError("MCP outputSchema is malformed.")
        expected = output_schema.get("type", "object")
        if expected == "object" and isinstance(structured, dict):
            _validate_tool_arguments(structured, output_schema)
        elif expected == "array" and isinstance(structured, list):
            item_schema = output_schema.get("items")
            if not isinstance(item_schema, dict):
                raise ValueError("MCP array outputSchema must define item constraints.")
            for index, item in enumerate(structured):
                _validate_schema_value(item, item_schema, f"structuredContent[{index}]")
        else:
            raise ValueError("MCP structuredContent does not match advertised outputSchema.")
        schema_status = "passed"
    return {
        "schema_status": schema_status,
        "result_sha256": __import__("hashlib").sha256(encoded.encode("utf-8")).hexdigest(),
        "result_bytes": size,
        "row_count": len(structured) if isinstance(structured, list) else 1,
    }


def _validate_schema_value(value, rule, path):
    if not isinstance(rule, dict):
        raise ValueError(f"Invalid output schema at {path}.")
    kind = rule.get("type")
    checks = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if kind in checks and not checks[kind](value):
        raise ValueError(f"{path} must be {kind}.")
    if "enum" in rule and value not in rule["enum"]:
        raise ValueError(f"{path} must match advertised enum.")
    if isinstance(value, dict):
        properties, required = rule.get("properties", {}), rule.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise ValueError(f"{path} has malformed object constraints.")
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"{path} is missing required fields: " + ", ".join(missing))
        if rule.get("additionalProperties") is False and set(value) - set(properties):
            raise ValueError(f"{path} contains fields not allowed by outputSchema.")
        for key, item in value.items():
            if key in properties:
                _validate_schema_value(item, properties[key], f"{path}.{key}")
    if isinstance(value, list):
        if "maxItems" in rule and len(value) > rule["maxItems"]:
            raise ValueError(f"{path} exceeds outputSchema maxItems.")
        if "minItems" in rule and len(value) < rule["minItems"]:
            raise ValueError(f"{path} is below outputSchema minItems.")
        if isinstance(rule.get("items"), dict):
            for index, item in enumerate(value):
                _validate_schema_value(item, rule["items"], f"{path}[{index}]")
    if isinstance(value, str) and "maxLength" in rule and len(value) > rule["maxLength"]:
        raise ValueError(f"{path} exceeds outputSchema maxLength.")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in rule and value < rule["minimum"]:
            raise ValueError(f"{path} is below outputSchema minimum.")
        if "maximum" in rule and value > rule["maximum"]:
            raise ValueError(f"{path} exceeds outputSchema maximum.")


def _mcp_result_to_frame(result: dict) -> pd.DataFrame:
    """Normalize a bounded, user-selected MCP result for the Data Mapping review queue."""
    if not isinstance(result, dict):
        raise ValueError("MCP result must be a JSON object.")
    try:
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("MCP result is not finite JSON data.") from exc
    if len(encoded.encode("utf-8")) > 2_000_000:
        raise ValueError("MCP result exceeds the 2 MB Data Mapping handoff limit.")
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        frame = pd.json_normalize([structured], sep=".")
    elif isinstance(structured, list):
        if len(structured) > 10_000:
            raise ValueError("MCP result exceeds the 10,000-row handoff limit.")
        frame = pd.json_normalize(structured, sep=".") if structured and all(
            isinstance(item, dict) for item in structured
        ) else pd.DataFrame({"value": structured})
    else:
        blocks = result.get("content", [])
        records = []
        if isinstance(blocks, list):
            for block in blocks:
                if not isinstance(block, dict) or block.get("type") != "text":
                    continue
                raw = str(block.get("text", ""))
                try:
                    parsed = json.loads(raw)
                except (json.JSONDecodeError, ValueError):
                    parsed = {"text": raw}
                if isinstance(parsed, dict):
                    records.append(parsed)
                elif isinstance(parsed, list):
                    records.extend(item if isinstance(item, dict) else {"value": item} for item in parsed)
                else:
                    records.append({"value": parsed})
        frame = pd.json_normalize(records, sep=".") if records else pd.json_normalize([result], sep=".")
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("MCP result contains no tabular data to map.")
    if len(frame) > 10_000 or len(frame.columns) > 200:
        raise ValueError("MCP result exceeds the Data Mapping row or column safety limit.")
    if not frame.columns.is_unique:
        raise ValueError("MCP result produces duplicate flattened field names.")
    return frame


def mcp_servers_page() -> None:
    st.title("MCP SERVER CONNECTION MANAGER")
    st.caption("Connect to remote Model Context Protocol servers over HTTPS, inspect their tools and invoke a selected tool with explicit user confirmation. Local stdio processes are not available in this hosted app.")
    if "ulil_mcp_audit" not in st.session_state:
        st.session_state["ulil_mcp_audit"] = []
    if "ulil_mcp_permissions" not in st.session_state:
        st.session_state["ulil_mcp_permissions"] = []
    if "ulil_mcp_profiles" not in st.session_state:
        st.session_state["ulil_mcp_profiles"] = []
    with st.form("ulil_mcp_add"):
        name = st.text_input("Connection name", placeholder="Research MCP")
        endpoint = st.text_input("Remote MCP HTTPS endpoint", placeholder="https://example.com/mcp")
        token = st.text_input("Bearer token (optional)", type="password")
        save = st.form_submit_button("SAVE SESSION PROFILE")
    if save:
        try:
            clean = _validate_endpoint(endpoint)
            profiles = st.session_state["ulil_mcp_profiles"]
            if any(p["endpoint"] == clean for p in profiles):
                st.warning("This endpoint is already configured.")
            else:
                profiles.append({"name": name.strip() or clean, "endpoint": clean, "token": token})
                st.session_state["ulil_mcp_profiles"] = profiles
                st.success("Connection profile saved in this session. Tokens are excluded from exports.")
        except ValueError as exc:
            st.error(str(exc))
    profiles = st.session_state["ulil_mcp_profiles"]
    if not profiles:
        st.info("No MCP connection profiles configured.")
        return
    labels = [f"{i + 1}. {p['name']}" for i, p in enumerate(profiles)]
    index = st.selectbox("Configured connection", range(len(labels)), format_func=lambda i: labels[i])
    profile = profiles[index]
    endpoint, token = profile["endpoint"], profile["token"]
    st.code(endpoint)
    a, b = st.columns(2)
    with a:
        if st.button("INITIALIZE & DISCOVER TOOLS", type="primary"):
            try:
                handshake = _initialize_remote(endpoint, token)
                tools, session_id = _list_remote_tools(endpoint, token, handshake["session_id"])
                handshake["session_id"] = session_id
                st.session_state["ulil_mcp_active"] = {
                    "endpoint": endpoint, "handshake": handshake, "tools": tools,
                    "token": token, "session_id": session_id,
                }
                st.success(f"Connected. Discovered {len(tools)} tool(s).")
            except Exception as exc:
                st.error(f"MCP discovery failed: {type(exc).__name__}: {exc}")
    with b:
        if st.button("REMOVE PROFILE"):
            profiles.pop(index)
            st.session_state["ulil_mcp_profiles"] = profiles
            active = st.session_state.get("ulil_mcp_active", {})
            if active.get("endpoint") == endpoint:
                st.session_state.pop("ulil_mcp_active", None)
            st.rerun()
    active = st.session_state.get("ulil_mcp_active", {})
    if active.get("endpoint") != endpoint:
        st.info("Initialize the endpoint to retrieve its server capabilities and tool catalogue.")
    else:
        handshake = active["handshake"]
        st.subheader("Server information")
        st.write(handshake.get("server_info") or {"name": "Not supplied by server"})
        st.caption(f"Protocol: {handshake.get('protocol_version')} · Tools discovered: {len(active['tools'])}")
        if handshake.get("instructions"):
            with st.expander("Server instructions"):
                st.write(handshake["instructions"])
        tool_list = active["tools"]
        if not tool_list:
            st.info("The server exposes no tools through tools/list.")
        else:
            names = [str(item.get("name", "")) for item in tool_list]
            selected_name = st.selectbox("Available MCP tool", names, key=f"ulil_mcp_tool_{index}")
            selected = next(item for item in tool_list if item.get("name") == selected_name)
            st.write(selected.get("description", "No description supplied."))
            schema = selected.get("inputSchema", {"type": "object", "properties": {}})
            with st.expander("Tool input schema"):
                st.json(schema)
            raw_args = st.text_area("Tool arguments (JSON object)", value="{}", height=150,
                                    key=f"ulil_mcp_args_{index}_{selected_name}")
            permission_key = _mcp_permission_key(endpoint, selected_name)
            remembered = permission_key in st.session_state["ulil_mcp_permissions"]
            authorize = st.checkbox("I reviewed the tool and authorize this remote MCP call.", value=remembered, key=f"ulil_mcp_authorize_{index}_{selected_name}")
            remember = st.checkbox("Remember approval for this endpoint and tool in this session", value=remembered, key=f"ulil_mcp_remember_{index}_{selected_name}")
            timeout_seconds = st.number_input("Tool timeout (seconds)", min_value=5, max_value=120, value=60, step=5, key=f"ulil_mcp_timeout_{index}_{selected_name}")
            if st.button("INVOKE SELECTED MCP TOOL", type="primary", disabled=not authorize, key=f"ulil_mcp_invoke_{index}_{selected_name}"):
                started = time.monotonic()
                try:
                    arguments = json.loads(raw_args or "{}")
                    _validate_tool_arguments(arguments, schema)
                    timeout_value = _validate_mcp_timeout(int(timeout_seconds))
                    if remember and permission_key not in st.session_state["ulil_mcp_permissions"]: st.session_state["ulil_mcp_permissions"].append(permission_key)
                    result, session_id = _call_remote_tool(endpoint, token, active.get("session_id"), selected_name, arguments, timeout=timeout_value)
                    active["session_id"] = session_id
                    st.session_state["ulil_mcp_active"] = active
                    st.session_state["ulil_mcp_last_tool_result"] = result
                    _append_mcp_audit(st.session_state["ulil_mcp_audit"], endpoint, selected_name, "success", int((time.monotonic() - started) * 1000))
                    st.success("MCP tool call completed.")
                except Exception as exc:
                    _append_mcp_audit(st.session_state["ulil_mcp_audit"], endpoint, selected_name, "error", int((time.monotonic() - started) * 1000), "{}: {}".format(type(exc).__name__, exc))
                    st.error(f"MCP tool call failed: {type(exc).__name__}: {exc}")
        if st.session_state.get("ulil_mcp_last_tool_result") is not None:
            with st.expander("Last MCP tool result", expanded=True):
                st.json(st.session_state["ulil_mcp_last_tool_result"])
            if st.button("SEND MCP RESULT TO DATA MAPPING REVIEW", key="mcp_result_to_mapping"):
                try:
                    result = st.session_state["ulil_mcp_last_tool_result"]
                    result_validation = _validate_mcp_tool_result(result, selected.get("outputSchema"))
                    frame = _mcp_result_to_frame(result)
                    st.session_state["mapping_handoff_frame"] = frame.copy(deep=True)
                    st.session_state["mapping_handoff_label"] = f"MCP · {selected_name}"
                    st.session_state["mapping_handoff_provenance"] = {
                        "source_type": "remote_mcp", "endpoint": endpoint,
                        "tool_name": selected_name, "result_sha256": result_validation["result_sha256"],
                        "result_bytes": result_validation["result_bytes"],
                        "result_rows": result_validation["row_count"],
                        "output_schema_status": result_validation["schema_status"],
                        "human_mapping_review_required": True,
                    }
                    st.success(
                        f"Structural validation passed ({result_validation['schema_status']}). "
                        f"Prepared {len(frame):,} row(s) × {len(frame.columns)} field(s). "
                        "Data Mapping schema and row diagnostics must pass before Agent Workbench can use it."
                    )
                except (ValueError, TypeError) as exc:
                    st.session_state.pop("mapping_handoff_frame", None)
                    st.session_state.pop("mapping_handoff_provenance", None)
                    st.error(f"MCP result handoff blocked: {exc}")
    audit = st.session_state.get("ulil_mcp_audit", [])
    if audit:
        st.subheader("MCP execution audit")
        st.caption("Metadata only; credentials, arguments and tool outputs are excluded.")
        st.dataframe(pd.DataFrame(audit).iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button("EXPORT MCP AUDIT", json.dumps(audit, indent=2).encode("utf-8"), "ulil_mcp_audit.json", "application/json")
    safe = [{"name": p["name"], "endpoint": p["endpoint"]} for p in profiles]
    st.download_button("EXPORT CONNECTION PROFILES (NO TOKENS)",
                       json.dumps(safe, indent=2).encode("utf-8"),
                       "ulil_mcp_profiles.json", "application/json")
    st.caption("Remote tool calls may have side effects on the connected server. Review the tool description and arguments before authorizing. Tokens remain in Streamlit session state and are never exported. Private-network destinations and redirects are blocked.")

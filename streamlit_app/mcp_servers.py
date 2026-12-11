from __future__ import annotations

from urllib.parse import urlparse
import requests
import streamlit as st


def _validate_endpoint(endpoint: str) -> str:
    value = endpoint.strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise ValueError("Remote MCP endpoint must be a valid HTTP or HTTPS URL.")
    if parsed.username or parsed.password:
        raise ValueError("Do not embed credentials in the endpoint URL; use the token field.")
    return value


def _initialize_remote(endpoint: str, token: str, timeout: int = 12) -> dict:
    url = _validate_endpoint(endpoint)
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if token.strip():
        headers["Authorization"] = "Bearer " + token.strip()
    body = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "Ulil Financial Terminal", "version": "1.0.0"}
        }
    }
    response = requests.post(url, json=body, headers=headers, timeout=timeout)
    response.raise_for_status()
    session_id = response.headers.get("Mcp-Session-Id")
    content_type = response.headers.get("Content-Type", "")
    if "application/json" in content_type:
        payload = response.json()
    else:
        payload = {"transport_response": response.text[:5000]}
    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(str(payload["error"]))
    return {"http_status": response.status_code, "content_type": content_type,
            "session_id_received": bool(session_id), "response": payload}


def mcp_servers_page() -> None:
    st.title("MCP SERVER CONNECTION MANAGER")
    st.caption("Create remote MCP connection profiles and test the initialization handshake. This hosted app does not launch local stdio processes or run arbitrary server commands.")
    if "ulil_mcp_profiles" not in st.session_state:
        st.session_state["ulil_mcp_profiles"] = []
    with st.form("ulil_mcp_add"):
        name = st.text_input("Connection name", placeholder="Research MCP")
        endpoint = st.text_input("Remote MCP endpoint", placeholder="https://example.com/mcp")
        transport = st.selectbox("Transport", ["Streamable HTTP", "HTTP/SSE (provider-dependent)"])
        token = st.text_input("Bearer token (optional)", type="password")
        save = st.form_submit_button("SAVE SESSION PROFILE")
    if save:
        try:
            clean = _validate_endpoint(endpoint)
            profiles = st.session_state["ulil_mcp_profiles"]
            profiles.append({"name": name.strip() or clean, "endpoint": clean,
                             "transport": transport, "token": token})
            st.session_state["ulil_mcp_profiles"] = profiles
            st.success("Connection profile saved in this session. Token is not included in exports.")
        except ValueError as exc:
            st.error(str(exc))
    profiles = st.session_state["ulil_mcp_profiles"]
    if not profiles:
        st.info("No MCP connection profiles configured.")
        return
    labels = [f"{i+1}. {p['name']} · {p['transport']}" for i,p in enumerate(profiles)]
    index = st.selectbox("Configured connection", range(len(labels)),
                         format_func=lambda i: labels[i])
    profile = profiles[index]
    st.code(profile["endpoint"])
    a, b = st.columns(2)
    with a:
        if st.button("TEST MCP INITIALIZATION", type="primary"):
            try:
                result = _initialize_remote(profile["endpoint"], profile["token"])
                st.session_state["ulil_mcp_last_result"] = result
                st.success("Remote endpoint responded to the MCP initialization request.")
            except Exception as exc:
                st.error(f"MCP connection test failed: {type(exc).__name__}: {exc}")
    with b:
        if st.button("REMOVE PROFILE"):
            profiles.pop(index)
            st.session_state["ulil_mcp_profiles"] = profiles
            st.rerun()
    if st.session_state.get("ulil_mcp_last_result"):
        st.subheader("Last handshake response")
        st.json(st.session_state["ulil_mcp_last_result"])
    safe = [{"name": p["name"], "endpoint": p["endpoint"], "transport": p["transport"]}
            for p in profiles]
    st.download_button("EXPORT CONNECTION PROFILES (NO TOKENS)",
                       __import__("json").dumps(safe, indent=2).encode("utf-8"),
                       "ulil_mcp_profiles.json", "application/json")
    st.caption("Tokens remain in Streamlit session state and are never exported. Use HTTPS endpoints. Connection success only confirms initialization; tool discovery and execution are not enabled in this manager.")

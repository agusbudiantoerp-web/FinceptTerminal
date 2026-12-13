"""Broker adapter registry and credential-safe connection diagnostics.

Live order placement is intentionally not implemented. Providers are checked for
connectivity/authentication only; all order handling remains paper-only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import pandas as pd
import requests
import streamlit as st
from urllib.parse import urlsplit


def _secret(name: str) -> str:
    """Read deployment secrets without exposing their values in diagnostics."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = os.getenv(name, "")
    return str(value or "").strip()


@dataclass
class ConnectionResult:
    provider: str
    status: str
    detail: str
    mode: str
    capabilities: str


class BrokerAdapter:
    provider = "Generic"
    mode = "READ-ONLY"
    capabilities = "Connectivity diagnostics"

    def check(self) -> ConnectionResult:
        raise NotImplementedError


class PaperBrokerAdapter(BrokerAdapter):
    provider = "Ulil Paper Broker"
    mode = "SIMULATED"
    capabilities = "Paper orders, simulated fills, local blotter"

    def check(self) -> ConnectionResult:
        return ConnectionResult(self.provider, "READY",
                                "Local simulation adapter is available; no external account required.",
                                self.mode, self.capabilities)


def _alpaca_paper_endpoint(value: str) -> str:
    """Accept only Alpaca's official HTTPS paper-trading API origin."""
    parsed = urlsplit(str(value).strip())
    if (parsed.scheme != "https" or parsed.hostname != "paper-api.alpaca.markets"
            or parsed.port not in (None, 443) or parsed.username or parsed.password
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("Only https://paper-api.alpaca.markets is allowed for Alpaca diagnostics.")
    return "https://paper-api.alpaca.markets"


class AlpacaAdapter(BrokerAdapter):
    provider = "Alpaca"
    mode = "PAPER ACCOUNT CHECK"
    capabilities = "Account status and buying-power diagnostics; order placement disabled"

    def __init__(self, session: requests.Session | None = None, timeout: int = 8):
        self.session = session or requests.Session()
        self.timeout = timeout

    def check(self) -> ConnectionResult:
        key = _secret("ALPACA_API_KEY")
        secret = _secret("ALPACA_SECRET_KEY")
        if not key or not secret:
            return ConnectionResult(self.provider, "NOT CONFIGURED",
                                    "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in deployment secrets.",
                                    self.mode, self.capabilities)
        try:
            base = _alpaca_paper_endpoint(
                _secret("ALPACA_BASE_URL") or "https://paper-api.alpaca.markets"
            )
        except ValueError as exc:
            return ConnectionResult(self.provider, "BLOCKED", str(exc),
                                    self.mode, self.capabilities)
        try:
            response = self.session.get(
                base + "/v2/account",
                headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret},
                timeout=self.timeout,
                allow_redirects=False,
            )
            if 300 <= response.status_code < 400:
                return ConnectionResult(self.provider, "BLOCKED",
                                        "Unexpected redirect blocked to protect broker credentials.",
                                        self.mode, self.capabilities)
            if response.status_code == 200:
                payload = response.json()
                status = str(payload.get("status", "unknown"))
                return ConnectionResult(self.provider, "CONNECTED",
                                        f"Authenticated paper account status: {status}. Sensitive balances are not displayed.",
                                        self.mode, self.capabilities)
            if response.status_code in (401, 403):
                detail = "Authentication rejected. Verify paper API credentials and permissions."
            else:
                detail = f"Provider returned HTTP {response.status_code}."
            return ConnectionResult(self.provider, "ERROR", detail, self.mode, self.capabilities)
        except requests.RequestException as exc:
            return ConnectionResult(self.provider, "UNREACHABLE",
                                    f"Connection check failed: {type(exc).__name__}.",
                                    self.mode, self.capabilities)


def _ibkr_loopback_endpoint(value: str) -> str:
    """Allow only a clean loopback origin for the local Client Portal Gateway."""
    parsed = urlsplit(str(value).strip())
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid IBKR gateway port.") from exc
    if (parsed.scheme not in ("https", "http")
            or (parsed.hostname or "").lower() not in ("localhost", "127.0.0.1", "::1")
            or parsed.username or parsed.password
            or port == 0
            or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment):
        raise ValueError("Only a clean localhost/loopback IBKR gateway origin is allowed.")
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    default_port = 443 if parsed.scheme == "https" else 80
    port_suffix = f":{port}" if port is not None and port != default_port else ""
    return f"{parsed.scheme}://{host}{port_suffix}"


class IBKRAdapter(BrokerAdapter):
    provider = "Interactive Brokers Client Portal Gateway"
    mode = "LOCAL GATEWAY DIAGNOSTIC"
    capabilities = "Authentication-session status only; no order placement"

    def __init__(self, session: requests.Session | None = None, timeout: int = 5):
        self.session = session or requests.Session()
        self.timeout = timeout

    def check(self) -> ConnectionResult:
        try:
            base = _ibkr_loopback_endpoint(
                os.getenv("IBKR_GATEWAY_URL", "https://127.0.0.1:5000")
            )
        except ValueError:
            return ConnectionResult(self.provider, "BLOCKED",
                                    "Only a clean localhost/loopback gateway origin is allowed; credentials, paths, query strings and remote hosts are blocked.",
                                    self.mode, self.capabilities)
        try:
            response = self.session.get(base + "/v1/api/iserver/auth/status",
                                        timeout=self.timeout, verify=False,
                                        allow_redirects=False)
            if 300 <= response.status_code < 400:
                return ConnectionResult(self.provider, "BLOCKED",
                                        "Unexpected gateway redirect blocked; no redirected request was followed.",
                                        self.mode, self.capabilities)
            if response.status_code == 200:
                try:
                    payload = response.json()
                except (ValueError, TypeError):
                    return ConnectionResult(self.provider, "ERROR",
                                            "Gateway returned an invalid session-status payload.",
                                            self.mode, self.capabilities)
                if not isinstance(payload, dict):
                    return ConnectionResult(self.provider, "ERROR",
                                            "Gateway returned an unexpected session-status structure.",
                                            self.mode, self.capabilities)
                authenticated = payload.get("authenticated") is True
                connected = payload.get("connected") is True
                state = "AUTHENTICATED" if authenticated and connected else "SESSION NOT READY"
                return ConnectionResult(self.provider, state,
                                        "Gateway responded. Confirm session state in IBKR Client Portal.",
                                        self.mode, self.capabilities)
            return ConnectionResult(self.provider, "ERROR",
                                    f"Gateway returned HTTP {response.status_code}.",
                                    self.mode, self.capabilities)
        except requests.RequestException as exc:
            return ConnectionResult(self.provider, "UNREACHABLE",
                                    f"Gateway check failed: {type(exc).__name__}.",
                                    self.mode, self.capabilities)


class BinancePublicAdapter(BrokerAdapter):
    provider = "Binance Spot Public API"
    mode = "PUBLIC READ-ONLY"
    capabilities = "Public service health and server time; no account or trading access"

    def __init__(self, session: requests.Session | None = None, timeout: int = 8):
        self.session = session or requests.Session()
        self.timeout = timeout

    def check(self) -> ConnectionResult:
        try:
            response = self.session.get("https://api.binance.com/api/v3/ping",
                                        timeout=self.timeout, allow_redirects=False)
            if 300 <= response.status_code < 400:
                return ConnectionResult(self.provider, "BLOCKED",
                                        "Unexpected public endpoint redirect blocked.",
                                        self.mode, self.capabilities)
            if response.status_code == 200:
                return ConnectionResult(self.provider, "CONNECTED",
                                        "Public market-data endpoint responded successfully.",
                                        self.mode, self.capabilities)
            return ConnectionResult(self.provider, "ERROR",
                                    f"Public endpoint returned HTTP {response.status_code}.",
                                    self.mode, self.capabilities)
        except requests.RequestException as exc:
            return ConnectionResult(self.provider, "UNREACHABLE",
                                    f"Public endpoint check failed: {type(exc).__name__}.",
                                    self.mode, self.capabilities)


def adapter_registry() -> list[BrokerAdapter]:
    return [PaperBrokerAdapter(), AlpacaAdapter(), IBKRAdapter(), BinancePublicAdapter()]


def run_diagnostics(adapters: list[BrokerAdapter] | None = None) -> pd.DataFrame:
    rows = []
    for adapter in adapters if adapters is not None else adapter_registry():
        result = adapter.check()
        rows.append({
            "Provider": result.provider, "Status": result.status,
            "Mode": result.mode, "Capabilities": result.capabilities,
            "Diagnostic": result.detail,
        })
    return pd.DataFrame(rows)


def broker_connectivity_page():
    st.title("MULTI-BROKER CONNECTIVITY HUB")
    st.caption("Provider adapter registry, safe connection diagnostics and paper-first controls. Live order routing is disabled.")
    st.info("API credentials must be configured as deployment secrets (not entered here or committed to GitHub). The module never displays credential values.")
    if st.button("RUN CONNECTION DIAGNOSTICS", type="primary", use_container_width=True):
        st.session_state["ulil_broker_diagnostics"] = run_diagnostics()
    results = st.session_state.get("ulil_broker_diagnostics")
    if results is None:
        results = pd.DataFrame([{
            "Provider": "Ulil Paper Broker", "Status": "READY",
            "Mode": "SIMULATED", "Capabilities": "Paper orders and simulated fills",
            "Diagnostic": "Local paper adapter is available.",
        }])
    st.subheader("Provider status")
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.subheader("Connection configuration")
    config_rows = [
        {"Provider": "Alpaca", "Required deployment secrets": "ALPACA_API_KEY, ALPACA_SECRET_KEY",
         "Endpoint": "Paper Trading API only", "Access": "Authenticated paper-account diagnostics"},
        {"Provider": "Interactive Brokers", "Required deployment secret": "IBKR_GATEWAY_URL",
         "Endpoint": "Client Portal Gateway", "Access": "Local gateway session diagnostics"},
        {"Provider": "Binance", "Required deployment secrets": "None for public status",
         "Endpoint": "Public Spot API", "Access": "Public health only; no account access"},
        {"Provider": "Ulil Paper Broker", "Required deployment secrets": "None",
         "Endpoint": "Local simulation", "Access": "Paper workflow"},
    ]
    st.dataframe(pd.DataFrame(config_rows), use_container_width=True, hide_index=True)
    st.download_button("EXPORT DIAGNOSTIC REPORT CSV",
                       results.to_csv(index=False).encode("utf-8"),
                       "ulil_broker_connectivity_report.csv", "text/csv")
    st.warning("Security boundary: this release does not submit, cancel, or modify live orders. IBKR gateway TLS verification is disabled only for localhost/self-signed gateway diagnostics; use a trusted private gateway and network controls. Do not expose the gateway publicly.")

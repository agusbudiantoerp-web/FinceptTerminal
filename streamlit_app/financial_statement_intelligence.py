from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "fincept-qt" / "scripts" / "Analytics" / "financial_analysis_cli.py"
SUPPORTED_STANDARDS = ("LOCAL_GAAP", "IFRS", "US_GAAP")


def validate_ticker(symbol: str) -> str:
    normalized = str(symbol or "").strip().upper()
    if not normalized or len(normalized) > 32 or not __import__("re").fullmatch(r"[A-Z0-9.^=_-]+", normalized):
        raise ValueError("Ticker tidak valid. Gunakan simbol Yahoo Finance tanpa spasi atau karakter khusus.")
    return normalized


def _statement_payload(frame: pd.DataFrame) -> dict:
    if frame is None or frame.empty:
        return {}
    out = {}
    for period in frame.columns:
        key = pd.Timestamp(period).strftime("%Y-%m-%d")
        values = {}
        for name, value in frame[period].items():
            if pd.isna(value):
                continue
            try:
                number = float(value)
                if number == number and abs(number) != float("inf"):
                    values[str(name)] = number
            except (TypeError, ValueError):
                continue
        if values:
            out[key] = values
    return out


def _run_native(command: str, payload: dict) -> dict:
    if not CLI.is_file():
        return {"success": False, "error": "Original Fincept financial-analysis CLI is missing from this checkout."}
    try:
        proc = subprocess.run(
            [sys.executable, str(CLI), command, "-"],
            input=json.dumps(payload, allow_nan=False),
            text=True, capture_output=True, timeout=180, cwd=str(ROOT),
        )
        result = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        if proc.returncode and not result:
            return {"success": False, "error": (proc.stderr or "Native analytics process failed")[-2500:]}
        return result
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "Analysis timed out after 180 seconds."}
    except (json.JSONDecodeError, OSError) as exc:
        return {"success": False, "error": f"{type(exc).__name__}: {exc}"}


def financial_statement_intelligence_page():
    st.title("NATIVE FINANCIAL STATEMENT INTELLIGENCE")
    st.caption("Streamlit interface to the original Fincept financial-analysis engine: statement ratios, quality tests, red flags and integrated projections. Data availability depends on the selected provider.")
    with st.form("native_financial_analysis_form"):
        a, b, c = st.columns([1.2, 1, 1])
        with a:
            symbol = st.text_input("Ticker / instrument", "BBCA.JK").strip().upper()
        with b:
            period_type = st.selectbox("Statement frequency", ["Annual", "Quarterly"])
        with c:
            command = st.selectbox("Analysis engine", [
                "analyze_comprehensive", "get_key_metrics", "analyze_income",
                "analyze_balance", "analyze_cashflow", "analyze_quality",
                "analyze_assets", "analyze_tax", "analyze_inventory", "build_model"
            ])
            reporting_standard = st.selectbox(
                "Accounting standard (verify from issuer filings)",
                SUPPORTED_STANDARDS, index=0,
                help="Do not assume every issuer uses US GAAP. Select the standard stated in its official filings."
            )
        run = st.form_submit_button("FETCH STATEMENTS & RUN NATIVE ANALYSIS", type="primary", use_container_width=True)
    if not run:
        st.info("Enter a ticker and run the original Fincept analysis engine. No synthetic statement data is generated.")
        st.markdown("**Available analysis:** income statement · balance sheet · cash flow · key ratios · earnings quality · Beneish M-score (history-dependent) · asset quality · tax · inventory · three-statement projections.")
        return
    try:
        symbol = validate_ticker(symbol)
    except ValueError as exc:
        st.error(str(exc))
        return
    try:
        ticker = yf.Ticker(symbol)
        frames = {
            "income_statement": ticker.quarterly_income_stmt if period_type == "Quarterly" else ticker.income_stmt,
            "balance_sheet": ticker.quarterly_balance_sheet if period_type == "Quarterly" else ticker.balance_sheet,
            "cash_flow": ticker.quarterly_cashflow if period_type == "Quarterly" else ticker.cashflow,
        }
        info = ticker.info or {}
    except Exception as exc:
        st.error(f"Provider retrieval failed: {type(exc).__name__}: {exc}")
        return
    financials = {name: _statement_payload(frame) for name, frame in frames.items()}
    if not any(financials.values()):
        st.error("Provider returned no financial statements for this instrument.")
        return
    st.subheader(f"{symbol} · Source statements")
    tabs = st.tabs(["Income statement", "Balance sheet", "Cash flow"])
    for tab, frame in zip(tabs, frames.values()):
        with tab:
            if frame is None or frame.empty:
                st.warning("No statement supplied by provider.")
            else:
                st.dataframe(frame, use_container_width=True)
    payload = {
        "company": {
            "ticker": symbol, "name": info.get("longName") or symbol,
            "sector": info.get("sector") or "Unknown",
            "industry": info.get("industry") or "Unknown",
            "country": info.get("country") or "Unknown",
            "currency": info.get("financialCurrency") or info.get("currency") or "USD",
            "reporting_standard": reporting_standard,
        },
        "financials": financials,
    }
    with st.spinner("Running original Fincept financial-analysis engine…"):
        result = _run_native(command, payload)
    if not result.get("success"):
        st.error(result.get("error", "Native analysis failed."))
        return
    st.success(f"Native engine completed · {command}")
    for key in ("period", "basis", "summary"):
        if result.get(key):
            st.caption(f"{key.replace('_', ' ').title()}: {result[key]}")
    metrics = result.get("metrics")
    if isinstance(metrics, dict) and metrics:
        st.subheader("Key financial metrics")
        st.dataframe(pd.DataFrame([{"Metric": k, "Value": v} for k, v in metrics.items()]), use_container_width=True, hide_index=True)
    for key in ("data_quality", "unavailable"):
        if result.get(key):
            with st.expander(key.replace("_", " ").title()):
                st.json(result[key])
    st.subheader("Full native analysis result")
    st.json(result, expanded=True)
    st.download_button("EXPORT ANALYSIS JSON", json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8"), f"{symbol}_{command.lower()}.json", "application/json")
    st.caption("Important: provider statement labels and reporting standards may differ. The selected engine receives provider-reported figures; verify fiscal period, currency, units and accounting standard before relying on any ratio. Research tool only, not investment advice.")

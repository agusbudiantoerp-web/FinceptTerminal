from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone

import requests
import streamlit as st
import yfinance as yf


def _secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return os.getenv(name, "").strip()


def connector_health_grade(summary: dict) -> str:
    """Classify connector checks from validated observed pass/fail counts."""
    if not isinstance(summary, dict):
        raise ValueError("Connector health summary must be an object.")
    checks = summary.get("checks", 0)
    passed = summary.get("passed", 0)
    for name, value in (("checks", checks), ("passed", passed)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Connector {name} must be a non-negative integer.")
    if passed > checks:
        raise ValueError("Connector passed checks cannot exceed total checks.")
    if checks == 0:
        return "NOT TESTED"
    if passed == checks:
        return "HEALTHY"
    if passed > 0:
        return "DEGRADED"
    return "UNAVAILABLE"


def profile_market_data(frame):
    """Profile uploaded timestamp/price data and annotate suspicious observations."""
    import numpy as np
    import pandas as pd

    if frame is None or frame.empty:
        raise ValueError("Market data file is empty.")
    data = frame.copy().reset_index(drop=True)
    data.columns = [str(column).strip().lower().replace(" ", "_") for column in data.columns]
    if len(set(data.columns)) != len(data.columns):
        raise ValueError("Duplicate columns after header normalization.")
    timestamp_col = next((name for name in ("timestamp", "datetime", "date") if name in data.columns), None)
    price_col = next((name for name in ("close", "price") if name in data.columns), None)
    if timestamp_col is None or price_col is None:
        raise ValueError("Market data requires a timestamp/date and close/price column.")
    parsed_time = pd.to_datetime(data[timestamp_col], errors="coerce", utc=True).dt.tz_convert(None)
    price = pd.to_numeric(data[price_col], errors="coerce")
    finite_price = np.isfinite(price.to_numpy(dtype=float, na_value=np.nan))
    invalid_price = price.isna() | ~finite_price | (price <= 0)
    invalid_time = parsed_time.isna()
    duplicate_time = parsed_time.notna() & parsed_time.duplicated(keep=False)
    flags = [[] for _ in range(len(data))]
    for i in range(len(data)):
        if invalid_time.iloc[i]: flags[i].append("invalid_timestamp")
        if invalid_price.iloc[i]: flags[i].append("invalid_or_nonpositive_close")
        if duplicate_time.iloc[i]: flags[i].append("duplicate_timestamp")
    valid = ~invalid_time & ~invalid_price
    ordered = pd.DataFrame({"timestamp": parsed_time[valid], "close": price[valid]}).sort_values("timestamp")
    large_gap_count = 0
    return_outlier_count = 0
    if len(ordered) >= 2:
        gaps = ordered["timestamp"].diff().dt.total_seconds().div(86400).dropna()
        positive_gaps = gaps[gaps > 0]
        if not positive_gaps.empty:
            median_gap = float(positive_gaps.median())
            large_gaps = gaps > median_gap * 1.8
            large_gap_count = int(large_gaps.sum())
            # A gap belongs to the later observation; align the n-1 gap series
            # to the n-row ordered frame before selecting rows.
            large_gap_mask = pd.Series(False, index=ordered.index)
            large_gap_mask.iloc[1:] = large_gaps.fillna(False).to_numpy(dtype=bool)
            for idx in ordered.index[large_gap_mask]:
                flags[data.index.get_loc(idx)].append("large_timestamp_gap")
        returns = ordered["close"].pct_change(fill_method=None)
        outliers = returns.abs() > 0.25
        return_outlier_count = int(outliers.sum())
        for idx in ordered.index[outliers.fillna(False)]:
            flags[data.index.get_loc(idx)].append("return_outlier_over_25pct")
    if {"high", "low"}.issubset(data.columns):
        high = pd.to_numeric(data["high"], errors="coerce")
        low = pd.to_numeric(data["low"], errors="coerce")
        invalid_ohlc = high.isna() | low.isna() | (high < low) | (price > high) | (price < low)
        for i, bad in enumerate(invalid_ohlc.fillna(True).tolist()):
            if bad: flags[i].append("invalid_ohlc_range")
    data["parsed_timestamp"] = parsed_time
    data["parsed_close"] = price
    data["quality_flags"] = ["; ".join(dict.fromkeys(items)) for items in flags]
    total = len(data)
    flagged_rows = int(data["quality_flags"].ne("").sum())
    metrics = {
        "rows": total,
        "valid_rows": int(valid.sum()),
        "coverage_pct": round(float(valid.mean() * 100), 2),
        "flagged_rows": flagged_rows,
        "invalid_prices": int(invalid_price.sum()),
        "invalid_timestamps": int(invalid_time.sum()),
        "duplicate_timestamp_rows": int(duplicate_time.sum()),
        "large_gap_count": large_gap_count,
        "return_outliers_over_25pct": return_outlier_count,
    }
    return metrics, data



def summarize_connector_health(history) -> list[dict]:
    """Summarize session connector checks using the latest result and observed history."""
    import pandas as pd

    if history is None:
        return []
    frame = pd.DataFrame(history)
    required = {"Provider", "Result", "Latency (s)"}
    if frame.empty:
        return []
    if not frame.columns.is_unique:
        raise ValueError("Connector history columns must be unique.")
    if not required.issubset(frame.columns):
        raise ValueError("Connector history requires Provider, Result and Latency (s).")
    frame = frame.copy()
    frame["Provider"] = frame["Provider"].fillna("").astype(str).str.strip()
    frame["Result"] = frame["Result"].fillna("").astype(str).str.strip().str.upper()
    frame["Latency (s)"] = pd.to_numeric(frame["Latency (s)"], errors="coerce")
    if (frame["Provider"] == "").any():
        raise ValueError("Connector provider names cannot be empty.")
    if not frame["Result"].isin(["PASSED", "FAILED"]).all():
        raise ValueError("Connector result must be PASSED or FAILED.")
    if frame["Latency (s)"].isna().any() or (~frame["Latency (s)"].map(math.isfinite)).any() or (frame["Latency (s)"] < 0).any():
        raise ValueError("Connector latency must be finite and non-negative.")
    rows = []
    for provider, group in frame.groupby("Provider", sort=True):
        # The UI prepends each new test result, so the first row is the latest check.
        latest = group.iloc[0]
        checks = len(group)
        passed = int(group["Result"].eq("PASSED").sum())
        rows.append({
            "Provider": provider,
            "Latest result": latest["Result"],
            "Checks": checks,
            "Passed": passed,
            "Pass rate (%)": round(passed / checks * 100, 1),
            "Median latency (s)": round(float(group["Latency (s)"].median()), 3),
            "Health": connector_health_grade({"checks": checks, "passed": passed}),
        })
    return rows

def safe_connector_error(exc: Exception) -> str:
    """Build a diagnostic message without exposing request URLs or credentials."""
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    suffix = f" (HTTP {status_code})" if status_code is not None else ""
    return f"{type(exc).__name__}: provider check failed{suffix}; details redacted."

def probe_gemini(api_key: str) -> str:
    """Verify Gemini API-key access without logging the key or response body."""
    key = str(api_key or "").strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured.")
    response = requests.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        params={"key": key, "pageSize": 1},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    models = payload.get("models", []) if isinstance(payload, dict) else []
    if not isinstance(models, list):
        raise RuntimeError("Gemini returned an unexpected model catalogue.")
    return f"HTTP {response.status_code}; {len(models)} model entries in probe response; credentials hidden"

def data_sources_page() -> None:
    import pandas as pd
    from io import BytesIO
    st.title("DATA SOURCES & CONNECTOR CONTROL")
    st.caption("Provider configuration, live connectivity diagnostics and market-data quality assurance. Credentials are never displayed.")
    tabs=st.tabs(["CONNECTOR REGISTRY","CONNECTION DIAGNOSTICS","MARKET DATA QUALITY"])
    connectors=[
        ("Yahoo Finance","Prices, company information and supported options chains","No API key required"),
        ("GDELT","Global news and event discovery","No API key required"),
        ("Google News RSS","Headline discovery feeds","No API key required"),
        ("Groq","LLM research and agent workflows","GROQ_API_KEY"),
        ("Google Gemini","LLM research and agent workflows","GEMINI_API_KEY"),
        ("FRED","US macroeconomic time series","FRED_API_KEY"),
        ("Financial Modeling Prep","Fundamentals and market data, subject to license","FMP_API_KEY"),
        ("Alpha Vantage","Market and indicator APIs, subject to quotas","ALPHA_VANTAGE_API_KEY"),
    ]
    with tabs[0]:
        rows=[]
        for name,scope,credential in connectors:
            configured=credential=="No API key required" or bool(_secret(credential))
            rows.append({"Provider":name,"Coverage":scope,"Credential reference":credential,
                         "Configuration":"READY" if configured else "KEY REQUIRED"})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        st.info("Store private keys only in Streamlit Cloud → App → Settings → Secrets. Never commit keys to GitHub.")
        st.subheader("Connector architecture")
        st.markdown("- **Public data:** Yahoo Finance, GDELT and Google News RSS.\n- **Optional authenticated APIs:** Groq, FRED, FMP and Alpha Vantage.\n- **Operational boundary:** a successful HTTP check confirms endpoint reachability, not data entitlement, completeness or exchange-grade uptime.")
    with tabs[1]:
        provider=st.selectbox("Provider to test",[x[0] for x in connectors],key="ds_provider")
        if st.button("RUN CONNECTION TEST",type="primary",key="ds_test"):
            start_time=time.time(); status="FAILED"; detail=""
            try:
                if provider=="Yahoo Finance":
                    hist=yf.Ticker("AAPL").history(period="5d",auto_adjust=False)
                    if hist.empty: raise RuntimeError("Provider returned no price rows.")
                    detail=f"{len(hist)} rows; latest close {float(hist['Close'].dropna().iloc[-1]):.4f}"
                elif provider=="GDELT":
                    response=requests.get("https://api.gdeltproject.org/api/v2/doc/doc",params={"query":"markets","mode":"ArtList","format":"json","maxrecords":1},timeout=15)
                    response.raise_for_status(); detail=f"HTTP {response.status_code}; {len(response.content)} bytes"
                elif provider=="Google News RSS":
                    response=requests.get("https://news.google.com/rss/search",params={"q":"global markets","hl":"en-US","gl":"US","ceid":"US:en"},timeout=15)
                    response.raise_for_status()
                    if "<rss" not in response.text[:1000].lower(): raise RuntimeError("Unexpected RSS response.")
                    detail=f"HTTP {response.status_code}; {len(response.content)} bytes"
                else:
                    key_name={"Groq":"GROQ_API_KEY","Google Gemini":"GEMINI_API_KEY","FRED":"FRED_API_KEY","Financial Modeling Prep":"FMP_API_KEY","Alpha Vantage":"ALPHA_VANTAGE_API_KEY"}[provider]
                    key=_secret(key_name)
                    if not key: raise RuntimeError(f"{key_name} is not configured.")
                    if provider=="Groq":
                        response=requests.get("https://api.groq.com/openai/v1/models",headers={"Authorization":f"Bearer {key}"},timeout=15)
                    elif provider=="Google Gemini":
                        detail=probe_gemini(key)
                    elif provider=="FRED":
                        response=requests.get("https://api.stlouisfed.org/fred/series",params={"api_key":key,"file_type":"json","limit":1},timeout=15)
                    elif provider=="Financial Modeling Prep":
                        response=requests.get("https://financialmodelingprep.com/stable/profile",params={"symbol":"AAPL","apikey":key},timeout=15)
                    else:
                        response=requests.get("https://www.alphavantage.co/query",params={"function":"GLOBAL_QUOTE","symbol":"IBM","apikey":key},timeout=15)
                    if provider != "Google Gemini":
                        response.raise_for_status(); detail=f"HTTP {response.status_code}; {len(response.content)} bytes; credentials hidden"
                status="PASSED"
                st.success(f"{provider}: {detail}")
            except Exception as exc:
                detail=safe_connector_error(exc); st.error(f"{provider}: {detail}")
            elapsed=round(time.time()-start_time,3)
            record={"Timestamp UTC":datetime.now(timezone.utc).isoformat(),"Provider":provider,"Result":status,"Latency (s)":elapsed,"Detail":detail[:240]}
            history=st.session_state.get("connector_test_history",[])
            history.insert(0,record); st.session_state.connector_test_history=history[:100]
        history=st.session_state.get("connector_test_history",[])
        if history:
            st.subheader("Session connector health")
            health_rows=summarize_connector_health(history)
            st.dataframe(pd.DataFrame(health_rows),use_container_width=True,hide_index=True)
            hdf=pd.DataFrame(history)
            st.dataframe(hdf,use_container_width=True,hide_index=True)
            st.download_button("EXPORT DIAGNOSTIC LOG",hdf.to_csv(index=False).encode(),file_name="ulil_connector_diagnostics.csv",mime="text/csv")
        else:
            st.caption("No connection tests have been run in this session.")
    with tabs[2]:
        st.markdown("Upload a CSV containing a timestamp column (**date**, **datetime** or **timestamp**) and a price column (**close** or **price**). Optional high/low columns enable OHLC consistency checks.")
        uploaded=st.file_uploader("Market price history CSV",type=["csv"],key="market_quality_csv")
        if uploaded is not None:
            try:
                frame=pd.read_csv(uploaded)
                metrics,annotated=profile_market_data(frame)
                cols=st.columns(4)
                for col,label,key in zip(cols,["Rows","Valid coverage","Flagged rows","Large gaps"],["rows","coverage_pct","flagged_rows","large_gap_count"]):
                    col.metric(label,metrics[key],f"{'%' if key=='coverage_pct' else ''}")
                st.dataframe(pd.DataFrame([{"Metric":k,"Value":v} for k,v in metrics.items()]),use_container_width=True,hide_index=True)
                flagged=annotated[annotated["quality_flags"].astype(str)!=""]
                st.subheader("Flagged observations")
                st.dataframe(flagged,use_container_width=True,hide_index=True)
                st.download_button("DOWNLOAD ANNOTATED DATA",annotated.to_csv(index=False).encode(),file_name="market_data_quality_report.csv",mime="text/csv")
                st.caption("Heuristic QA only: 25% absolute return threshold and 1.8× median timestamp gap. Review flagged events before treating them as bad data; legitimate market moves and market holidays can trigger flags.")
            except Exception as exc:
                st.error(f"Unable to profile this file: {exc}")
    st.caption("Diagnostic checks are on-demand and session-scoped. No private key, order, or account data is written to the repository.")

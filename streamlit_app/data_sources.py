from __future__ import annotations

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


def data_sources_page() -> None:
    st.title("DATA SOURCES & CONNECTOR CONTROL")
    st.caption("Provider status and connectivity checks. Credentials are read from Streamlit secrets/environment and never displayed.")
    st.subheader("Configured connectors")
    connectors = [
        ("Yahoo Finance", "Market prices, company information and supported options chains", "No API key required"),
        ("GDELT", "Global news and event discovery", "No API key required"),
        ("Google News RSS", "Headline discovery feeds", "No API key required"),
        ("Groq", "LLM research and agent workflows", "GROQ_API_KEY"),
        ("FRED", "US macroeconomic time series", "FRED_API_KEY"),
        ("Financial Modeling Prep", "Fundamentals and market data, if licensed", "FMP_API_KEY"),
        ("Alpha Vantage", "Market and indicator APIs, subject to quotas", "ALPHA_VANTAGE_API_KEY"),
    ]
    rows=[]
    for name,scope,credential in connectors:
        configured = "Configured" if credential=="No API key required" or _secret(credential) else "Not configured"
        rows.append({"Provider":name,"Coverage":scope,"Credential":credential,"Configuration":configured})
    st.dataframe(rows,use_container_width=True,hide_index=True)
    st.caption("Adding a key to Streamlit secrets is optional. Do not paste private keys into public source files or commit them to GitHub.")
    st.subheader("Connection diagnostics")
    provider=st.selectbox("Provider to test",["Yahoo Finance","GDELT","Google News RSS","Groq","FRED","Financial Modeling Prep","Alpha Vantage"])
    if st.button("TEST PROVIDER CONNECTION",type="primary"):
        start=time.time()
        try:
            if provider=="Yahoo Finance":
                hist=yf.Ticker("AAPL").history(period="5d",auto_adjust=False)
                if hist.empty: raise RuntimeError("Provider returned no price rows.")
                st.success(f"Yahoo Finance reachable · {len(hist)} recent rows · latest close {float(hist['Close'].dropna().iloc[-1]):.4f}")
            elif provider=="GDELT":
                response=requests.get("https://api.gdeltproject.org/api/v2/doc/doc",params={"query":"markets","mode":"ArtList","format":"json","maxrecords":1},timeout=15)
                response.raise_for_status()
                st.success(f"GDELT reachable · HTTP {response.status_code}")
            elif provider=="Google News RSS":
                response=requests.get("https://news.google.com/rss/search",params={"q":"global markets","hl":"en-US","gl":"US","ceid":"US:en"},timeout=15)
                response.raise_for_status()
                if "<rss" not in response.text[:1000].lower(): raise RuntimeError("Unexpected RSS response.")
                st.success(f"Google News RSS reachable · HTTP {response.status_code}")
            elif provider=="Groq":
                key=_secret("GROQ_API_KEY")
                if not key: raise RuntimeError("GROQ_API_KEY is not configured.")
                response=requests.get("https://api.groq.com/openai/v1/models",headers={"Authorization":f"Bearer {key}"},timeout=15)
                response.raise_for_status()
                st.success(f"Groq API reachable · HTTP {response.status_code}; key was not displayed.")
            elif provider=="FRED":
                key=_secret("FRED_API_KEY")
                if not key: raise RuntimeError("FRED_API_KEY is not configured.")
                response=requests.get("https://api.stlouisfed.org/fred/series",params={"api_key":key,"file_type":"json","limit":1},timeout=15)
                response.raise_for_status()
                st.success(f"FRED API reachable · HTTP {response.status_code}; key was not displayed.")
            elif provider=="Financial Modeling Prep":
                key=_secret("FMP_API_KEY")
                if not key: raise RuntimeError("FMP_API_KEY is not configured.")
                response=requests.get("https://financialmodelingprep.com/stable/profile",params={"symbol":"AAPL","apikey":key},timeout=15)
                response.raise_for_status()
                st.success(f"FMP endpoint reachable · HTTP {response.status_code}; subscription entitlements may limit data.")
            else:
                key=_secret("ALPHA_VANTAGE_API_KEY")
                if not key: raise RuntimeError("ALPHA_VANTAGE_API_KEY is not configured.")
                response=requests.get("https://www.alphavantage.co/query",params={"function":"GLOBAL_QUOTE","symbol":"IBM","apikey":key},timeout=15)
                response.raise_for_status()
                st.success(f"Alpha Vantage endpoint reachable · HTTP {response.status_code}; API quota and entitlement still apply.")
        except Exception as exc:
            st.error(f"{provider} connection test failed: {exc}")
        st.caption(f"Diagnostic timestamp: {datetime.now(timezone.utc).isoformat()} · elapsed {time.time()-start:.2f}s")
    st.subheader("Recommended secure configuration")
    st.code('GROQ_API_KEY = "your-key"\nFRED_API_KEY = "your-key"\nFMP_API_KEY = "your-key"\nALPHA_VANTAGE_API_KEY = "your-key"',language="toml")
    st.info("Enter credentials only in Streamlit Cloud → App → Settings → Secrets. The app reads them at runtime; this file contains no credentials.")


def profile_market_data(frame):
    """Return deterministic market-data quality metrics and row-level flags."""
    import pandas as pd
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Market-data file is empty.")
    data=frame.copy()
    aliases={str(c).strip().lower():c for c in data.columns}
    date_col=next((aliases[k] for k in ("date","datetime","timestamp","time") if k in aliases),None)
    close_col=next((aliases[k] for k in ("close","adj close","adj_close","price","last") if k in aliases),None)
    if date_col is None or close_col is None:
        raise ValueError("Required columns: date/datetime/timestamp and close/price.")
    data["_timestamp"]=pd.to_datetime(data[date_col],errors="coerce",utc=True)
    data["_close"]=pd.to_numeric(data[close_col],errors="coerce")
    flags=[]
    invalid_time=data["_timestamp"].isna()
    invalid_price=data["_close"].isna() | (data["_close"]<=0)
    duplicate=data["_timestamp"].notna() & data["_timestamp"].duplicated(keep=False)
    ordered=data.sort_values("_timestamp",kind="stable")
    deltas=ordered["_timestamp"].diff().dropna()
    median_gap=deltas.median() if not deltas.empty else pd.NaT
    gap_rows=set()
    if pd.notna(median_gap) and median_gap>pd.Timedelta(0):
        gap_rows=set(ordered.index[(ordered["_timestamp"].diff()>median_gap*1.8)].tolist())
    ohlc_issue=pd.Series(False,index=data.index)
    low_col=aliases.get("low"); high_col=aliases.get("high")
    if low_col and high_col:
        low=pd.to_numeric(data[low_col],errors="coerce")
        high=pd.to_numeric(data[high_col],errors="coerce")
        ohlc_issue=(low>high) | (data["_close"]<low) | (data["_close"]>high)
        ohlc_issue=ohlc_issue.fillna(False)
    returns=ordered["_close"].pct_change()
    outlier_idx=set(ordered.index[returns.abs()>0.25].tolist())
    for idx,row in data.iterrows():
        row_flags=[]
        if invalid_time.loc[idx]: row_flags.append("invalid_timestamp")
        if invalid_price.loc[idx]: row_flags.append("invalid_or_nonpositive_close")
        if duplicate.loc[idx]: row_flags.append("duplicate_timestamp")
        if idx in gap_rows: row_flags.append("large_time_gap")
        if bool(ohlc_issue.loc[idx]): row_flags.append("ohlc_inconsistency")
        if idx in outlier_idx: row_flags.append("absolute_return_over_25pct")
        flags.append("|".join(row_flags))
    data["quality_flags"]=flags
    valid=data.loc[~invalid_time & ~invalid_price].sort_values("_timestamp")
    latest=valid["_timestamp"].max() if not valid.empty else pd.NaT
    metrics={
        "rows":int(len(data)),
        "valid_rows":int((~invalid_time & ~invalid_price).sum()),
        "invalid_timestamps":int(invalid_time.sum()),
        "invalid_prices":int(invalid_price.sum()),
        "duplicate_timestamp_rows":int(duplicate.sum()),
        "large_gap_count":int(len(gap_rows)),
        "ohlc_inconsistencies":int(ohlc_issue.sum()),
        "return_outliers_over_25pct":int(len(outlier_idx)),
        "flagged_rows":int(sum(bool(x) for x in flags)),
        "coverage_pct":round(100*(~invalid_time & ~invalid_price).sum()/len(data),2),
        "latest_timestamp_utc":latest.isoformat() if pd.notna(latest) else "Unavailable",
        "median_observation_gap":str(median_gap) if pd.notna(median_gap) else "Unavailable",
    }
    return metrics,data.drop(columns=["_timestamp","_close"])


def connector_health_grade(metrics):
    """Grade connector observations without implying exchange-grade uptime."""
    total=int(metrics.get("checks",0)); passed=int(metrics.get("passed",0))
    if total<=0: return "NOT TESTED"
    ratio=passed/total
    return "HEALTHY" if ratio==1 else ("DEGRADED" if ratio>=0.5 else "UNAVAILABLE")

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

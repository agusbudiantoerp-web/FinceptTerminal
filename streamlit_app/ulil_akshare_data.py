from __future__ import annotations

from datetime import datetime, timezone
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

EASTMONEY = "https://push2.eastmoney.com/api/qt/clist/get"
FIELDS = "f12,f13,f14,f2,f3,f4,f5,f6,f9,f15,f16,f17,f18,f20,f21,f23"


def normalize_china_equity_payload(payload) -> pd.DataFrame:
    """Normalize Eastmoney's response shape and reject malformed/non-finite rows."""
    if not isinstance(payload, dict):
        raise ValueError("China market provider response must be a JSON object.")
    data = payload.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("diff"), list):
        raise ValueError("China market provider response is missing its data.diff list.")
    rows = []
    for item in data["diff"]:
        if not isinstance(item, dict):
            continue
        code, name = str(item.get("f12") or "").strip(), str(item.get("f14") or "").strip()
        if not code or not code.isalnum() or not name:
            continue
        rows.append({
            "Code": code, "Name": name, "Last": item.get("f2"),
            "Change %": item.get("f3"), "Change": item.get("f4"),
            "Volume": item.get("f5"), "Turnover": item.get("f6"),
            "P/E": item.get("f9"), "High": item.get("f15"),
            "Low": item.get("f16"), "Open": item.get("f17"),
            "Previous close": item.get("f18"), "Market cap": item.get("f20"),
            "Float market cap": item.get("f21"), "P/B": item.get("f23"),
        })
    frame = pd.DataFrame(rows)
    numeric_columns = ["Last", "Change %", "Change", "Volume", "Turnover", "P/E",
                       "High", "Low", "Open", "Previous close", "Market cap",
                       "Float market cap", "P/B"]
    for col in numeric_columns:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame[col] = frame[col].where(frame[col].map(lambda value: pd.isna(value) or __import__("math").isfinite(float(value))))
    if frame.empty:
        raise ValueError("China market provider returned no valid equity rows.")
    return frame.reset_index(drop=True)


@st.cache_data(ttl=180, show_spinner=False)
def load_china_equities(page_size: int = 100, sort_field: str = "f3") -> pd.DataFrame:
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size not in {50, 100, 200, 500}:
        raise ValueError("China market page size must be 50, 100, 200 or 500.")
    if sort_field not in {"f3", "f5", "f6", "f20"}:
        raise ValueError("Unsupported China market sort field.")
    params = {
        "pn": 1, "pz": page_size, "po": 1, "np": 1, "fltt": 2, "invt": 2,
        "fid": sort_field,
        "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
        "fields": FIELDS,
        "ut": "7eea3edcaed734bea9cbfc24409ed989",
    }
    response = requests.get(EASTMONEY, params=params, timeout=20,
                            headers={"User-Agent": "Mozilla/5.0 UlilFinancialTerminal/1.0"},
                            allow_redirects=False)
    if 300 <= response.status_code < 400:
        raise RuntimeError("China market provider redirects are blocked.")
    response.raise_for_status()
    return normalize_china_equity_payload(response.json())


def akshare_data_page() -> None:
    st.title("CHINA MARKETS · AKSHARE-COMPATIBLE DATA")
    st.caption("China A-share market snapshot via the public Eastmoney quotation endpoint, a data source commonly exposed through AkShare. This adapter calls the public endpoint directly; it does not install or invoke the AkShare Python package.")
    a, b = st.columns(2)
    with a:
        size = st.selectbox("Rows to retrieve", [50, 100, 200, 500], index=1)
    with b:
        ranking = st.selectbox("Rank by", ["Daily change", "Turnover", "Volume", "Market capitalization"])
    field = {"Daily change":"f3", "Turnover":"f6", "Volume":"f5", "Market capitalization":"f20"}[ranking]
    if st.button("REFRESH CHINA MARKET DATA", type="primary"):
        load_china_equities.clear()
    try:
        frame = load_china_equities(int(size), field)
    except Exception as exc:
        st.error(f"China market data endpoint unavailable: {type(exc).__name__}: {exc}")
        st.info("No fallback or synthetic quotes are displayed.")
        return
    if frame.empty:
        st.warning("Provider returned no rows.")
        return
    query = st.text_input("Search by stock code or name")
    view = frame
    if query.strip():
        mask = frame["Code"].astype(str).str.contains(query, case=False, na=False) | frame["Name"].astype(str).str.contains(query, case=False, na=False)
        view = frame[mask]
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("SYMBOLS RETURNED", len(frame))
    with c2: st.metric("MATCHING", len(view))
    with c3: st.metric("MEDIAN DAILY CHANGE", f"{frame['Change %'].median():.2f}%")
    st.dataframe(view, use_container_width=True, hide_index=True,
                 column_config={
                     "Change %": st.column_config.NumberColumn(format="%.2f%%"),
                     "Last": st.column_config.NumberColumn(format="%.2f"),
                     "Market cap": st.column_config.NumberColumn(format="%.0f"),
                     "Turnover": st.column_config.NumberColumn(format="%.0f"),
                 })
    if not view.empty:
        chart = view.nlargest(min(20, len(view)), "Change %")
        st.plotly_chart(px.bar(chart, x="Change %", y="Name", orientation="h",
                               title="Top daily gainers in returned universe"),
                        use_container_width=True)
    st.download_button("EXPORT CHINA MARKET CSV", view.to_csv(index=False).encode("utf-8"),
                       "ulil_china_equities.csv", "text/csv")
    st.caption("Provider: Eastmoney public quotation endpoint · Retrieved " +
               datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") +
               ". Mainland China market data only; availability and permitted use are subject to provider terms.")

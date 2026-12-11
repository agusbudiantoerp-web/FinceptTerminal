from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

DATA_GOV = "https://catalog.data.gov/api/3/action"
TREASURY = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
WORLD_BANK = "https://api.worldbank.org/v2"


def _json(url: str, params: dict | None = None) -> dict:
    response = requests.get(url, params=params, timeout=25, headers={"User-Agent": "UlilFinancialTerminal/1.0"})
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=1800, show_spinner=False)
def search_data_gov(query: str, rows: int = 20) -> list[dict]:
    payload = _json(f"{DATA_GOV}/package_search", {"q": query, "rows": rows})
    if not payload.get("success"):
        raise ValueError("Data.gov catalogue search did not succeed.")
    return payload.get("result", {}).get("results", [])


@st.cache_data(ttl=1800, show_spinner=False)
def treasury_debt_series(limit: int = 100) -> pd.DataFrame:
    payload = _json(
        f"{TREASURY}/v2/accounting/od/debt_to_penny",
        {"sort": "-record_date", "page[size]": limit,
         "fields": "record_date,tot_pub_debt_out_amt, debt_held_public_amt,intragov_hold_amt"},
    )
    return pd.DataFrame(payload.get("data", []))


@st.cache_data(ttl=3600, show_spinner=False)
def world_bank_series(country: str, indicator: str, per_page: int = 100) -> pd.DataFrame:
    payload = _json(f"{WORLD_BANK}/country/{country}/indicator/{indicator}",
                    {"format": "json", "per_page": per_page})
    if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
        return pd.DataFrame()
    frame = pd.DataFrame([{"Year": int(x["date"]), "Value": x.get("value")}
                           for x in payload[1] if x.get("value") is not None])
    return frame.sort_values("Year") if not frame.empty else frame


def government_data_page() -> None:
    st.title("GOVERNMENT OPEN DATA")
    st.caption("Official public-data catalogues and fiscal/statistical series. Coverage and update frequency depend on each government publisher.")
    tab_catalog, tab_fiscal, tab_macro = st.tabs(["Data.gov Catalogue", "US Treasury Fiscal Data", "World Bank Indicators"])
    with tab_catalog:
        query = st.text_input("Search government datasets", "energy production", key="gov_catalog_query")
        rows = st.selectbox("Results", [10, 20, 50], index=1, key="gov_catalog_rows")
        if st.button("SEARCH DATA.GOV", type="primary"):
            st.session_state["gov_catalog_search"] = query.strip()
        active = st.session_state.get("gov_catalog_search", "")
        if active:
            try:
                datasets = search_data_gov(active, rows)
            except Exception as exc:
                st.error(f"Data.gov unavailable: {type(exc).__name__}: {exc}")
                datasets = []
            if datasets:
                records = []
                for item in datasets:
                    resources = item.get("resources", [])
                    records.append({
                        "Title": item.get("title", ""),
                        "Publisher": item.get("organization", {}).get("title", ""),
                        "Modified": item.get("metadata_modified", ""),
                        "Formats": ", ".join(sorted({str(x.get("format", "")).upper() for x in resources if x.get("format")})),
                        "Dataset URL": item.get("url", ""),
                    })
                frame = pd.DataFrame(records)
                st.metric("DATASETS FOUND", len(frame))
                st.dataframe(frame, use_container_width=True, hide_index=True,
                             column_config={"Dataset URL": st.column_config.LinkColumn("Catalogue record")})
            else:
                st.info("No datasets returned for this query.")
        st.caption("Catalogue source: U.S. Data.gov. Dataset files and APIs remain governed by their publishing agencies.")
    with tab_fiscal:
        st.subheader("US Treasury · Debt to the Penny")
        limit = st.selectbox("Observations", [30, 60, 100, 250], index=2)
        if st.button("LOAD TREASURY DEBT SERIES", type="primary"):
            st.session_state["treasury_debt_limit"] = int(limit)
        if "treasury_debt_limit" in st.session_state:
            try:
                frame = treasury_debt_series(st.session_state["treasury_debt_limit"])
            except Exception as exc:
                st.error(f"Treasury Fiscal Data unavailable: {type(exc).__name__}: {exc}")
                frame = pd.DataFrame()
            if not frame.empty:
                frame["record_date"] = pd.to_datetime(frame["record_date"], errors="coerce")
                for col in ["tot_pub_debt_out_amt", "debt_held_public_amt", "intragov_hold_amt"]:
                    if col in frame:
                        frame[col] = pd.to_numeric(frame[col], errors="coerce")
                frame = frame.dropna(subset=["record_date"]).sort_values("record_date")
                if "tot_pub_debt_out_amt" in frame:
                    fig = px.line(frame, x="record_date", y="tot_pub_debt_out_amt", title="Total Public Debt Outstanding")
                    fig.update_layout(template="plotly_dark", height=420, yaxis_title="USD")
                    st.plotly_chart(fig, use_container_width=True)
                st.dataframe(frame.sort_values("record_date", ascending=False), use_container_width=True, hide_index=True)
                st.download_button("EXPORT TREASURY CSV", frame.to_csv(index=False).encode("utf-8"), "us_treasury_debt.csv", "text/csv")
                st.caption("Source: U.S. Treasury Fiscal Data API. Amounts are reported in USD; the latest published record may not be intraday.")
            else:
                st.info("No Treasury observations returned.")
    with tab_macro:
        st.subheader("World Bank · Country indicators")
        countries = {"Indonesia": "IDN", "United States": "USA", "China": "CHN", "Japan": "JPN", "India": "IND", "Australia": "AUS", "Singapore": "SGP"}
        indicators = {
            "GDP growth (%)": "NY.GDP.MKTP.KD.ZG",
            "Inflation (%)": "FP.CPI.TOTL.ZG",
            "Unemployment (%)": "SL.UEM.TOTL.ZS",
            "Current account (% GDP)": "BN.CAB.XOKA.GD.ZS",
            "GDP per capita (current USD)": "NY.GDP.PCAP.CD",
        }
        a, b = st.columns(2)
        with a:
            country_name = st.selectbox("Country", list(countries), key="gov_wb_country")
        with b:
            indicator_name = st.selectbox("Indicator", list(indicators), key="gov_wb_indicator")
        if st.button("LOAD WORLD BANK SERIES", type="primary"):
            st.session_state["gov_wb_request"] = [countries[country_name], indicators[indicator_name], country_name, indicator_name]
        request = st.session_state.get("gov_wb_request")
        if request:
            try:
                frame = world_bank_series(request[0], request[1])
            except Exception as exc:
                st.error(f"World Bank unavailable: {type(exc).__name__}: {exc}")
                frame = pd.DataFrame()
            if not frame.empty:
                fig = px.line(frame, x="Year", y="Value", markers=True, title=f"{request[2]} · {request[3]}")
                fig.update_layout(template="plotly_dark", height=420)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(frame.sort_values("Year", ascending=False), use_container_width=True, hide_index=True)
                st.download_button("EXPORT WORLD BANK CSV", frame.to_csv(index=False).encode("utf-8"), "world_bank_indicator.csv", "text/csv")
                st.caption(f"Source: World Bank Open Data API · Retrieved {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.")
            else:
                st.info("No observations returned for the selected country and indicator.")

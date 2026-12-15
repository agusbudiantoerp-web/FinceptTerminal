from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

DATA_GOV = "https://catalog.data.gov/api/3/action"
TREASURY = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
WORLD_BANK = "https://api.worldbank.org/v2"

CKAN_PORTALS = {
    "United States": "https://catalog.data.gov",
    "United Kingdom": "https://data.gov.uk",
    "Australia": "https://data.gov.au",
    "Italy": "https://www.dati.gov.it",
    "Brazil": "https://dados.gov.br",
    "Latvia": "https://data.gov.lv",
    "Slovenia": "https://podatki.gov.si",
    "Uruguay": "https://catalogodatos.gub.uy",
}


def normalize_ckan_results(payload: dict) -> pd.DataFrame:
    """Normalize a CKAN package_search response without assuming optional fields exist."""
    if not isinstance(payload, dict) or not payload.get("success"):
        raise ValueError("CKAN catalogue response did not report success.")
    result = payload.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("results"), list):
        raise ValueError("CKAN catalogue response has an invalid result schema.")
    rows = []
    for item in result["results"]:
        if not isinstance(item, dict):
            continue
        organization = item.get("organization")
        organization = organization if isinstance(organization, dict) else {}
        resources = item.get("resources")
        resources = resources if isinstance(resources, list) else []
        tags = item.get("tags")
        tags = tags if isinstance(tags, list) else []
        rows.append({
            "Title": str(item.get("title") or ""),
            "Publisher": str(organization.get("title") or organization.get("name") or ""),
            "Modified": str(item.get("metadata_modified") or item.get("metadata_created") or ""),
            "Formats": ", ".join(sorted({
                str(resource.get("format") or "").strip().upper()
                for resource in resources if isinstance(resource, dict) and resource.get("format")
            })),
            "Resource Count": len(resources),
            "Tags": ", ".join(str(tag.get("display_name") or tag.get("name") or "")
                              for tag in tags if isinstance(tag, dict)),
            "Dataset URL": str(item.get("url") or ""),
            "Dataset ID": str(item.get("id") or ""),
        })
    return pd.DataFrame(rows, columns=[
        "Title", "Publisher", "Modified", "Formats", "Resource Count",
        "Tags", "Dataset URL", "Dataset ID",
    ])


@st.cache_data(ttl=1800, show_spinner=False)
def search_ckan_datasets(portal: str, query: str, rows: int = 20) -> pd.DataFrame:
    """Search one of the explicitly allow-listed public CKAN catalogues."""
    if portal not in CKAN_PORTALS:
        raise ValueError("Unsupported CKAN portal.")
    query = str(query or "").strip()
    if not query:
        raise ValueError("Enter a search term.")
    if len(query) > 200:
        raise ValueError("Search term must be 200 characters or fewer.")
    if isinstance(rows, bool) or not isinstance(rows, int) or not 1 <= rows <= 100:
        raise ValueError("rows must be an integer between 1 and 100.")
    base = CKAN_PORTALS[portal].rstrip("/")
    payload = _json(f"{base}/api/3/action/package_search", {"q": query, "rows": rows})
    return normalize_ckan_results(payload)


def government_dataset_quality(frame: pd.DataFrame) -> dict:
    """Return transparent catalogue coverage diagnostics, not a quality certification."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    count = len(frame)
    def present(column: str) -> int:
        if column not in frame:
            return 0
        values = frame[column]
        return int(values.fillna("").astype(str).str.strip().ne("").sum())
    return {
        "datasets": count,
        "publishers_present": present("Publisher"),
        "modified_dates_present": present("Modified"),
        "resource_links_present": present("Dataset URL"),
        "resource_metadata_present": present("Resource Count"),
        "publisher_coverage_pct": (present("Publisher") / count * 100) if count else 0.0,
        "modified_coverage_pct": (present("Modified") / count * 100) if count else 0.0,
        "resource_link_coverage_pct": (present("Dataset URL") / count * 100) if count else 0.0,
    }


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


def build_world_bank_comparison(country_series: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Align country indicator observations by year without filling missing values."""
    if not isinstance(country_series, dict):
        raise TypeError("Country series must be supplied as a dictionary.")
    if not country_series:
        return pd.DataFrame(columns=["Year"])
    aligned = []
    for country, frame in country_series.items():
        label = str(country).strip()
        if not label:
            raise ValueError("Country labels cannot be empty.")
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"Series for {label} must be a DataFrame.")
        if frame.empty:
            continue
        if not {"Year", "Value"}.issubset(frame.columns):
            raise ValueError(f"Series for {label} must contain Year and Value columns.")
        years = pd.to_numeric(frame["Year"], errors="coerce")
        if years.isna().any() or not np.isfinite(years.to_numpy(dtype=float)).all() or (years % 1 != 0).any():
            raise ValueError(f"Years for {label} must be finite whole numbers.")
        values = pd.to_numeric(frame["Value"], errors="coerce")
        if values.notna().any() and not np.isfinite(values.dropna().to_numpy(dtype=float)).all():
            raise ValueError(f"Values for {label} must be finite when present.")
        normalized = pd.DataFrame({"Year": years.astype(int), label: values})
        if normalized["Year"].duplicated().any():
            raise ValueError(f"Series for {label} contains duplicate years.")
        aligned.append(normalized)
    if not aligned:
        return pd.DataFrame(columns=["Year"])
    result = aligned[0]
    for frame in aligned[1:]:
        result = result.merge(frame, on="Year", how="outer", validate="one_to_one")
    return result.sort_values("Year").reset_index(drop=True)


def government_data_page() -> None:
    st.title("GOVERNMENT OPEN DATA")
    st.caption("Official public-data catalogues and fiscal/statistical series. Coverage and update frequency depend on each government publisher.")
    tab_catalog, tab_ckan, tab_fiscal, tab_macro = st.tabs([
        "Data.gov Catalogue", "Global CKAN Portals", "US Treasury Fiscal Data", "World Bank Indicators"
    ])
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
    with tab_ckan:
        st.subheader("Global Government CKAN Catalogues")
        st.caption("Searches official public catalogues. Dataset availability, licence and refresh cadence are controlled by each publisher.")
        left, right = st.columns([2, 1])
        with left:
            portal = st.selectbox("Government portal", list(CKAN_PORTALS), key="gov_ckan_portal")
            ckan_query = st.text_input("Dataset search", "energy production", key="gov_ckan_query")
        with right:
            ckan_rows = st.selectbox("Maximum results", [10, 20, 50, 100], index=1, key="gov_ckan_rows")
        if st.button("SEARCH GOVERNMENT PORTAL", type="primary", key="gov_ckan_search_button"):
            st.session_state["gov_ckan_request"] = [portal, ckan_query.strip(), int(ckan_rows)]
        request = st.session_state.get("gov_ckan_request")
        if request:
            try:
                frame = search_ckan_datasets(*request)
            except Exception as exc:
                st.error(f"{request[0]} catalogue unavailable: {type(exc).__name__}: {exc}")
                frame = pd.DataFrame()
            if not frame.empty:
                quality = government_dataset_quality(frame)
                m1, m2, m3 = st.columns(3)
                m1.metric("DATASETS", quality["datasets"])
                m2.metric("PUBLISHER COVERAGE", f"{quality['publisher_coverage_pct']:.0f}%")
                m3.metric("RESOURCE LINK COVERAGE", f"{quality['resource_link_coverage_pct']:.0f}%")
                st.dataframe(frame, use_container_width=True, hide_index=True, column_config={
                    "Dataset URL": st.column_config.LinkColumn("Catalogue record")
                })
                st.download_button("EXPORT CKAN CATALOGUE CSV", frame.to_csv(index=False).encode("utf-8"),
                                   "government_ckan_catalogue.csv", "text/csv", key="gov_ckan_export")
                st.caption("Coverage metrics describe metadata fields returned by the catalogue; they do not certify dataset accuracy or licensing.")
            else:
                st.info("No dataset records returned. Check the query or try another public portal.")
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
            country_names = st.multiselect("Countries to compare", list(countries), default=["Indonesia", "United States", "China"], key="gov_wb_countries")
        with b:
            indicator_name = st.selectbox("Indicator", list(indicators), key="gov_wb_indicator")
        if st.button("LOAD WORLD BANK COMPARISON", type="primary"):
            st.session_state["gov_wb_request"] = [country_names, indicators[indicator_name], indicator_name]
        request = st.session_state.get("gov_wb_request")
        if request:
            country_list, indicator_code, selected_indicator = request
            if not country_list:
                st.warning("Select at least one country.")
            else:
                country_series = {}
                for selected_country in country_list:
                    try:
                        country_series[selected_country] = world_bank_series(countries[selected_country], indicator_code)
                    except Exception as exc:
                        st.warning(f"{selected_country} unavailable: {type(exc).__name__}: {exc}")
                try:
                    comparison = build_world_bank_comparison(country_series)
                except (TypeError, ValueError) as exc:
                    st.error(f"World Bank data validation failed: {exc}")
                    comparison = pd.DataFrame()
                if not comparison.empty and len(comparison.columns) > 1:
                    long_frame = comparison.melt(id_vars="Year", var_name="Country", value_name="Value").dropna(subset=["Value"])
                    fig = px.line(long_frame, x="Year", y="Value", color="Country", markers=True,
                                  title=f"Country comparison · {selected_indicator}")
                    fig.update_layout(template="plotly_dark", height=420)
                    st.plotly_chart(fig, use_container_width=True)
                    st.dataframe(comparison.sort_values("Year", ascending=False), use_container_width=True, hide_index=True)
                    st.download_button("EXPORT WORLD BANK COMPARISON CSV", comparison.to_csv(index=False).encode("utf-8"),
                                       "world_bank_country_comparison.csv", "text/csv")
                    st.caption(f"Source: World Bank Open Data API · Retrieved {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. Missing country-years remain blank; series are not interpolated.")
                else:
                    st.info("No comparable observations returned for the selected countries and indicator.")

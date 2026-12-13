from __future__ import annotations

from datetime import datetime, timezone
import math

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


COUNTRIES = {
    "Indonesia": "IDN", "United States": "USA", "China": "CHN",
    "Australia": "AUS", "India": "IND", "Japan": "JPN",
    "Singapore": "SGP", "South Korea": "KOR", "Brazil": "BRA",
    "United Kingdom": "GBR", "Germany": "DEU", "Saudi Arabia": "SAU",
}
INDICATORS = {
    "GDP growth (%)": ("NY.GDP.MKTP.KD.ZG", "Annual real GDP growth", "%"),
    "Inflation (%)": ("FP.CPI.TOTL.ZG", "Consumer price inflation", "%"),
    "Unemployment (%)": ("SL.UEM.TOTL.ZS", "Unemployment, modeled ILO estimate", "%"),
    "Current account (% GDP)": ("BN.CAB.XOKA.GD.ZS", "Current account balance", "% GDP"),
    "Gross savings (% GDP)": ("NY.GNS.ICTR.ZS", "Gross domestic savings", "% GDP"),
    "FDI net inflows (% GDP)": ("BX.KLT.DINV.WD.GD.ZS", "Foreign direct investment, net inflows", "% GDP"),
    "Trade (% GDP)": ("NE.TRD.GNFS.ZS", "Trade in goods and services", "% GDP"),
    "Central government debt (% GDP)": ("GC.DOD.TOTL.GD.ZS", "Central government debt", "% GDP"),
    "GDP per capita (current USD)": ("NY.GDP.PCAP.CD", "GDP per capita", "USD"),
    "Population (millions)": ("SP.POP.TOTL", "Population", "persons"),
}


def normalize_observations(payload, country_name: str, indicator_name: str) -> pd.DataFrame:
    """Normalize World Bank API records and discard missing or malformed values."""
    if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[1], list):
        return pd.DataFrame(columns=["Country", "Country code", "Indicator", "Year", "Value", "Unit"])
    rows = []
    for item in payload[1]:
        if not isinstance(item, dict) or item.get("value") is None:
            continue
        if isinstance(item.get("value"), bool):
            continue
        try:
            year, value = int(item["date"]), float(item["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 1800 <= year <= 2200 or not pd.notna(value) or not pd.api.types.is_number(value) or not math.isfinite(value):
            continue
        rows.append({
            "Country": country_name,
            "Country code": item.get("countryiso3code") or "",
            "Indicator": indicator_name,
            "Year": year,
            "Value": value,
            "Unit": INDICATORS.get(indicator_name, ("", "", ""))[2],
        })
    if not rows:
        return pd.DataFrame(columns=["Country", "Country code", "Indicator", "Year", "Value", "Unit"])
    return pd.DataFrame(rows).drop_duplicates(["Country", "Indicator", "Year"]).sort_values("Year")


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_world_bank_indicator(country_code: str, indicator_code: str, start_year: int, end_year: int) -> pd.DataFrame:
    url = f"https://api.worldbank.org/v2/country/{country_code}/indicator/{indicator_code}"
    response = requests.get(url, params={
        "format": "json", "per_page": 2000, "date": f"{start_year}:{end_year}"
    }, timeout=25)
    response.raise_for_status()
    payload = response.json()
    country_name = country_code
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        country_name = payload[0].get("country", {}).get("value", country_code)
    indicator_name = next((name for name, spec in INDICATORS.items() if spec[0] == indicator_code), indicator_code)
    return normalize_observations(payload, country_name, indicator_name)


def load_macro_panel(country_codes, indicator_names, start_year: int, end_year: int) -> pd.DataFrame:
    if (isinstance(start_year, bool) or isinstance(end_year, bool)
            or not isinstance(start_year, int) or not isinstance(end_year, int)
            or not 1800 <= start_year <= end_year <= 2200):
        raise ValueError("Macro observation years must be integers between 1800 and 2200, with start_year <= end_year.")
    unknown_countries = set(country_codes).difference(COUNTRIES.values())
    unknown_indicators = set(indicator_names).difference(INDICATORS)
    if unknown_countries or unknown_indicators:
        raise ValueError("Unknown macro country codes or indicator names.")
    frames = []
    errors = []
    for code in country_codes:
        country_name = next((name for name, value in COUNTRIES.items() if value == code), code)
        for indicator_name in indicator_names:
            indicator_code = INDICATORS[indicator_name][0]
            try:
                frame = fetch_world_bank_indicator(code, indicator_code, start_year, end_year)
                if not frame.empty:
                    frame["Country"] = country_name
                    frames.append(frame)
            except Exception as exc:
                errors.append(f"{country_name} · {indicator_name}: {type(exc).__name__}")
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["Country", "Country code", "Indicator", "Year", "Value", "Unit"]
    )
    return result, errors


def macro_intelligence_page():
    st.title("GLOBAL MACRO INTELLIGENCE")
    st.caption("Cross-country macro regime monitor · World Bank Open Data · Annual observations, not live market quotes")
    with st.container(border=True):
        left, right = st.columns(2)
        with left:
            countries = st.multiselect("Countries / economies", list(COUNTRIES), default=["Indonesia", "United States", "China", "Australia"])
            indicators = st.multiselect("Macro indicators", list(INDICATORS), default=[
                "GDP growth (%)", "Inflation (%)", "Unemployment (%)", "Current account (% GDP)"
            ])
        with right:
            current_year = datetime.now(timezone.utc).year
            years = st.slider("Observation window", 2000, current_year, (2010, current_year))
            st.caption("World Bank series are annual and may be published with a reporting lag. Missing observations remain missing; no interpolation or forecasts are inserted.")
    if not countries or not indicators:
        st.info("Pilih minimal satu negara dan satu indikator.")
        return
    if st.button("LOAD GLOBAL MACRO DATA", type="primary", key="load_global_macro"):
        with st.spinner("Retrieving official World Bank observations…"):
            panel, errors = load_macro_panel([COUNTRIES[x] for x in countries], indicators, years[0], years[1])
        st.session_state["ulil_macro_panel"] = panel
        st.session_state["ulil_macro_errors"] = errors
    panel = st.session_state.get("ulil_macro_panel", pd.DataFrame())
    if panel.empty:
        st.info("Belum ada data dimuat. Tekan LOAD GLOBAL MACRO DATA untuk mengambil observasi.")
        return
    filtered = panel[panel["Country"].isin(countries) & panel["Indicator"].isin(indicators)].copy()
    latest = filtered.sort_values("Year").groupby(["Country", "Indicator"], as_index=False).tail(1)
    st.subheader("Latest available macro snapshot")
    st.dataframe(latest.sort_values(["Indicator", "Country"]), use_container_width=True, hide_index=True)
    st.subheader("Cross-country comparison")
    chosen = st.selectbox("Indicator to compare", indicators, key="macro_compare_indicator")
    compare = filtered[filtered["Indicator"] == chosen]
    if not compare.empty:
        fig = px.line(compare, x="Year", y="Value", color="Country", markers=True,
                      title=f"{chosen} · annual observations")
        fig.update_layout(template="plotly_dark", height=430, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        pivot = compare.pivot_table(index="Year", columns="Country", values="Value", aggfunc="last")
        st.dataframe(pivot.sort_index(ascending=False), use_container_width=True)
    st.subheader("Macro data matrix")
    st.dataframe(filtered.sort_values(["Indicator", "Country", "Year"], ascending=[True, True, False]),
                 use_container_width=True, hide_index=True)
    st.download_button("EXPORT MACRO DATA CSV", filtered.to_csv(index=False).encode("utf-8"),
                       "ulil_global_macro_data.csv", "text/csv")
    errors = st.session_state.get("ulil_macro_errors", [])
    if errors:
        with st.expander(f"Provider diagnostics ({len(errors)})"):
            st.write("\n".join(errors))
    st.caption("Source: World Bank API. Indicators are historical annual releases; country definitions, revisions and methodology can differ. This dashboard is descriptive, not a macro forecast or investment recommendation.")

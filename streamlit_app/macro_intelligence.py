from __future__ import annotations

from datetime import datetime, timezone
import math

import numpy as np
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
    if not isinstance(country_code, str) or country_code not in COUNTRIES.values():
        raise ValueError("Unknown World Bank country code.")
    allowed_indicators = {spec[0] for spec in INDICATORS.values()}
    if not isinstance(indicator_code, str) or indicator_code not in allowed_indicators:
        raise ValueError("Unknown World Bank indicator code.")
    if (isinstance(start_year, bool) or isinstance(end_year, bool)
            or not isinstance(start_year, int) or not isinstance(end_year, int)
            or not 1800 <= start_year <= end_year <= 2200):
        raise ValueError("Macro observation years must be integers between 1800 and 2200, with start_year <= end_year.")
    url = f"https://api.worldbank.org/v2/country/{country_code}/indicator/{indicator_code}"
    response = requests.get(url, params={
        "format": "json", "per_page": 2000, "date": f"{start_year}:{end_year}"
    }, timeout=25)
    response.raise_for_status()
    try:
        payload = response.json()
    except (ValueError, TypeError) as exc:
        raise ValueError("World Bank returned an invalid JSON payload.") from exc
    country_name = country_code
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        country_meta = payload[0].get("country")
        if isinstance(country_meta, dict) and isinstance(country_meta.get("value"), str):
            country_name = country_meta["value"]
    indicator_name = next((name for name, spec in INDICATORS.items() if spec[0] == indicator_code), indicator_code)
    return normalize_observations(payload, country_name, indicator_name)


def load_macro_panel(country_codes, indicator_names, start_year: int, end_year: int) -> pd.DataFrame:
    if (isinstance(start_year, bool) or isinstance(end_year, bool)
            or not isinstance(start_year, int) or not isinstance(end_year, int)
            or not 1800 <= start_year <= end_year <= 2200):
        raise ValueError("Macro observation years must be integers between 1800 and 2200, with start_year <= end_year.")
    if isinstance(country_codes, (str, bytes)) or not isinstance(country_codes, (list, tuple, set)):
        raise ValueError("Country codes must be a list, tuple, or set.")
    if isinstance(indicator_names, (str, bytes)) or not isinstance(indicator_names, (list, tuple, set)):
        raise ValueError("Indicator names must be a list, tuple, or set.")
    country_codes = list(dict.fromkeys(country_codes))
    indicator_names = list(dict.fromkeys(indicator_names))
    if not country_codes or not indicator_names:
        raise ValueError("Select at least one country and one macro indicator.")
    if len(country_codes) > len(COUNTRIES) or len(indicator_names) > len(INDICATORS):
        raise ValueError("Macro panel selection exceeds supported country or indicator limits.")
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


def build_macro_regime_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Build descriptive latest-vs-prior macro momentum and trailing z-scores."""
    required = {"Country", "Indicator", "Year", "Value", "Unit"}
    if not isinstance(panel, pd.DataFrame) or not required.issubset(panel.columns):
        raise ValueError("Macro panel is missing required observation columns.")
    if panel.columns.has_duplicates:
        raise ValueError("Macro panel columns must be unique.")
    if panel.empty:
        return pd.DataFrame(columns=[
            "Country", "Indicator", "Latest Year", "Latest Value", "Prior Year",
            "Prior Value", "Annual Change", "Trailing Z-Score", "Observations", "Unit"
        ])
    frame = panel[["Country", "Indicator", "Year", "Value", "Unit"]].copy()
    if frame[["Year", "Value"]].apply(
        lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_)))
    ).any().any():
        raise ValueError("Macro year and value fields cannot contain boolean values.")
    frame["Year"] = pd.to_numeric(frame["Year"], errors="coerce")
    frame["Value"] = pd.to_numeric(frame["Value"], errors="coerce")
    if not np.isfinite(frame[["Year", "Value"]].to_numpy(dtype=float)).all():
        raise ValueError("Macro panel contains non-finite years or values.")
    if (frame["Year"] % 1 != 0).any():
        raise ValueError("Macro observation years must be whole numbers.")
    if frame.duplicated(["Country", "Indicator", "Year"]).any():
        raise ValueError("Macro panel contains duplicate country-indicator-year observations.")
    rows = []
    for (country, indicator), group in frame.sort_values("Year").groupby(["Country", "Indicator"], sort=True):
        values = group["Value"].to_numpy(dtype=float)
        years = group["Year"].to_numpy(dtype=int)
        latest, prior = float(values[-1]), float(values[-2]) if len(values) > 1 else np.nan
        history = values[-6:]
        std = float(np.std(history, ddof=1)) if len(history) >= 3 else np.nan
        z_score = (latest - float(np.mean(history))) / std if np.isfinite(std) and std > 0 else np.nan
        rows.append({
            "Country": country, "Indicator": indicator,
            "Latest Year": int(years[-1]), "Latest Value": latest,
            "Prior Year": int(years[-2]) if len(years) > 1 else np.nan,
            "Prior Value": prior, "Annual Change": latest - prior if len(years) > 1 else np.nan,
            "Trailing Z-Score": z_score, "Observations": len(values),
            "Unit": group["Unit"].iloc[-1],
        })
    return pd.DataFrame(rows)


def build_growth_inflation_regimes(panel: pd.DataFrame, threshold: float = 0.2) -> pd.DataFrame:
    """Classify descriptive growth/inflation momentum from latest available annual data.

    GDP and inflation series are matched by country, not forced to the same year.
    Momentum uses latest minus immediately prior available observation. The
    classification is a descriptive quadrant, not a forecast or policy signal.
    """
    required = {"Country", "Indicator", "Year", "Value"}
    if not isinstance(panel, pd.DataFrame) or not required.issubset(panel.columns):
        raise ValueError("Macro panel must include Country, Indicator, Year and Value.")
    if panel.columns.has_duplicates:
        raise ValueError("Macro panel columns must be unique.")
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, (int, float, np.number)) or not math.isfinite(float(threshold)) or threshold < 0:
        raise ValueError("Momentum threshold must be a finite non-negative number.")
    if panel.empty:
        return pd.DataFrame(columns=[
            "Country", "GDP latest year", "GDP growth (%)", "GDP change (pp)",
            "Growth momentum", "Inflation latest year", "Inflation (%)",
            "Inflation change (pp)", "Inflation momentum", "Descriptive regime"
        ])
    data = panel[["Country", "Indicator", "Year", "Value"]].copy()
    if data[["Year", "Value"]].apply(
        lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_)))
    ).any().any():
        raise ValueError("Macro year and value fields cannot contain boolean values.")
    data["Year"] = pd.to_numeric(data["Year"], errors="coerce")
    data["Value"] = pd.to_numeric(data["Value"], errors="coerce")
    if data[["Year", "Value"]].isna().any().any() or not np.isfinite(data[["Year", "Value"]].to_numpy(dtype=float)).all():
        raise ValueError("Macro panel contains missing or non-finite years or values.")
    if ((data["Year"] % 1 != 0) | (data["Year"] < 1800) | (data["Year"] > 2200)).any():
        raise ValueError("Macro observation years must be whole numbers between 1800 and 2200.")
    if data[["Country", "Indicator"]].isna().any().any():
        raise ValueError("Macro country and indicator labels cannot be missing.")
    if data.duplicated(["Country", "Indicator", "Year"]).any():
        raise ValueError("Macro panel contains duplicate country-indicator-year observations.")
    rows = []
    for country, group in data.groupby("Country", sort=True):
        def series_momentum(indicator):
            observations = group[group["Indicator"].eq(indicator)].sort_values("Year")
            if observations.empty:
                return None
            latest = observations.iloc[-1]
            prior = observations.iloc[-2] if len(observations) > 1 else None
            change = float(latest["Value"] - prior["Value"]) if prior is not None else np.nan
            if not np.isfinite(change):
                momentum = "INSUFFICIENT HISTORY"
            elif change > threshold:
                momentum = "ACCELERATING"
            elif change < -threshold:
                momentum = "DECELERATING"
            else:
                momentum = "STABLE"
            return {"year": int(latest["Year"]), "value": float(latest["Value"]), "change": change, "momentum": momentum}
        growth = series_momentum("GDP growth (%)")
        inflation = series_momentum("Inflation (%)")
        g = growth["momentum"] if growth else "MISSING"
        i = inflation["momentum"] if inflation else "MISSING"
        if g == "MISSING" or i == "MISSING":
            regime = "INSUFFICIENT INDICATOR COVERAGE"
        elif "INSUFFICIENT HISTORY" in {g, i}:
            regime = "INSUFFICIENT HISTORY"
        elif g == "ACCELERATING" and i == "DECELERATING":
            regime = "GOLDILOCKS-LIKE MOMENTUM"
        elif g == "DECELERATING" and i == "ACCELERATING":
            regime = "STAGFLATIONARY PRESSURE"
        elif g == "ACCELERATING" and i == "ACCELERATING":
            regime = "REFLATIONARY EXPANSION"
        elif g == "DECELERATING" and i == "DECELERATING":
            regime = "DISINFLATIONARY SLOWDOWN"
        else:
            regime = "MIXED / STABLE MOMENTUM"
        rows.append({
            "Country": country,
            "GDP latest year": growth["year"] if growth else np.nan,
            "GDP growth (%)": growth["value"] if growth else np.nan,
            "GDP change (pp)": growth["change"] if growth else np.nan,
            "Growth momentum": g,
            "Inflation latest year": inflation["year"] if inflation else np.nan,
            "Inflation (%)": inflation["value"] if inflation else np.nan,
            "Inflation change (pp)": inflation["change"] if inflation else np.nan,
            "Inflation momentum": i,
            "Descriptive regime": regime,
        })
    return pd.DataFrame(rows)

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
    st.subheader("Macro momentum & historical regime")
    regime = build_macro_regime_summary(filtered)
    st.caption("Annual change compares the latest and immediately preceding available observations. Trailing z-score uses up to six latest annual observations; it is descriptive, not a forecast or a standardized risk signal.")
    st.dataframe(regime.sort_values(["Indicator", "Country"]), use_container_width=True, hide_index=True)
    st.subheader("Growth / inflation regime matrix")
    regime_matrix = build_growth_inflation_regimes(filtered)
    st.caption("Momentum compares each indicator with its immediately preceding available annual observation. GDP and inflation may refer to different latest years. Regime labels are descriptive quadrants, not forecasts.")
    st.dataframe(regime_matrix, use_container_width=True, hide_index=True)
    st.download_button("EXPORT MACRO REGIME MATRIX CSV", regime_matrix.to_csv(index=False).encode("utf-8"), "ulil_macro_regime_matrix.csv", "text/csv")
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

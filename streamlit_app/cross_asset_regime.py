from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from fx_currency_intelligence import FX_PAIRS, _download_fx, _metrics
from global_rates_intelligence import fetch_us_treasury_curve, curve_snapshot, curve_spreads
from macro_intelligence import COUNTRIES, INDICATORS, load_macro_panel


def build_cross_asset_snapshot(macro: pd.DataFrame, fx: pd.DataFrame,
                               rates: pd.DataFrame) -> pd.DataFrame:
    """Create a transparent, descriptive cross-asset snapshot from validated source frames."""
    rows: list[dict] = []
    if isinstance(macro, pd.DataFrame) and not macro.empty:
        required = {"Country", "Indicator", "Year", "Value"}
        if not required.issubset(macro.columns):
            raise ValueError("Macro panel is missing required columns.")
        for (country, indicator), group in macro.groupby(["Country", "Indicator"]):
            group = group.sort_values("Year")
            values = pd.to_numeric(group["Value"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                continue
            latest = float(values.iloc[-1])
            prior = float(values.iloc[-2]) if len(values) > 1 else np.nan
            rows.append({"Asset Class": "Macro", "Market": str(country),
                         "Indicator": str(indicator), "Latest": latest,
                         "Change": latest - prior if np.isfinite(prior) else np.nan,
                         "Observation": str(int(group["Year"].iloc[-1]))})
    if isinstance(fx, pd.DataFrame) and not fx.empty:
        metrics = _metrics(fx)
        for _, item in metrics.iterrows():
            rows.append({"Asset Class": "FX", "Market": str(item["Ticker"]),
                         "Indicator": "Period return (%)", "Latest": float(item["Last"]),
                         "Change": float(item["Period return (%)"]),
                         "Observation": str(fx.index.max().date())})
    if isinstance(rates, pd.DataFrame) and not rates.empty:
        snapshot = curve_snapshot(rates)
        for _, item in snapshot.iterrows():
            rows.append({"Asset Class": "Rates", "Market": "US Treasury",
                         "Indicator": f'{item["Tenor"]} yield (%)',
                         "Latest": float(item["Yield (%)"]),
                         "Change": float(item["1D Change (bps)"]) if pd.notna(item["1D Change (bps)"]) else np.nan,
                         "Observation": str(pd.Timestamp(item["Observation Date"]).date())})
    result = pd.DataFrame(rows, columns=["Asset Class", "Market", "Indicator", "Latest", "Change", "Observation"])
    if not result.empty:
        for column in ("Latest", "Change"):
            result[column] = pd.to_numeric(result[column], errors="coerce")
            if not np.isfinite(result[column].dropna().to_numpy(dtype=float)).all():
                raise ValueError("Cross-asset snapshot contains non-finite numeric values.")
    return result


def cross_asset_regime_page() -> None:
    st.title("CROSS-ASSET REGIME & TRANSMISSION MONITOR")
    st.caption("Unified descriptive view of World Bank macro observations, Yahoo Finance FX reference series and FRED US Treasury yields. Sources retain their own frequency and quote conventions.")
    with st.expander("Source selection", expanded=True):
        left, right = st.columns(2)
        with left:
            countries = st.multiselect("Macro economies", list(COUNTRIES), default=["Indonesia", "United States", "China"])
            indicators = st.multiselect("Macro indicators", list(INDICATORS), default=["GDP growth (%)", "Inflation (%)", "Current account (% GDP)"])
            year_range = st.slider("Macro observation years", 2000, 2026, (2015, 2026))
        with right:
            pairs = st.multiselect("FX pairs", list(FX_PAIRS), default=["USD/IDR", "USD/JPY", "EUR/USD", "AUD/USD"])
            period = st.selectbox("FX history", ["3mo", "6mo", "1y", "2y"], index=2)
    if st.button("REFRESH CROSS-ASSET SNAPSHOT", type="primary", key="cross_asset_refresh"):
        macro, macro_errors = load_macro_panel([COUNTRIES[x] for x in countries], indicators, *year_range) if countries and indicators else (pd.DataFrame(), [])
        fx_raw = _download_fx(tuple(FX_PAIRS[x] for x in pairs), period) if pairs else pd.DataFrame()
        rates, rate_errors = fetch_us_treasury_curve()
        reverse = {value: key for key, value in FX_PAIRS.items()}
        fx = fx_raw.rename(columns={key: reverse.get(key, key) for key in fx_raw.columns})
        st.session_state["cross_asset_snapshot"] = build_cross_asset_snapshot(macro, fx, rates)
        st.session_state["cross_asset_diagnostics"] = {"World Bank": macro_errors, "FRED": rate_errors}
        st.session_state["cross_asset_sources"] = {"Macro observations": len(macro), "FX observations": len(fx), "Rates observations": len(rates)}
        st.session_state["cross_asset_fx_raw"] = fx.copy()
        st.session_state["cross_asset_rates_raw"] = rates.copy()
    snapshot = st.session_state.get("cross_asset_snapshot", pd.DataFrame())
    if snapshot.empty:
        st.info("Pilih sumber data, lalu refresh untuk membangun snapshot lintas aset.")
        return
    counts = st.session_state.get("cross_asset_sources", {})
    cols = st.columns(3)
    for col, label in zip(cols, ("Macro observations", "FX observations", "Rates observations")):
        col.metric(label.upper(), f'{counts.get(label, 0):,}')
    st.subheader("Cross-asset source matrix")
    st.dataframe(snapshot, use_container_width=True, hide_index=True)
    fx_raw = st.session_state.get("cross_asset_fx_raw", pd.DataFrame())
    rates_raw = st.session_state.get("cross_asset_rates_raw", pd.DataFrame())
    transmission = build_cross_asset_transmission_matrix(fx_raw, rates_raw, min_observations=20)
    st.subheader("FX–Rates Transmission Correlation")
    st.caption("Pairwise historical correlation of FX percentage returns and daily Treasury-yield changes. This is descriptive co-movement, not causal transmission or a forecast; observations are timestamp-aligned without forward-fill.")
    if not transmission.empty:
        st.dataframe(transmission.round(3), use_container_width=True)
        fig_corr = px.imshow(transmission, zmin=-1, zmax=1, color_continuous_scale="RdBu",
                             aspect="auto", text_auto=".2f", template="plotly_dark")
        fig_corr.update_layout(height=max(360, 65 * len(transmission)))
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Belum cukup observasi historis yang selaras untuk menghitung korelasi FX–rates (minimum 20 perubahan valid).")

    st.subheader("Observed changes by asset class")
    changes = snapshot.dropna(subset=["Change"]).copy()
    if not changes.empty:
        fig = px.bar(changes, x="Market", y="Change", color="Asset Class", facet_row="Asset Class",
                     hover_data=["Indicator", "Observation"], template="plotly_dark")
        fig.update_layout(height=max(420, 170 * changes["Asset Class"].nunique()))
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("EXPORT CROSS-ASSET SNAPSHOT CSV", snapshot.to_csv(index=False).encode("utf-8"),
                       "ulil_cross_asset_regime_snapshot.csv", "text/csv")
    diagnostics = st.session_state.get("cross_asset_diagnostics", {})
    if any(diagnostics.values()):
        with st.expander("Provider diagnostics"):
            st.json(diagnostics)
    st.caption("This monitor does not infer causality, generate forecasts, normalize unlike quote conventions, or produce trade signals. Macro data is annual, FX data is a Yahoo Finance reference series, and Treasury yields are daily FRED observations.")


def build_cross_asset_transmission_matrix(fx: pd.DataFrame, rates: pd.DataFrame,
                                         min_observations: int = 20) -> pd.DataFrame:
    """Estimate pairwise Pearson correlation between FX returns and Treasury yield changes.

    FX series are converted to percentage returns; yield series remain in basis-point
    changes. Correlation is unitless, but source frequencies are aligned by timestamp
    and missing observations are never forward-filled.
    """
    if isinstance(min_observations, bool) or not isinstance(min_observations, (int, np.integer)) or min_observations < 3:
        raise ValueError("min_observations must be an integer of at least 3.")
    if not isinstance(fx, pd.DataFrame) or not isinstance(rates, pd.DataFrame):
        raise ValueError("FX and rates inputs must be DataFrames.")
    series: dict[str, pd.Series] = {}
    if not fx.empty:
        for name in fx.columns:
            values = pd.to_numeric(fx[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
            returns = values.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan) * 100.0
            if returns.notna().sum() >= min_observations:
                series[f"FX: {name} return (%)"] = returns
    if not rates.empty:
        for name in rates.columns:
            values = pd.to_numeric(rates[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
            changes = values.diff().replace([np.inf, -np.inf], np.nan) * 100.0
            if changes.notna().sum() >= min_observations:
                series[f"Rates: {name} change (bps)"] = changes
    if len(series) < 2:
        return pd.DataFrame()
    aligned = pd.concat(series, axis=1).sort_index()
    correlation = aligned.corr(min_periods=min_observations)
    return correlation.where(np.isfinite(correlation))

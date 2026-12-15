from __future__ import annotations

from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

FRED_SERIES = {
    "1M": ("DGS1MO", 1 / 12),
    "3M": ("DGS3MO", 0.25),
    "6M": ("DGS6MO", 0.5),
    "1Y": ("DGS1", 1.0),
    "2Y": ("DGS2", 2.0),
    "5Y": ("DGS5", 5.0),
    "7Y": ("DGS7", 7.0),
    "10Y": ("DGS10", 10.0),
    "20Y": ("DGS20", 20.0),
    "30Y": ("DGS30", 30.0),
}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def normalize_curve(frame: pd.DataFrame, date_col: str = "DATE") -> pd.DataFrame:
    """Validate and normalize a date-indexed percentage-yield curve."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Yield curve data is empty.")
    data = frame.copy()
    if date_col in data.columns:
        data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
        data = data.set_index(date_col)
    data.index = pd.to_datetime(data.index, errors="coerce")
    data = data.loc[~data.index.isna()].sort_index()
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    if data.empty:
        raise ValueError("No valid numeric yields were found.")
    if (data.dropna(how="all") < -5).any().any() or (data > 100).any().any():
        raise ValueError("Yields must be expressed in percentage points (for example, 4.25).")
    return data


def curve_snapshot(curve: pd.DataFrame, tenors: dict[str, float] | None = None) -> pd.DataFrame:
    """Return latest tenor yields and changes in basis points."""
    tenors = tenors or {name: spec[1] for name, spec in FRED_SERIES.items()}
    rows = []
    for tenor, maturity in tenors.items():
        if tenor not in curve:
            continue
        series = curve[tenor].dropna()
        if series.empty:
            continue
        change = (series.iloc[-1] - series.iloc[-2]) * 100 if len(series) > 1 else np.nan
        rows.append({"Tenor": tenor, "Maturity (years)": maturity,
                     "Yield (%)": float(series.iloc[-1]), "1D Change (bps)": change,
                     "Observation Date": series.index[-1]})
    if not rows:
        raise ValueError("No usable tenor columns were found.")
    return pd.DataFrame(rows).sort_values("Maturity (years)").reset_index(drop=True)


def curve_spreads(snapshot: pd.DataFrame) -> dict[str, float]:
    values = dict(zip(snapshot["Tenor"], snapshot["Yield (%)"]))
    pairs = {"10Y–2Y": ("10Y", "2Y"), "10Y–3M": ("10Y", "3M"),
             "30Y–5Y": ("30Y", "5Y"), "10Y–3M (recession monitor)": ("10Y", "3M")}
    return {label: float((values[a] - values[b]) * 100)
            for label, (a, b) in pairs.items() if a in values and b in values}


def curve_spread_history(curve: pd.DataFrame) -> pd.DataFrame:
    """Calculate historical par-yield slope spreads in bps without forward-filling gaps."""
    if not isinstance(curve, pd.DataFrame) or curve.empty:
        raise ValueError("Yield curve history is empty.")
    data = normalize_curve(curve)
    pairs = {
        "10Y–2Y (bps)": ("10Y", "2Y"),
        "10Y–3M (bps)": ("10Y", "3M"),
        "30Y–5Y (bps)": ("30Y", "5Y"),
        "2Y–3M (bps)": ("2Y", "3M"),
    }
    result = pd.DataFrame(index=data.index)
    for label, (long_tenor, short_tenor) in pairs.items():
        if long_tenor in data.columns and short_tenor in data.columns:
            result[label] = (data[long_tenor] - data[short_tenor]) * 100.0
    if result.empty:
        raise ValueError("At least one supported tenor pair is required to calculate curve spreads.")
    result.index.name = "Date"
    return result



def curve_shape_history(curve: pd.DataFrame, inversion_threshold_bps: float = -25.0,
                        steep_threshold_bps: float = 25.0) -> pd.DataFrame:
    """Track 2s10s slope, 2s10s30s butterfly and transparent curve-regime transitions."""
    if not np.isfinite(inversion_threshold_bps) or not np.isfinite(steep_threshold_bps):
        raise ValueError("Curve regime thresholds must be finite.")
    if inversion_threshold_bps >= steep_threshold_bps:
        raise ValueError("Inversion threshold must be below steepening threshold.")
    data = normalize_curve(curve)
    required = {"2Y", "10Y", "30Y"}
    if not required.issubset(data.columns):
        raise ValueError("Curve-shape history requires 2Y, 10Y and 30Y tenor columns.")
    result = pd.DataFrame(index=data.index)
    result["10Y–2Y slope (bps)"] = (data["10Y"] - data["2Y"]) * 100.0
    result["2s10s30s butterfly (bps)"] = (
        2.0 * data["10Y"] - data["2Y"] - data["30Y"]
    ) * 100.0
    slope = result["10Y–2Y slope (bps)"]
    result["Curve regime"] = np.select(
        [slope.le(inversion_threshold_bps), slope.ge(steep_threshold_bps)],
        ["Inverted", "Steep"], default="Flat",
    )
    result.loc[slope.isna(), "Curve regime"] = "Unavailable"
    result["Regime transition"] = (
        result["Curve regime"].ne(result["Curve regime"].shift())
        & result["Curve regime"].ne("Unavailable")
        & result["Curve regime"].shift().notna()
        & result["Curve regime"].shift().ne("Unavailable")
    )
    result.index.name = "Date"
    return result

def curve_pca_factors(curve: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract descriptive level/slope/curvature factors from complete par-yield observations.

    PCA is fitted to centered tenor yields (percentage-point units). Component signs
    are mathematically arbitrary; loadings are returned explicitly for interpretation.
    """
    if not isinstance(curve, pd.DataFrame) or curve.empty:
        raise ValueError("Yield curve history is empty.")
    try:
        data = normalize_curve(curve)
    except ValueError as exc:
        # An all-missing but structurally valid tenor matrix has no complete dated rows.
        if isinstance(curve, pd.DataFrame) and not curve.empty:
            numeric = curve.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            if numeric.isna().all().all():
                raise ValueError("At least three complete dated curve observations are required for curve PCA.") from exc
        raise
    maturities = {}
    for tenor in data.columns:
        token = str(tenor).strip().upper()
        try:
            if token.endswith("M"):
                maturity = float(token[:-1]) / 12.0
            elif token.endswith("Y"):
                maturity = float(token[:-1])
            else:
                continue
        except (TypeError, ValueError):
            continue
        if np.isfinite(maturity) and maturity > 0:
            maturities[tenor] = maturity
    if len(maturities) < 3:
        raise ValueError("At least three numeric maturity tenors are required for curve PCA.")
    selected = data[list(maturities)].dropna(axis=0, how="any")
    if len(selected) < 3:
        raise ValueError("At least three complete dated curve observations are required for curve PCA.")
    if selected.columns.duplicated().any():
        raise ValueError("Curve PCA tenor columns must be unique.")
    values = selected.to_numpy(dtype=float)
    centered = values - values.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    total = float(eigenvalues.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Curve history has no cross-date yield variation for PCA.")
    count = min(3, len(maturities))
    loadings = eigenvectors[:, :count].copy()
    # Fix a deterministic orientation for reproducible reports; signs remain conventions.
    for component in range(count):
        anchor = int(np.argmax(np.abs(loadings[:, component])))
        if loadings[anchor, component] < 0:
            loadings[:, component] *= -1.0
    scores = centered @ loadings
    names = [f"PC{i + 1}" for i in range(count)]
    factor_history = pd.DataFrame(scores, index=selected.index, columns=names)
    factor_history.index.name = "Date"
    loading_table = pd.DataFrame({
        "Tenor": list(maturities),
        "Maturity (years)": list(maturities.values()),
        **{name: loadings[:, i] for i, name in enumerate(names)},
    })
    loading_table = loading_table.sort_values("Maturity (years)").reset_index(drop=True)
    explained = eigenvalues[:count] / total * 100.0
    loading_table.attrs["explained_variance_pct"] = {
        name: float(explained[i]) for i, name in enumerate(names)
    }
    return factor_history, loading_table


def classify_curve_regime(snapshot: pd.DataFrame) -> dict[str, object]:
    """Classify the observed 10Y–2Y par-yield slope and calculate 2s10s30s curvature."""
    values = dict(zip(snapshot["Tenor"], snapshot["Yield (%)"]))
    slope = (float(values["10Y"]) - float(values["2Y"])) * 100.0 if {"10Y", "2Y"} <= values.keys() else np.nan
    if not np.isfinite(slope):
        regime = "Insufficient tenor coverage"
    elif slope <= -25.0:
        regime = "Inverted"
    elif slope >= 25.0:
        regime = "Steep"
    else:
        regime = "Flat"
    butterfly = (2.0 * float(values["10Y"]) - float(values["2Y"]) - float(values["30Y"])) * 100.0 if {"2Y", "10Y", "30Y"} <= values.keys() else np.nan
    return {"regime": regime, "10y_2y_bps": float(slope), "2s10s30s_butterfly_bps": float(butterfly)}


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_us_treasury_curve() -> tuple[pd.DataFrame, dict[str, str]]:
    """Fetch daily constant-maturity Treasury par yields from the FRED public graph CSV."""
    series_data: dict[str, pd.Series] = {}
    errors: dict[str, str] = {}
    for tenor, (series_id, _maturity) in FRED_SERIES.items():
        try:
            raw = pd.read_csv(FRED_URL.format(series=series_id))
            if raw.shape[1] < 2:
                raise ValueError("Unexpected FRED CSV schema")
            date_col, value_col = raw.columns[:2]
            values = pd.to_numeric(raw[value_col].replace(".", np.nan), errors="coerce")
            dates = pd.to_datetime(raw[date_col], errors="coerce")
            series_data[tenor] = pd.Series(values.to_numpy(), index=dates, name=tenor).dropna()
        except Exception as exc:
            errors[tenor] = f"{type(exc).__name__}: {exc}"
    if not series_data:
        return pd.DataFrame(), errors
    return pd.concat(series_data.values(), axis=1).sort_index(), errors


def parse_global_curve_csv(upload) -> pd.DataFrame:
    """Parse user-supplied country curves: Date, Country, Tenor, Yield (%)."""
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Unable to read CSV: {exc}") from exc
    required = {"Date", "Country", "Tenor", "Yield (%)"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Yield (%)"] = pd.to_numeric(frame["Yield (%)"], errors="coerce")
    frame["Country"] = frame["Country"].astype(str).str.strip()
    frame["Tenor"] = frame["Tenor"].astype(str).str.strip().str.upper()
    frame = frame.dropna(subset=["Date", "Yield (%)"])
    frame = frame[(frame["Country"] != "") & (frame["Tenor"] != "")]
    if frame.empty:
        raise ValueError("CSV has no valid country yield observations.")
    if (frame["Yield (%)"] < -5).any() or (frame["Yield (%)"] > 100).any():
        raise ValueError("Yield (%) values must be percentage points, not decimals.")
    return frame.sort_values(["Country", "Date", "Tenor"])


def _render_curve(curve: pd.DataFrame, title: str) -> None:
    snapshot = curve_snapshot(curve)
    c1, c2, c3, c4 = st.columns(4)
    values = {row["Tenor"]: row["Yield (%)"] for _, row in snapshot.iterrows()}
    for col, (label, tenor) in zip((c1, c2, c3, c4),
                                   (("2Y", "2Y"), ("10Y", "10Y"), ("30Y", "30Y"), ("3M", "3M"))):
        with col:
            value = values.get(tenor)
            st.metric(label, f"{value:.3f}%" if value is not None else "—")
    regime = classify_curve_regime(snapshot)
    st.metric("10Y–2Y CURVE REGIME", regime["regime"],
              f'{regime["10y_2y_bps"]:+.1f} bps' if np.isfinite(regime["10y_2y_bps"]) else None)
    if np.isfinite(regime["2s10s30s_butterfly_bps"]):
        st.metric("2s10s30s CURVATURE / BUTTERFLY", f'{regime["2s10s30s_butterfly_bps"]:+.1f} bps')
    spreads = curve_spreads(snapshot)
    if spreads:
        st.subheader("Curve spreads · basis points")
        cols = st.columns(min(4, len(spreads)))
        for col, (label, value) in zip(cols, spreads.items()):
            with col:
                st.metric(label, f"{value:+.1f} bps", delta_color="inverse")
    st.subheader("Latest yield curve")
    fig = px.line(snapshot, x="Maturity (years)", y="Yield (%)", markers=True, title=title,
                  hover_data=["Tenor", "1D Change (bps)", "Observation Date"])
    fig.update_layout(template="plotly_dark", height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Historical yield curves")
    history = curve.copy()
    history.index.name = "Date"
    selected = st.multiselect("Tenors to chart", list(history.columns),
                              default=[x for x in ("3M", "2Y", "5Y", "10Y", "30Y") if x in history.columns])
    if selected:
        hist_long = history[selected].reset_index().melt(id_vars="Date", var_name="Tenor", value_name="Yield (%)")
        fig = px.line(hist_long, x="Date", y="Yield (%)", color="Tenor")
        fig.update_layout(template="plotly_dark", height=420)
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Historical curve slope & inversion monitor")
    spread_history = curve_spread_history(curve)
    selected_spreads = st.multiselect("Curve spreads to monitor", list(spread_history.columns),
                                      default=[name for name in ("10Y–2Y (bps)", "10Y–3M (bps)") if name in spread_history.columns],
                                      key=f"rates_spreads_{title}")
    if selected_spreads:
        spread_long = spread_history[selected_spreads].reset_index().melt(id_vars="Date", var_name="Spread", value_name="Basis points")
        spread_fig = px.line(spread_long, x="Date", y="Basis points", color="Spread", title="Historical sovereign curve spreads")
        spread_fig.add_hline(y=0, line_dash="dash")
        spread_fig.update_layout(template="plotly_dark", height=380)
        st.plotly_chart(spread_fig, use_container_width=True)
    st.download_button("EXPORT HISTORICAL CURVE SPREADS CSV", spread_history.reset_index().to_csv(index=False).encode("utf-8"),
                       "ulil_historical_curve_spreads.csv", "text/csv")

    st.subheader("Historical curve shape & regime transitions")
    try:
        shape_history = curve_shape_history(curve)
        shape_col, regime_col = st.columns([2, 1])
        with shape_col:
            shape_long = shape_history[["10Y–2Y slope (bps)", "2s10s30s butterfly (bps)"]].reset_index().melt(
                id_vars="Date", var_name="Curve measure", value_name="Basis points")
            shape_fig = px.line(shape_long, x="Date", y="Basis points", color="Curve measure",
                                title="Historical slope and butterfly")
            shape_fig.add_hline(y=0, line_dash="dash")
            shape_fig.update_layout(template="plotly_dark", height=360)
            st.plotly_chart(shape_fig, use_container_width=True)
        with regime_col:
            transitions = shape_history.loc[shape_history["Regime transition"]].copy()
            st.metric("Current curve regime", str(shape_history["Curve regime"].iloc[-1]))
            st.metric("Regime transitions", int(shape_history["Regime transition"].sum()))
            st.dataframe(transitions.reset_index()[["Date", "Curve regime"]].tail(12),
                         use_container_width=True, hide_index=True)
        st.download_button("EXPORT CURVE SHAPE & REGIME HISTORY CSV",
                           shape_history.reset_index().to_csv(index=False).encode("utf-8"),
                           "ulil_curve_shape_regime_history.csv", "text/csv")
    except ValueError as exc:
        st.info(f"Curve-shape history unavailable: {exc}")

    st.subheader("Yield-curve PCA · level / slope / curvature diagnostics")
    try:
        factor_history, factor_loadings = curve_pca_factors(curve)
        explained = factor_loadings.attrs.get("explained_variance_pct", {})
        metrics = st.columns(len(explained))
        for col, (factor, share) in zip(metrics, explained.items()):
            with col:
                st.metric(f"{factor} variance explained", f"{share:.1f}%")
        st.caption("PCA uses centered complete-case par-yield observations. Component signs are orientation conventions, not directional forecasts.")
        load_col, score_col = st.columns([1, 1])
        with load_col:
            st.markdown("**Tenor loadings**")
            st.dataframe(factor_loadings, use_container_width=True, hide_index=True)
        with score_col:
            st.markdown("**Historical factor scores**")
            score_long = factor_history.reset_index().melt(id_vars="Date", var_name="Factor", value_name="Score (percentage points)")
            factor_fig = px.line(score_long, x="Date", y="Score (percentage points)", color="Factor", title="Yield curve principal components")
            factor_fig.update_layout(template="plotly_dark", height=360)
            st.plotly_chart(factor_fig, use_container_width=True)
        st.download_button("EXPORT CURVE PCA FACTORS CSV", factor_history.reset_index().to_csv(index=False).encode("utf-8"),
                           "ulil_yield_curve_pca_factors.csv", "text/csv")
        st.download_button("EXPORT CURVE PCA LOADINGS CSV", factor_loadings.to_csv(index=False).encode("utf-8"),
                           "ulil_yield_curve_pca_loadings.csv", "text/csv")
    except ValueError as exc:
        st.info(f"Curve PCA unavailable: {exc}")
    st.subheader("Tenor monitor")
    st.dataframe(snapshot, use_container_width=True, hide_index=True)
    st.download_button("EXPORT CURVE SNAPSHOT CSV", snapshot.to_csv(index=False).encode("utf-8"),
                       "ulil_sovereign_yield_curve_snapshot.csv", "text/csv")


def global_rates_page() -> None:
    st.title("GLOBAL RATES & SOVEREIGN YIELD CURVE MONITOR")
    st.caption("US Treasury constant-maturity par yields from FRED; add other sovereign curves using the documented CSV schema. Indicative research data, not executable bond prices.")
    tabs = st.tabs(["US Treasury Curve", "Cross-Country Curves", "Methodology & Data"])
    with tabs[0]:
        if st.button("REFRESH FRED DATA", key="rates_refresh"):
            fetch_us_treasury_curve.clear()
        with st.spinner("Loading daily Treasury curve from FRED..."):
            curve, errors = fetch_us_treasury_curve()
        if curve.empty:
            st.error("FRED Treasury data could not be loaded. Check network availability and retry.")
            if errors:
                st.json(errors)
        else:
            _render_curve(curve, "US Treasury constant-maturity par yield curve")
            if errors:
                with st.expander(f"Partial source errors ({len(errors)})"):
                    st.json(errors)
            st.caption(f"Source: Federal Reserve Bank of St. Louis FRED · Latest observation: {curve.dropna(how='all').index.max().date()} · Daily frequency.")
    with tabs[1]:
        st.markdown("Upload a CSV with columns: `Date, Country, Tenor, Yield (%)`. Use percentage points, e.g. 4.25 for 4.25%.")
        upload = st.file_uploader("Cross-country sovereign yield data CSV", type=["csv"], key="global_rates_csv")
        if upload is not None:
            try:
                frame = parse_global_curve_csv(upload)
                countries = sorted(frame["Country"].unique())
                country = st.selectbox("Country", countries)
                selected = frame[frame["Country"] == country]
                wide = selected.pivot_table(index="Date", columns="Tenor", values="Yield (%)", aggfunc="last").sort_index()
                tenor_order = sorted(wide.columns, key=lambda x: float(x[:-1]) if x[:-1].replace(".", "", 1).isdigit() else 999)
                wide = wide[tenor_order]
                _render_curve(wide, f"{country} sovereign yield curve")
                st.download_button("EXPORT COUNTRY CURVE CSV", selected.to_csv(index=False).encode("utf-8"),
                                   f"{country.lower().replace(' ', '_')}_yield_curve.csv", "text/csv")
            except ValueError as exc:
                st.error(str(exc))
        else:
            st.info("Cross-country market data is not fabricated or inferred. Upload an attributed official/market CSV to compare another sovereign curve.")
    with tabs[2]:
        st.markdown("""
**Data and conventions**
- US series: FRED daily Treasury constant-maturity par yields (DGS series).
- The curves are par-yield observations, not zero-coupon spot curves or executable dealer quotes.
- Cross-country inputs are user-supplied and must include Date, Country, Tenor and Yield (%).
- Spreads are simple yield differences in basis points; positive means the longer tenor yield is higher.
- Missing observations are not forward-filled for tenor snapshot changes.
- This module does not provide bond pricing, swap curves, OIS discounting, futures-implied rates, CDS spreads or trade execution.
        """)

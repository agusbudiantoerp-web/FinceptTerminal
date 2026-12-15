from __future__ import annotations

from io import BytesIO
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

FRED_CREDIT = {
    "Moody's Baa – 10Y Treasury": "BAA10Y",
    "Moody's Aaa – 10Y Treasury": "AAA10Y",
    "US High Yield OAS": "BAMLH0A0HYM2",
    "US BBB Corporate OAS": "BAMLC0A4CBBB",
    "US Investment Grade OAS": "BAMLC0A0CM",
}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def parse_credit_history(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Credit-spread history is empty.")
    out = frame.copy()
    if out.columns.duplicated().any():
        raise ValueError("Credit-spread history contains duplicate columns.")
    if "DATE" in out.columns:
        out["DATE"] = pd.to_datetime(out["DATE"], errors="coerce")
        out = out.set_index("DATE")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out.loc[~out.index.isna()].sort_index()
    if out.index.has_duplicates:
        raise ValueError("Credit-spread history contains duplicate observation dates.")
    for col in out.columns:
        if out[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Credit-spread series {col!r} contains boolean observations.")
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    if out.empty:
        raise ValueError("No valid credit spread observations.")
    return out


def credit_spread_snapshot(history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in history.columns:
        values = history[name].dropna()
        if values.empty:
            continue
        latest = float(values.iloc[-1])
        previous = float(values.iloc[-2]) if len(values) > 1 else np.nan
        rows.append({"Spread": name, "Latest (%)": latest,
                     "1D Change (bps)": (latest - previous) * 100 if pd.notna(previous) else np.nan,
                     "Observation Date": values.index[-1]})
    if not rows:
        raise ValueError("No usable spread series.")
    return pd.DataFrame(rows).sort_values("Latest (%)", ascending=False)




def credit_spread_risk_diagnostics(history: pd.DataFrame, lookback: int = 252) -> pd.DataFrame:
    """Summarize current spread percentile, changes and realized spread volatility.

    Percentiles use each series' available observations in the trailing lookback;
    no missing observations are filled or synchronized across providers.
    """
    if isinstance(lookback, bool) or not isinstance(lookback, (int, np.integer)) or lookback < 20:
        raise ValueError("Lookback must be an integer of at least 20 observations.")
    clean = parse_credit_history(history)
    rows = []
    for name in clean.columns:
        values = clean[name].dropna().astype(float)
        if values.empty:
            continue
        trailing = values.tail(int(lookback))
        latest = float(trailing.iloc[-1])
        changes = values.diff().dropna() * 100.0
        row = {
            "Spread": name,
            "Latest (%)": latest,
            "Trailing Percentile (%)": float((trailing <= latest).mean() * 100.0),
            "Trailing Min (%)": float(trailing.min()),
            "Trailing Max (%)": float(trailing.max()),
            "Observations": int(len(trailing)),
            "Daily Change Volatility (bps)": (
                float(changes.tail(int(lookback) - 1).std(ddof=1) * np.sqrt(252.0))
                if len(changes.tail(int(lookback) - 1)) >= 2 else np.nan
            ),
            "21-Obs Change (bps)": (
                float((values.iloc[-1] - values.iloc[-22]) * 100.0) if len(values) >= 22 else np.nan
            ),
            "63-Obs Change (bps)": (
                float((values.iloc[-1] - values.iloc[-64]) * 100.0) if len(values) >= 64 else np.nan
            ),
            "252-Obs Change (bps)": (
                float((values.iloc[-1] - values.iloc[-253]) * 100.0) if len(values) >= 253 else np.nan
            ),
        }
        rows.append(row)
    if not rows:
        raise ValueError("No usable credit-spread series for risk diagnostics.")
    return pd.DataFrame(rows).sort_values(
        "Trailing Percentile (%)", ascending=False
    ).reset_index(drop=True)

def credit_history_long_frame(history: pd.DataFrame) -> pd.DataFrame:
    """Convert date-indexed credit history to a stable Date/Spread/value long table."""
    clean = parse_credit_history(history)
    wide = clean.copy()
    wide.index = pd.DatetimeIndex(wide.index, name="Date")
    long = wide.reset_index().melt(
        id_vars=["Date"], var_name="Spread", value_name="Spread (%)"
    )
    long["Spread (%)"] = pd.to_numeric(long["Spread (%)"], errors="coerce")
    long = long.dropna(subset=["Date", "Spread (%)"])
    if long.empty:
        raise ValueError("No valid observations are available for the credit spread chart.")
    return long.sort_values(["Date", "Spread"]).reset_index(drop=True)


def parse_sovereign_yields(upload) -> pd.DataFrame:
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Cannot read sovereign yield CSV: {exc}") from exc
    required = {"Date", "Country", "Tenor", "Yield (%)"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if frame["Yield (%)"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Yield (%) must contain numeric percentage values, not booleans.")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Yield (%)"] = pd.to_numeric(frame["Yield (%)"], errors="coerce")
    frame["Country"] = frame["Country"].astype(str).str.strip()
    frame["Tenor"] = frame["Tenor"].astype(str).str.strip().str.upper()
    frame = frame.dropna(subset=["Date", "Yield (%)"])
    frame = frame[(frame["Country"] != "") & (frame["Tenor"] != "")]
    if frame.empty:
        raise ValueError("No valid sovereign yield observations.")
    if (frame["Yield (%)"] < -5).any() or (frame["Yield (%)"] > 100).any():
        raise ValueError("Yield (%) must use percentage points, e.g. 6.25.")
    if frame.duplicated(["Date", "Country", "Tenor"]).any():
        raise ValueError("Sovereign yield data contains duplicate Date/Country/Tenor observations.")
    return frame.sort_values(["Date", "Country", "Tenor"])


def sovereign_spread_history(frame: pd.DataFrame, benchmark: str, tenor: str) -> pd.DataFrame:
    """Build exact-date sovereign yield spreads in bps; never forward-fill stale quotes."""
    required = {"Date", "Country", "Tenor", "Yield (%)"}
    missing = required.difference(frame.columns) if isinstance(frame, pd.DataFrame) else required
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    selected = frame.loc[frame["Tenor"].astype(str).str.upper() == tenor.upper(),
                         ["Date", "Country", "Yield (%)"]].copy()
    if selected.empty:
        raise ValueError(f"No observations for tenor {tenor}.")
    selected["Date"] = pd.to_datetime(selected["Date"], errors="coerce")
    selected["Yield (%)"] = pd.to_numeric(selected["Yield (%)"], errors="coerce")
    selected = selected.dropna(subset=["Date", "Country", "Yield (%)"])
    if selected.duplicated(["Date", "Country"]).any():
        raise ValueError("Sovereign yield data contains duplicate Date/Country observations.")
    wide = selected.pivot(index="Date", columns="Country", values="Yield (%)").sort_index()
    if benchmark not in wide.columns:
        raise ValueError(f"Benchmark country {benchmark} has no observation at {tenor}.")
    benchmark_yield = wide[benchmark]
    spreads = wide.subtract(benchmark_yield, axis=0).mul(100.0)
    # Keep every benchmark observation date, including dates where peer quotes are absent.
    spreads = spreads.drop(columns=[benchmark]).reindex(benchmark_yield.index)
    if spreads.empty or len(spreads.columns) == 0:
        raise ValueError("No peer sovereign yield series are available for comparison.")
    spreads.index.name = "Date"
    spreads.columns.name = "Country"
    return spreads


def sovereign_spread_matrix(frame: pd.DataFrame, benchmark: str, tenor: str) -> pd.DataFrame:
    """Latest per-country spread using each country's latest date shared with benchmark."""
    history = sovereign_spread_history(frame, benchmark, tenor)
    rows = []
    benchmark_rows = frame.loc[
        (frame["Country"] == benchmark) &
        (frame["Tenor"].astype(str).str.upper() == tenor.upper())
    ]
    for country in history.columns:
        observations = history[country].dropna()
        if observations.empty:
            continue
        date = observations.index[-1]
        country_yield = frame.loc[
            (frame["Country"] == country) &
            (frame["Tenor"].astype(str).str.upper() == tenor.upper()) &
            (pd.to_datetime(frame["Date"], errors="coerce") == date),
            "Yield (%)"
        ]
        benchmark_yield = benchmark_rows.loc[
            pd.to_datetime(benchmark_rows["Date"], errors="coerce") == date, "Yield (%)"
        ]
        rows.append({
            "Date": date, "Country": country, "Tenor": tenor.upper(),
            "Yield (%)": float(country_yield.iloc[-1]),
            "Benchmark": benchmark,
            "Benchmark Yield (%)": float(benchmark_yield.iloc[-1]),
            "Spread (bps)": float(observations.iloc[-1]),
        })
    if benchmark_rows.empty:
        raise ValueError(f"Benchmark country {benchmark} has no observation at {tenor}.")
    benchmark_date = pd.to_datetime(benchmark_rows["Date"], errors="coerce").max()
    rows.append({
        "Date": benchmark_date, "Country": benchmark, "Tenor": tenor.upper(),
        "Yield (%)": float(benchmark_rows.loc[pd.to_datetime(benchmark_rows["Date"], errors="coerce") == benchmark_date, "Yield (%)"].iloc[-1]),
        "Benchmark": benchmark, "Benchmark Yield (%)": float(benchmark_rows["Yield (%)"].iloc[-1]),
        "Spread (bps)": 0.0,
    })
    if not rows:
        raise ValueError("No same-date sovereign yield comparisons are available.")
    return pd.DataFrame(rows).sort_values("Spread (bps)", ascending=False).reset_index(drop=True)


def parse_sovereign_debt(upload) -> pd.DataFrame:
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Cannot read debt metrics CSV: {exc}") from exc
    required = {"Country", "Year", "Government Debt (% GDP)"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if (frame["Year"].map(lambda value: isinstance(value, (bool, np.bool_))).any()
            or frame["Government Debt (% GDP)"].map(lambda value: isinstance(value, (bool, np.bool_))).any()):
        raise ValueError("Debt year and ratio fields must be numeric values, not booleans.")
    frame["Country"] = frame["Country"].astype(str).str.strip()
    frame["Year"] = pd.to_numeric(frame["Year"], errors="coerce")
    frame["Government Debt (% GDP)"] = pd.to_numeric(frame["Government Debt (% GDP)"], errors="coerce")
    frame = frame.dropna(subset=["Year", "Government Debt (% GDP)"])
    numeric = frame[["Year", "Government Debt (% GDP)"]].to_numpy(dtype=float)
    if (frame.empty or not np.isfinite(numeric).all()
            or (frame["Government Debt (% GDP)"] < 0).any()
            or (frame["Year"] % 1 != 0).any()
            or frame["Country"].eq("").any()):
        raise ValueError("Debt data requires nonblank countries, integer years and finite non-negative debt percentages.")
    if frame.duplicated(["Country", "Year"]).any():
        raise ValueError("Debt data contains duplicate Country/Year observations.")
    return frame.sort_values(["Country", "Year"])


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_credit_spreads() -> tuple[pd.DataFrame, dict[str, str]]:
    series, errors = {}, {}
    for label, series_id in FRED_CREDIT.items():
        try:
            raw = pd.read_csv(FRED_URL.format(series_id))
            date_col, value_col = raw.columns[:2]
            dates = pd.to_datetime(raw[date_col], errors="coerce")
            values = pd.to_numeric(raw[value_col].replace(".", np.nan), errors="coerce")
            item = pd.Series(values.to_numpy(), index=dates, name=label).dropna()
            if item.empty:
                raise ValueError("No observations returned")
            series[label] = item
        except Exception as exc:
            errors[label] = f"{type(exc).__name__}: {exc}"
    return (pd.concat(series.values(), axis=1).sort_index() if series else pd.DataFrame()), errors


def global_bond_market_page() -> None:
    st.title("GLOBAL BOND MARKET INTELLIGENCE")
    st.caption("Credit-spread indicators from FRED plus user-attributed sovereign yield and debt datasets. Not live dealer quotes, ratings or investment recommendations.")
    tabs = st.tabs(["Credit Spread Monitor", "Sovereign Bond Comparables", "Sovereign Debt Monitor", "Data & Methodology"])
    with tabs[0]:
        if st.button("REFRESH CREDIT SPREADS", key="bond_credit_refresh"):
            fetch_credit_spreads.clear()
        with st.spinner("Loading FRED credit-spread series..."):
            history, errors = fetch_credit_spreads()
        if history.empty:
            st.error("Credit-spread series could not be loaded. Check network access.")
            if errors:
                st.json(errors)
        else:
            snap = credit_spread_snapshot(history)
            cols = st.columns(min(4, len(snap)))
            for col, (_, row) in zip(cols, snap.head(4).iterrows()):
                with col:
                    col.metric(row["Spread"], f'{row["Latest (%)"]:.2f}%', f'{row["1D Change (bps)"]:+.1f} bps' if pd.notna(row["1D Change (bps)"]) else None)
            long = credit_history_long_frame(history)
            fig = px.line(long, x="Date", y="Spread (%)", color="Spread", title="US corporate credit spread indicators", template="plotly_dark")
            fig.update_layout(height=430)
            st.plotly_chart(fig, use_container_width=True)

            risk_diag = credit_spread_risk_diagnostics(history)
            st.subheader("Credit spread risk & historical positioning")
            st.caption("Percentiles compare each series with its own trailing observations. Changes use available observations, not calendar-aligned or forward-filled values.")
            st.dataframe(risk_diag, use_container_width=True, hide_index=True)
            st.download_button(
                "EXPORT CREDIT SPREAD RISK DIAGNOSTICS",
                risk_diag.to_csv(index=False).encode("utf-8"),
                "ulil_credit_spread_risk_diagnostics.csv", "text/csv"
            )
            st.dataframe(snap, use_container_width=True, hide_index=True)
            st.download_button("EXPORT CREDIT SPREAD SNAPSHOT", snap.to_csv(index=False).encode(), "ulil_credit_spread_snapshot.csv", "text/csv")
            st.caption("FRED series: Baa/Aaa corporate yield spreads over 10Y Treasury and ICE BofA US corporate OAS series. Some series may be delayed or unavailable.")
        if errors:
            with st.expander(f"Unavailable series ({len(errors)})"):
                st.json(errors)
    with tabs[1]:
        st.markdown("Upload sovereign yields in CSV format: `Date, Country, Tenor, Yield (%)`. Use percentage points (example: 6.25).")
        upload = st.file_uploader("Sovereign bond yield history", type=["csv"], key="bond_sovereign_yields")
        if upload:
            try:
                frame = parse_sovereign_yields(upload)
                countries = sorted(frame["Country"].unique())
                c1, c2 = st.columns(2)
                with c1:
                    benchmark = st.selectbox("Benchmark country", countries, key="bond_benchmark")
                with c2:
                    tenor = st.selectbox("Comparable tenor", sorted(frame["Tenor"].unique()), key="bond_tenor")
                matrix = sovereign_spread_matrix(frame, benchmark, tenor)
                fig = px.bar(matrix, x="Country", y="Spread (bps)", color="Spread (bps)", title=f"{tenor} yield spread vs {benchmark} (matched observation dates)", template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(matrix, use_container_width=True, hide_index=True)
                history = sovereign_spread_history(frame, benchmark, tenor)
                history_long = history.rename_axis("Date").reset_index().melt(
                    id_vars=["Date"], var_name="Country", value_name="Spread (bps)"
                ).dropna(subset=["Spread (bps)"])
                if not history_long.empty:
                    history_fig = px.line(history_long, x="Date", y="Spread (bps)", color="Country",
                                          title=f"Historical {tenor} sovereign spread vs {benchmark}",
                                          template="plotly_dark")
                    history_fig.add_hline(y=0, line_dash="dot", line_color="#9aa7b5")
                    st.plotly_chart(history_fig, use_container_width=True)
                    st.download_button("EXPORT HISTORICAL SOVEREIGN SPREADS",
                        history.rename_axis("Date").reset_index().to_csv(index=False).encode(),
                        "ulil_historical_sovereign_spreads.csv", "text/csv")
                st.download_button("EXPORT SOVEREIGN SPREAD MATRIX", matrix.to_csv(index=False).encode(), "ulil_sovereign_spread_matrix.csv", "text/csv")
            except ValueError as exc:
                st.error(str(exc))
        else:
            st.info("No cross-country sovereign yields are fabricated. Upload a dataset with a documented source and matched tenors.")
    with tabs[2]:
        st.markdown("Upload a debt dataset with columns: `Country, Year, Government Debt (% GDP)`. Add source and vintage in the filename or accompanying documentation.")
        debt_upload = st.file_uploader("Sovereign debt-to-GDP dataset", type=["csv"], key="bond_debt_metrics")
        if debt_upload:
            try:
                debt = parse_sovereign_debt(debt_upload)
                fig = px.line(debt, x="Year", y="Government Debt (% GDP)", color="Country", markers=True, title="Government debt-to-GDP comparison", template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
                latest = debt.sort_values("Year").groupby("Country", as_index=False).tail(1).sort_values("Government Debt (% GDP)", ascending=False)
                st.dataframe(latest, use_container_width=True, hide_index=True)
                st.download_button("EXPORT DEBT METRICS", latest.to_csv(index=False).encode(), "ulil_sovereign_debt_metrics.csv", "text/csv")
            except ValueError as exc:
                st.error(str(exc))
        else:
            st.info("Upload official fiscal statistics or a sourced international database extract to compare debt levels and history.")
    with tabs[3]:
        st.markdown("""
**Source and methodology**
- Credit spreads: Federal Reserve Bank of St. Louis FRED public graph CSV series.
- Sovereign yield comparisons: user-provided observations; spreads are calculated only on exact shared observation dates, with no forward-fill. The latest matrix uses each country's latest date shared with the benchmark; historical spread charts retain missing dates.
- Sovereign debt: user-provided Government Debt (% GDP) observations with country and year.
- Spreads are arithmetic yield differences in basis points; positive values indicate the issuer yield is above the selected benchmark.
- No sovereign credit ratings, default probabilities, live bond quotes, liquidity estimates, CDS execution or order routing are supplied.
        """)

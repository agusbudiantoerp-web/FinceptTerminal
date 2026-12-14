from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


def normalize_earnings_frame(symbol: str, frame: pd.DataFrame | None) -> pd.DataFrame:
    columns = ["Date", "Symbol", "EPS estimate", "Reported EPS", "EPS surprise %", "Status"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    source = frame.copy()
    if isinstance(source.index, pd.MultiIndex):
        source.index = source.index.get_level_values(0)
    dates = pd.to_datetime(source.index, errors="coerce", utc=True)
    source = source.loc[~dates.isna()].copy()
    dates = dates[~dates.isna()].tz_convert(None).normalize()
    rows = []
    for position, (_, row) in enumerate(source.iterrows()):
        estimate = pd.to_numeric(pd.Series([row.get("EPS Estimate", np.nan)]), errors="coerce").iloc[0]
        reported = pd.to_numeric(pd.Series([row.get("Reported EPS", np.nan)]), errors="coerce").iloc[0]
        surprise = pd.to_numeric(pd.Series([row.get("Surprise(%)", np.nan)]), errors="coerce").iloc[0]
        if pd.isna(surprise) and pd.notna(estimate) and estimate != 0 and pd.notna(reported):
            surprise = (reported / estimate - 1) * 100
        status = "Reported" if pd.notna(reported) else "Estimate / scheduled"
        rows.append({
            "Date": dates[position], "Symbol": symbol.strip().upper(),
            "EPS estimate": float(estimate) if pd.notna(estimate) else np.nan,
            "Reported EPS": float(reported) if pd.notna(reported) else np.nan,
            "EPS surprise %": float(surprise) if pd.notna(surprise) else np.nan,
            "Status": status,
        })
    return pd.DataFrame(rows, columns=columns).drop_duplicates(
        subset=["Date", "Symbol"], keep="last"
    ).sort_values(["Date", "Symbol"]).reset_index(drop=True)


def build_earnings_event_study(
    earnings: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark_symbol: str,
    estimation_window: int = 120,
    estimation_gap: int = 20,
    event_window: int = 5,
    min_estimation_obs: int = 60,
) -> pd.DataFrame:
    """Market-model event study using user-supplied adjusted closing prices."""
    required_events = {"Date", "Symbol", "Status"}
    required_prices = {"Date", "Symbol", "Close"}
    if not isinstance(earnings, pd.DataFrame) or not required_events.issubset(earnings.columns):
        raise ValueError("Earnings data must include Date, Symbol and Status.")
    if not isinstance(prices, pd.DataFrame) or not required_prices.issubset(prices.columns):
        raise ValueError("Price data must include Date, Symbol and Close.")
    if isinstance(estimation_window, bool) or not isinstance(estimation_window, int) or not 60 <= estimation_window <= 500:
        raise ValueError("Estimation window must be an integer from 60 to 500 sessions.")
    if isinstance(estimation_gap, bool) or not isinstance(estimation_gap, int) or not 5 <= estimation_gap <= 60:
        raise ValueError("Estimation gap must be an integer from 5 to 60 sessions.")
    if isinstance(event_window, bool) or not isinstance(event_window, int) or not 1 <= event_window <= 20:
        raise ValueError("Event window must be an integer from 1 to 20 sessions.")
    if isinstance(min_estimation_obs, bool) or not isinstance(min_estimation_obs, int) or not 30 <= min_estimation_obs <= estimation_window:
        raise ValueError("Minimum estimation observations must be between 30 and the estimation window.")
    benchmark = str(benchmark_symbol or "").strip().upper()
    if not benchmark:
        raise ValueError("A benchmark symbol is required.")
    px = prices.loc[:, ["Date", "Symbol", "Close"]].copy()
    px["Date"] = pd.to_datetime(px["Date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    px["Symbol"] = px["Symbol"].astype(str).str.strip().str.upper()
    px["Close"] = pd.to_numeric(px["Close"], errors="coerce")
    if px["Date"].isna().any() or px["Symbol"].eq("").any():
        raise ValueError("Price dates and symbols must be valid.")
    close_values = px["Close"].to_numpy(dtype=float)
    if not np.isfinite(close_values).all() or (close_values <= 0).any():
        raise ValueError("Adjusted closing prices must be finite and positive.")
    if px.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Price data contains duplicate Date/Symbol observations.")
    wide = px.pivot(index="Date", columns="Symbol", values="Close").sort_index()
    if benchmark not in wide.columns:
        raise ValueError(f"Benchmark {benchmark} is missing from uploaded prices.")
    returns = wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = returns[benchmark]
    event_frame = earnings.loc[earnings["Status"].astype(str).str.casefold().eq("reported")].copy()
    event_frame["Date"] = pd.to_datetime(event_frame["Date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    event_frame["Symbol"] = event_frame["Symbol"].astype(str).str.strip().str.upper()
    event_frame = event_frame.dropna(subset=["Date"])
    rows = []
    for event in event_frame.itertuples(index=False):
        symbol = str(event.Symbol)
        if symbol == benchmark or symbol not in returns.columns:
            continue
        common = pd.concat([returns[symbol].rename("asset"), market.rename("market")], axis=1).dropna()
        if common.empty:
            continue
        event_positions = np.flatnonzero(common.index >= event.Date)
        if not len(event_positions):
            continue
        event_pos = int(event_positions[0])
        estimation_end = event_pos - estimation_gap
        estimation_start = estimation_end - estimation_window
        event_start = event_pos - event_window
        event_end = event_pos + event_window
        if estimation_start < 0 or event_end >= len(common):
            continue
        estimation = common.iloc[estimation_start:estimation_end]
        window = common.iloc[event_start:event_end + 1]
        if len(estimation) < min_estimation_obs or len(window) != 2 * event_window + 1:
            continue
        x = estimation["market"].to_numpy(dtype=float)
        y = estimation["asset"].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(x)), x])
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < 2:
            continue
        residuals = y - design @ coefficients
        residual_std = float(np.std(residuals, ddof=2)) if len(residuals) > 2 else np.nan
        event_design = np.column_stack([np.ones(len(window)), window["market"].to_numpy(dtype=float)])
        abnormal = window["asset"].to_numpy(dtype=float) - event_design @ coefficients
        car = float(np.sum(abnormal))
        car_se = residual_std * np.sqrt(len(abnormal)) if np.isfinite(residual_std) else np.nan
        rows.append({
            "Symbol": symbol, "Earnings date": event.Date, "Event session": common.index[event_pos],
            "Estimation observations": int(len(estimation)), "Market beta": float(coefficients[1]),
            "Daily alpha %": float(coefficients[0] * 100), "Event window": f"[-{event_window}, +{event_window}]",
            "CAR %": car * 100, "CAR t-stat proxy": car / car_se if np.isfinite(car_se) and car_se > 0 else np.nan,
            "Event window observations": int(len(abnormal)),
        })
    columns = ["Symbol", "Earnings date", "Event session", "Estimation observations", "Market beta",
               "Daily alpha %", "Event window", "CAR %", "CAR t-stat proxy", "Event window observations"]
    return pd.DataFrame(rows, columns=columns).sort_values(["Earnings date", "Symbol"]).reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_earnings_history(symbol: str) -> pd.DataFrame:
    return normalize_earnings_frame(symbol, yf.Ticker(symbol).earnings_dates)


def earnings_intelligence_page() -> None:
    st.title("EARNINGS INTELLIGENCE & SURPRISE MONITOR")
    st.caption("Provider-reported earnings dates, EPS estimates and reported EPS. Coverage varies by instrument and may include historical as well as scheduled estimates.")
    raw = st.text_input("Ticker universe", "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AAPL, MSFT, NVDA", key="earnings_symbols")
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:40]
    if st.button("LOAD EARNINGS INTELLIGENCE", type="primary", key="load_earnings_intel"):
        frames, failures = [], []
        progress = st.progress(0.0, text="Retrieving issuer earnings records…")
        for i, symbol in enumerate(symbols):
            try:
                frame = fetch_earnings_history(symbol)
                if not frame.empty:
                    frames.append(frame)
            except Exception as exc:
                failures.append({"Symbol": symbol, "Error": f"{type(exc).__name__}: {exc}"})
            progress.progress((i + 1) / max(1, len(symbols)), text=f"{symbol} · {i + 1}/{len(symbols)}")
        progress.empty()
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["Date", "Symbol", "EPS estimate", "Reported EPS", "EPS surprise %", "Status"])
        st.session_state["ulil_earnings_records"] = combined
        st.session_state["ulil_earnings_failures"] = failures
    records = st.session_state.get("ulil_earnings_records", pd.DataFrame())
    if records.empty:
        st.info("Load a ticker universe to retrieve earnings dates and EPS records.")
    else:
        start = st.date_input("Start date", date.today() - timedelta(days=365), key="earnings_start")
        end = st.date_input("End date", date.today() + timedelta(days=180), key="earnings_end")
        if start > end:
            st.error("Start date must be on or before end date.")
            return
        view = records[(records["Date"].dt.date >= start) & (records["Date"].dt.date <= end)].copy()
        issuers = sorted(view["Symbol"].unique())
        chosen = st.multiselect("Issuers", issuers, default=issuers, key="earnings_filter")
        view = view[view["Symbol"].isin(chosen)]
        reported = view[view["Status"].eq("Reported")]
        c1, c2, c3 = st.columns(3)
        c1.metric("EARNINGS RECORDS", len(view))
        c2.metric("REPORTED EPS", len(reported))
        c3.metric("POSITIVE SURPRISES", int((reported["EPS surprise %"] > 0).sum()))
        st.subheader("Earnings calendar and EPS surprise")
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button("EXPORT EARNINGS INTELLIGENCE CSV", view.to_csv(index=False).encode("utf-8"),
                           "ulil_earnings_intelligence.csv", "text/csv")
        valid = reported.dropna(subset=["EPS surprise %"])
        if not valid.empty:
            fig = px.bar(
                valid, x="Symbol", y="EPS surprise %", color="EPS surprise %",
                title="Reported EPS surprise (%)", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Earnings event study · market-model abnormal return")
        st.caption("Upload adjusted close prices in long format (Date, Symbol, Close), including the benchmark. The event session is the first trading session on or after the reported date. CAR is descriptive, not proof that earnings caused the price move.")
        price_upload = st.file_uploader("Adjusted-close history CSV", type=["csv"], key="earnings_event_prices")
        benchmark_symbol = st.text_input("Benchmark ticker in price file", "^JKSE", key="earnings_event_benchmark").strip().upper()
        event_col1, event_col2, event_col3 = st.columns(3)
        with event_col1:
            estimation_window = st.number_input("Estimation window (sessions)", 60, 500, 120, 10, key="earnings_estimation_window")
        with event_col2:
            event_window = st.number_input("Event window ± sessions", 1, 20, 5, 1, key="earnings_event_window")
        with event_col3:
            estimation_gap = st.number_input("Estimation gap (sessions)", 5, 60, 20, 1, key="earnings_estimation_gap")
        if price_upload is not None:
            try:
                event_prices = pd.read_csv(price_upload)
                if st.button("RUN EARNINGS EVENT STUDY", type="primary", key="run_earnings_event_study"):
                    event_results = build_earnings_event_study(
                        reported, event_prices, benchmark_symbol,
                        int(estimation_window), int(estimation_gap), int(event_window),
                        min(60, int(estimation_window)),
                    )
                    st.session_state["ulil_earnings_event_results"] = event_results
            except (ValueError, TypeError, pd.errors.ParserError) as exc:
                st.error(f"Event-study input error: {exc}")
        event_results = st.session_state.get("ulil_earnings_event_results", pd.DataFrame())
        if not event_results.empty:
            ec = st.columns(3)
            ec[0].metric("EVENTS ANALYZED", len(event_results))
            ec[1].metric("POSITIVE CAR", int((event_results["CAR %"] > 0).sum()))
            ec[2].metric("MEDIAN CAR", f"{event_results['CAR %'].median():+.2f}%")
            st.dataframe(event_results, use_container_width=True, hide_index=True)
            st.download_button("EXPORT EARNINGS EVENT STUDY CSV", event_results.to_csv(index=False).encode("utf-8"), "ulil_earnings_event_study.csv", "text/csv")
    failures = st.session_state.get("ulil_earnings_failures", [])
    if failures:
        with st.expander("Provider retrieval issues"):
            st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)
    st.warning("This is not an exchange-confirmed earnings calendar. Dates and estimates can change; EPS definitions, reporting currency and fiscal periods may differ. Surprise percentages are provider values where available, otherwise calculated from reported EPS and estimate. No consensus or future event is invented.")

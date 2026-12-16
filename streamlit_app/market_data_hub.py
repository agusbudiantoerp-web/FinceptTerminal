from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


DEFAULT_SYMBOLS = "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AAPL, MSFT, NVDA, SPY, QQQ"
MAX_MARKET_DATA_SYMBOLS = 30
ALLOWED_MARKET_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y"}
ALLOWED_MARKET_INTERVALS = {"1d", "1wk", "1mo"}


def validate_market_data_request(symbols, period: str, interval: str) -> tuple[str, ...]:
    """Validate provider request bounds before any outbound Yahoo Finance call."""
    if not isinstance(symbols, (tuple, list)):
        raise ValueError("Symbols must be supplied as a list or tuple.")
    normalized = tuple(dict.fromkeys(str(item).strip().upper() for item in symbols if str(item).strip()))
    if not normalized:
        raise ValueError("Enter at least one ticker.")
    if len(normalized) > MAX_MARKET_DATA_SYMBOLS:
        raise ValueError(f"Yahoo Finance request is limited to {MAX_MARKET_DATA_SYMBOLS} unique tickers.")
    import re
    invalid = [symbol for symbol in normalized if len(symbol) > 32 or not re.fullmatch(r"[A-Z0-9.^=+_-]+", symbol)]
    if invalid:
        raise ValueError("Ticker contains unsupported characters or exceeds 32 characters.")
    if period not in ALLOWED_MARKET_PERIODS:
        raise ValueError("History period is not supported.")
    if interval not in ALLOWED_MARKET_INTERVALS:
        raise ValueError("Bar interval is not supported.")
    return normalized



def normalize_history(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalize provider history into a validated OHLCV frame with explicit source metadata."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Adj Close", "Volume"])
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.columns = [str(column).strip().title() for column in data.columns]
    if len(set(data.columns)) != len(data.columns):
        raise ValueError(f"{symbol}: provider returned duplicate normalized columns.")
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(data.columns):
        raise ValueError(f"{symbol}: provider response lacks required OHLC columns.")
    for column in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["Open", "High", "Low", "Close"])
    positive_ohlc = (data[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
    invalid_ohlc = (
        ~positive_ohlc
        | (data["High"] < data[["Open", "Low", "Close"]].max(axis=1))
        | (data["Low"] > data[["Open", "High", "Close"]].min(axis=1))
    )
    if "Volume" in data:
        invalid_ohlc |= data["Volume"].notna() & (data["Volume"] < 0)
    data = data.loc[~invalid_ohlc].copy()
    if data.empty:
        raise ValueError(f"{symbol}: no valid positive and internally consistent OHLCV rows.")
    data.index = pd.to_datetime(data.index, errors="coerce", utc=True)
    if data.index.isna().any():
        raise ValueError(f"{symbol}: provider returned invalid timestamps.")
    data.index = data.index.tz_convert(None)
    data.index.name = "Date"
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data["Symbol"] = str(symbol).strip().upper()
    columns = ["Symbol", "Open", "High", "Low", "Close"]
    if "Adj Close" in data:
        columns.append("Adj Close")
    if "Volume" in data:
        columns.append("Volume")
    return data[columns].reset_index()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_history(symbols: tuple[str, ...], period: str = "1y", interval: str = "1d") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch normalized market bars and per-symbol provider diagnostics."""
    symbols = validate_market_data_request(symbols, period, interval)
    frames: list[pd.DataFrame] = []
    diagnostics: list[dict] = []
    for symbol in symbols:
        try:
            raw = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False, actions=False)
            normalized = normalize_history(raw, symbol)
            if normalized.empty:
                diagnostics.append({"Symbol": symbol, "Status": "NO DATA", "Rows": 0, "Latest date": None, "Message": "Provider returned no usable bars"})
                continue
            latest = pd.to_datetime(normalized["Date"]).max()
            age_days = max(0, (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - latest.normalize()).days)
            status = "OK" if age_days <= 7 else "STALE"
            diagnostics.append({"Symbol": symbol, "Status": status, "Rows": len(normalized), "Latest date": latest.strftime("%Y-%m-%d"), "Message": "Yahoo Finance · daily history"})
            frames.append(normalized)
        except Exception as exc:
            # Provider exception text may contain request URLs or account details.
            diagnostics.append({"Symbol": symbol, "Status": "ERROR", "Rows": 0, "Latest date": None, "Message": f"{type(exc).__name__}: provider request failed; details redacted"})
    bars = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    )
    return bars, pd.DataFrame(diagnostics)




def summarize_market_data_health(
    bars: pd.DataFrame, diagnostics: pd.DataFrame
) -> dict[str, int | float | str]:
    """Summarize requested-versus-loaded instrument coverage and validated bar quality."""
    diagnostics = diagnostics.copy() if isinstance(diagnostics, pd.DataFrame) else pd.DataFrame()
    bars = bars.copy() if isinstance(bars, pd.DataFrame) else pd.DataFrame()
    requested = int(diagnostics["Symbol"].nunique()) if "Symbol" in diagnostics else 0
    loaded = int(bars["Symbol"].astype(str).str.strip().str.upper().nunique()) if "Symbol" in bars else 0
    # Uploaded CSV diagnostics are aggregate-level (ALL UPLOADED), not per-symbol.
    if "Symbol" in diagnostics and diagnostics["Symbol"].astype(str).str.upper().eq("ALL UPLOADED").any():
        requested = loaded
    statuses = diagnostics.get("Status", pd.Series(dtype=str)).astype(str).str.upper()
    stale = int(statuses.eq("STALE").sum())
    errors = int(statuses.isin(["ERROR", "NO DATA"]).sum())
    coverage = min(100.0, float(loaded / requested * 100.0)) if requested else (100.0 if loaded else 0.0)
    if "Date" in bars and not bars.empty:
        dates = pd.to_datetime(bars["Date"], errors="coerce").dropna()
        date_range = (
            f"{dates.min().strftime('%Y-%m-%d')} → {dates.max().strftime('%Y-%m-%d')}"
            if not dates.empty else "Unavailable"
        )
    else:
        date_range = "Unavailable"
    return {
        "requested_instruments": requested,
        "loaded_instruments": loaded,
        "failed_instruments": errors,
        "stale_instruments": stale,
        "coverage_percent": round(coverage, 2),
        "validated_bars": int(len(bars)),
        "date_range": date_range,
    }


def build_close_matrix(bars: pd.DataFrame) -> pd.DataFrame:
    """Build a date-indexed close matrix without inventing prices for pre-listing dates."""
    if bars is None or bars.empty:
        return pd.DataFrame()
    required = {"Date", "Symbol", "Close"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError("Market bars missing columns: " + ", ".join(sorted(missing)))
    data = bars[["Date", "Symbol", "Close"]].copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Symbol"] = data["Symbol"].astype(str).str.strip().str.upper()
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data = data.dropna(subset=["Date", "Symbol", "Close"])
    data = data[(data["Symbol"] != "") & np.isfinite(data["Close"]) & (data["Close"] > 0)]
    if data.empty:
        return pd.DataFrame()
    return data.pivot_table(index="Date", columns="Symbol", values="Close", aggfunc="last").sort_index()


def normalize_performance(close_matrix: pd.DataFrame) -> pd.DataFrame:
    """Rebase each asset at its own first observed close; never backfill pre-inception prices."""
    if close_matrix is None or close_matrix.empty:
        return pd.DataFrame()
    if not isinstance(close_matrix, pd.DataFrame):
        raise ValueError("Close matrix must be a pandas DataFrame.")
    close = close_matrix.apply(pd.to_numeric, errors="coerce")
    close = close.replace([np.inf, -np.inf], np.nan).where(lambda frame: frame > 0)
    first_valid = close.apply(lambda column: column.dropna().iloc[0] if column.notna().any() else np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        normalized = close.divide(first_valid).multiply(100)
    if np.isinf(normalized.to_numpy(dtype=float)).any():
        raise ValueError("Normalized performance overflowed; check price scales.")
    return normalized


def annualization_for_interval(interval: str) -> int:
    """Return the conventional annual observation count for the selected bar interval."""
    mapping = {"1d": 252, "1wk": 52, "1mo": 12}
    try:
        return mapping[str(interval).strip().lower()]
    except KeyError as exc:
        raise ValueError("Interval must be one of: 1d, 1wk, 1mo.") from exc


def calculate_cross_asset_risk(close_matrix: pd.DataFrame, annualization: int = 252) -> pd.DataFrame:
    """Calculate per-asset risk from observed close-to-close returns, without filling missing bars."""
    if (not isinstance(annualization, (int, np.integer))
            or isinstance(annualization, (bool, np.bool_)) or annualization <= 0):
        raise ValueError("Annualization must be a positive integer.")
    if close_matrix is None or close_matrix.empty:
        return pd.DataFrame(columns=[
            "Symbol", "Observations", "Annualized volatility %", "Maximum drawdown %",
            "Best day %", "Worst day %"
        ])
    close = close_matrix.apply(pd.to_numeric, errors="coerce")
    close = close.replace([np.inf, -np.inf], np.nan).where(lambda frame: frame > 0)
    raw_returns = close.pct_change(fill_method=None)
    if np.isinf(raw_returns.to_numpy(dtype=float)).any():
        raise ValueError("Close-to-close return calculation overflowed; inspect extreme price ratios.")
    returns = raw_returns.replace([np.inf, -np.inf], np.nan)
    rows = []
    for symbol in returns.columns:
        series = returns[symbol].dropna()
        if len(series) < 2:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            wealth = (1.0 + series).cumprod()
        if not np.isfinite(wealth.to_numpy(dtype=float)).all() or (wealth <= 0).any():
            raise ValueError(f"{symbol}: cumulative wealth overflowed; inspect the price history.")
        running_peak = np.maximum.accumulate(np.r_[1.0, wealth.to_numpy()])[1:]
        drawdown = wealth.to_numpy() / running_peak - 1.0
        rows.append({
            "Symbol": str(symbol),
            "Observations": int(len(series)),
            "Annualized volatility %": float(series.std(ddof=1) * np.sqrt(annualization) * 100),
            "Maximum drawdown %": float(drawdown.min() * 100),
            "Best day %": float(series.max() * 100),
            "Worst day %": float(series.min() * 100),
        })
    return pd.DataFrame(rows, columns=[
        "Symbol", "Observations", "Annualized volatility %", "Maximum drawdown %",
        "Best day %", "Worst day %"
    ])

def normalize_uploaded_history(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize user-supplied multi-symbol OHLCV CSV with explicit row-level QA."""
    if frame is None or frame.empty:
        raise ValueError("Uploaded CSV is empty.")
    data = frame.copy()
    data.columns = [str(column).strip().lower().replace(" ", "_") for column in data.columns]
    if len(set(data.columns)) != len(data.columns):
        raise ValueError("CSV has duplicate columns after header normalization.")
    aliases = {"datetime": "date", "timestamp": "date", "ticker": "symbol"}
    data = data.rename(columns={key: value for key, value in aliases.items() if key in data.columns})
    if "symbol" not in data.columns:
        data["symbol"] = "UPLOADED"
    required = {"date", "open", "high", "low", "close", "symbol"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    data["Date"] = pd.to_datetime(data["date"], errors="coerce", utc=True).dt.tz_convert(None)
    data["Symbol"] = data["symbol"].astype("string").str.strip().str.upper()
    data["Symbol"] = data["Symbol"].replace({"": pd.NA, "NAN": pd.NA, "NONE": pd.NA, "<NA>": pd.NA})
    boolean_numeric = pd.Series(False, index=data.index)
    for column in ["open", "high", "low", "close", "adj_close", "volume"]:
        if column in data.columns:
            boolean_numeric |= data[column].map(lambda value: isinstance(value, (bool, np.bool_)))
            data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in ["Open", "High", "Low", "Close"]:
        data[column] = data[column.lower()]
    ohlc = data[["Open", "High", "Low", "Close"]]
    invalid = (
        data["Date"].isna() | data["Symbol"].isna() | data["Symbol"].eq("") |
        boolean_numeric | ohlc.isna().any(axis=1) |
        ~np.isfinite(ohlc.to_numpy(dtype=float)).all(axis=1) |
        (ohlc <= 0).any(axis=1) |
        (data["High"] < data[["Open", "Low", "Close"]].max(axis=1)) |
        (data["Low"] > data[["Open", "High", "Close"]].min(axis=1))
    )
    if "volume" in data.columns:
        volume = data["volume"]
        invalid |= volume.notna() & (
            ~np.isfinite(volume.fillna(0).to_numpy(dtype=float)) | (volume < 0)
        )
    if "adj_close" in data.columns:
        adjusted = data["adj_close"]
        invalid |= adjusted.notna() & (
            ~np.isfinite(adjusted.fillna(0).to_numpy(dtype=float)) | (adjusted <= 0)
        )
    rejected = int(invalid.sum())
    data = data.loc[~invalid].copy()
    if data.empty:
        raise ValueError("No valid OHLCV rows remain after date, price and OHLC checks.")
    data["Volume"] = data["volume"] if "volume" in data.columns else np.nan
    data["Adj Close"] = data["adj_close"] if "adj_close" in data.columns else data["Close"]
    data = data[["Date", "Symbol", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    duplicates = int(data.duplicated(["Date", "Symbol"], keep="last").sum())
    data = data.drop_duplicates(["Date", "Symbol"], keep="last").sort_values(["Date", "Symbol"])
    diagnostics = pd.DataFrame([{
        "Symbol": "ALL UPLOADED",
        "Status": "OK" if rejected == 0 and duplicates == 0 else "PARTIAL",
        "Rows": len(data),
        "Latest date": data["Date"].max().strftime("%Y-%m-%d"),
        "Message": f"User CSV; rejected invalid rows: {rejected}; duplicate rows removed: {duplicates}",
    }])
    return data.reset_index(drop=True), diagnostics


def archive_market_history_to_warehouse(
    bars: pd.DataFrame, interval: str = "1d", path: str | None = None,
    provider: str = "Yahoo Finance",
) -> dict[str, int]:
    """Persist normalized Market Data Hub OHLCV directly into the shared warehouse."""
    if bars is None or bars.empty:
        raise ValueError("There are no market bars to archive.")
    required = {"Date", "Symbol", "Open", "High", "Low", "Close"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError("Market history is missing columns: " + ", ".join(sorted(missing)))
    try:
        from .market_data_warehouse import normalize_ohlcv, ingest_bars
    except ImportError:
        from market_data_warehouse import normalize_ohlcv, ingest_bars
    frames = []
    for symbol, group in bars.groupby("Symbol", sort=True):
        source = group.rename(columns={"Date": "timestamp"})
        clean = normalize_ohlcv(source, str(symbol), interval, provider)
        frames.append(clean)
    if not frames:
        raise ValueError("No valid instrument histories are available to archive.")
    normalized = pd.concat(frames, ignore_index=True)
    inserted = ingest_bars(normalized, path=path)
    return {"instruments": int(normalized["symbol"].nunique()),
            "bars_validated": int(len(normalized)), "rows_inserted_or_updated": int(inserted)}



def prepare_mapped_ohlcv_for_warehouse(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert a validated OHLCV target-schema frame into warehouse input without lossy coercion."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Mapped OHLCV data is empty.")
    required = {"symbol", "timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Mapped OHLCV data is missing required fields: " + ", ".join(sorted(missing)))
    data = frame[["timestamp", "symbol", "open", "high", "low", "close", "volume"]].copy()
    data = data.rename(columns={
        "timestamp": "Date", "symbol": "Symbol", "open": "Open", "high": "High",
        "low": "Low", "close": "Close", "volume": "Volume",
    })
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True).dt.tz_convert(None)
    data["Symbol"] = data["Symbol"].astype("string").str.strip().str.upper()
    data["Symbol"] = data["Symbol"].replace({"": pd.NA, "NAN": pd.NA, "NONE": pd.NA, "<NA>": pd.NA})
    for column in ("Open", "High", "Low", "Close", "Volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    numeric = data[["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=float)
    invalid = (
        data["Date"].isna() | data["Symbol"].isna()
        | ~np.isfinite(numeric).all(axis=1)
        | (data[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (data["High"] < data[["Open", "Low", "Close"]].max(axis=1))
        | (data["Low"] > data[["Open", "High", "Close"]].min(axis=1))
        | (data["Volume"] < 0)
    )
    if invalid.any():
        raise ValueError(f"Mapped OHLCV contains {int(invalid.sum())} invalid row(s); fix diagnostics before archiving.")
    if data.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Mapped OHLCV contains duplicate symbol/timestamp keys; resolve duplicates before archiving.")
    return data.sort_values(["Symbol", "Date"]).reset_index(drop=True)

def _symbols(raw: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(part.strip().upper() for part in str(raw).replace("\n", ",").split(",") if part.strip()))[:30]


def market_data_hub_page() -> None:
    st.title("UNIFIED MARKET DATA HUB")
    st.caption("Normalized multi-asset price history, source diagnostics and export. Provider: Yahoo Finance; data may be delayed, incomplete or unavailable for some instruments.")
    source_mode = st.radio("Market data source", ["Yahoo Finance", "Upload OHLCV CSV"], horizontal=True, key="mdh_source_mode")
    if source_mode == "Yahoo Finance":
        left, right = st.columns([3, 1])
        with left:
            raw = st.text_area("Tickers · comma separated", DEFAULT_SYMBOLS, height=85, key="mdh_symbols")
        with right:
            period = st.selectbox("History", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3, key="mdh_period")
            interval = st.selectbox("Interval", ["1d", "1wk", "1mo"], index=0, key="mdh_interval")
        symbols = _symbols(raw)
        if not symbols:
            st.warning("Enter at least one ticker.")
            return
        if len(symbols) > MAX_MARKET_DATA_SYMBOLS:
            st.error(f"Yahoo Finance request is limited to {MAX_MARKET_DATA_SYMBOLS} unique tickers; reduce the list before fetching.")
            return
        if st.button("FETCH / REFRESH DATA", type="primary", key="mdh_fetch"):
            fetch_market_history.clear()
        with st.spinner("Retrieving provider history and validating OHLC data..."):
            bars, diagnostics = fetch_market_history(symbols, period, interval)
    else:
        uploaded = st.file_uploader("Upload multi-asset OHLCV CSV", type=["csv"],
            help="Required: date (or datetime/timestamp), open, high, low, close. Optional: symbol/ticker, volume, adj_close.",
            key="mdh_ohlcv_upload")
        if uploaded is None:
            st.info("Upload a CSV to run normalized multi-asset analytics.")
            return
        try:
            bars, diagnostics = normalize_uploaded_history(pd.read_csv(uploaded))
        except Exception as exc:
            st.error(f"Unable to normalize uploaded market history: {exc}")
            return
    if diagnostics.empty or bars.empty:
        st.error("No valid market history was returned. Check ticker symbols or provider availability.")
        if not diagnostics.empty:
            st.dataframe(diagnostics, use_container_width=True, hide_index=True)
        return
    latest = bars.sort_values("Date").groupby("Symbol", as_index=False).tail(1)
    first = bars.sort_values("Date").groupby("Symbol", as_index=False).head(1).set_index("Symbol")["Close"]
    latest = latest.copy()
    latest["Period Return %"] = latest.apply(lambda row: (row["Close"] / first.get(row["Symbol"], np.nan) - 1) * 100, axis=1)
    valid_changes = latest["Period Return %"].dropna()
    a, b, c, d = st.columns(4)
    a.metric("INSTRUMENTS", len(latest))
    b.metric("VALID BARS", f"{len(bars):,}")
    c.metric("POSITIVE", int((valid_changes > 0).sum()))
    d.metric("NEGATIVE", int((valid_changes < 0).sum()))
    st.subheader("Provider & data-quality diagnostics")
    health = summarize_market_data_health(bars, diagnostics)
    h1, h2, h3, h4, h5 = st.columns(5)
    h1.metric("INSTRUMENT COVERAGE", f"{health['coverage_percent']:.1f}%")
    h2.metric("LOADED / REQUESTED", f"{health['loaded_instruments']} / {health['requested_instruments']}")
    h3.metric("STALE", health["stale_instruments"])
    h4.metric("FAILED / NO DATA", health["failed_instruments"])
    h5.metric("VALIDATED BARS", f"{health['validated_bars']:,}")
    st.caption(f"Validated history window: {health['date_range']}")
    st.dataframe(diagnostics, use_container_width=True, hide_index=True)
    st.caption(f"Retrieved {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · STALE means the latest bar is more than seven calendar days old; exchange holidays may explain some gaps.")
    st.subheader("Cross-asset quote matrix")
    quote_view = latest[["Symbol", "Date", "Close", "Period Return %"]].sort_values("Symbol")
    st.dataframe(quote_view, use_container_width=True, hide_index=True, column_config={
        "Close": st.column_config.NumberColumn(format="%.4f"),
        "Period Return %": st.column_config.NumberColumn(format="%+.2f%%"),
    })
    st.subheader("Normalized performance")
    close_matrix = build_close_matrix(bars)
    normalized = normalize_performance(close_matrix)
    if not normalized.empty:
        fig = px.line(normalized, x=normalized.index, y=normalized.columns, title="Rebased close prices · each asset's first observed close = 100")
        fig.update_layout(template="plotly_dark", height=480, yaxis_title="Index (100 = start)")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Cross-asset risk & correlation")
    close_matrix = build_close_matrix(bars)
    returns = close_matrix.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna(how="all")
    risk_annualization = annualization_for_interval(interval) if source_mode == "Yahoo Finance" else 252
    if not returns.empty:
        min_obs = min(20, max(5, len(returns)))
        eligible = returns.count()
        selected_assets = eligible[eligible >= min_obs].index.tolist()
        if len(selected_assets) >= 2:
            corr = returns[selected_assets].corr(min_periods=min_obs)
            corr_fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                                 title=f"Bar return correlation · minimum {min_obs} common observations")
            corr_fig.update_layout(template="plotly_dark", height=max(420, 55 * len(selected_assets)))
            st.plotly_chart(corr_fig, use_container_width=True)
            st.download_button("EXPORT CORRELATION MATRIX (CSV)", corr.to_csv().encode("utf-8"),
                               "ulil_market_correlation.csv", "text/csv")
        else:
            st.info(f"At least two instruments need {min_obs} overlapping daily returns for correlation analysis.")
        risk_frame = calculate_cross_asset_risk(close_matrix, annualization=risk_annualization)
        if not risk_frame.empty:
            risk_frame = risk_frame.sort_values("Annualized volatility %", ascending=False)
            st.dataframe(risk_frame, use_container_width=True, hide_index=True, column_config={
                "Annualized volatility %": st.column_config.NumberColumn(format="%.2f%%"),
                "Maximum drawdown %": st.column_config.NumberColumn(format="%.2f%%"),
                "Best day %": st.column_config.NumberColumn(format="%.2f%%"),
                "Worst day %": st.column_config.NumberColumn(format="%.2f%%"),
            })
            st.download_button("EXPORT CROSS-ASSET RISK (CSV)", risk_frame.to_csv(index=False).encode("utf-8"),
                               "ulil_cross_asset_risk.csv", "text/csv")
    st.caption(f"Risk statistics use observed close-to-close returns, {risk_annualization} observations/year for the selected bar interval and observed sample drawdowns. Uploaded CSV is assumed daily (252 observations/year). Different exchange holidays, currencies and trading hours are not normalized.")
    st.subheader("Warehouse integration")
    st.caption("Archive the validated OHLCV dataset directly into the shared Historical Market Data Warehouse. Existing symbol/interval/timestamp keys are updated idempotently.")
    archive_interval = interval if source_mode == "Yahoo Finance" else st.selectbox(
        "Uploaded CSV bar interval", ["1d", "1wk", "1mo"], key="mdh_archive_interval"
    )
    if st.button("ARCHIVE VALIDATED HISTORY TO WAREHOUSE", type="primary", key="mdh_archive_warehouse"):
        try:
            result = archive_market_history_to_warehouse(bars, archive_interval)
            st.success(
                f"Archived {result['bars_validated']:,} validated bars across "
                f"{result['instruments']} instruments; {result['rows_inserted_or_updated']:,} rows inserted or updated."
            )
        except Exception as exc:
            st.error(f"Warehouse archive failed: {type(exc).__name__}: {exc}")
    st.subheader("Historical bars")
    selected = st.selectbox("Inspect instrument", sorted(bars["Symbol"].unique()), key="mdh_selected")
    selected_bars = bars[bars["Symbol"] == selected].sort_values("Date", ascending=False)
    st.dataframe(selected_bars, use_container_width=True, hide_index=True, height=320)
    st.download_button("EXPORT NORMALIZED BARS (CSV)", bars.to_csv(index=False).encode("utf-8"), "ulil_normalized_market_bars.csv", "text/csv")
    st.download_button("EXPORT PROVIDER DIAGNOSTICS (CSV)", diagnostics.to_csv(index=False).encode("utf-8"), "ulil_market_data_diagnostics.csv", "text/csv")
    st.info("This hub standardizes historical OHLCV data for research workflows. It is not a consolidated tape, exchange-grade real-time feed, order book, or broker execution connection.")

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

try:
    from .market_data_warehouse import archive_feed_snapshot
except ImportError:
    from market_data_warehouse import archive_feed_snapshot


QUOTE_COLUMNS = ["Symbol", "Provider", "Last", "Change", "Change %", "Volume", "Timestamp UTC", "Age seconds", "Status", "Message"]


def normalize_quote(symbol: str, provider: str, payload: dict[str, Any], timestamp: datetime | None = None) -> dict[str, Any]:
    """Validate and normalize a provider quote into the terminal quote schema."""
    now = timestamp or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    normalized_symbol = str(symbol).strip().upper()
    if not normalized_symbol or len(normalized_symbol) > 40 or any(ch.isspace() for ch in normalized_symbol):
        raise ValueError("Quote symbol must be non-empty, at most 40 characters, and contain no spaces.")
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("Quote provider name must be non-empty.")
    if not isinstance(payload, dict):
        raise ValueError("Quote payload must be a mapping of provider fields.")
    raw_values = [payload.get("last", payload.get("price", np.nan)),
                  payload.get("change", 0.0), payload.get("change_pct", 0.0)]
    volume_raw = payload.get("volume")
    if any(isinstance(value, (bool, np.bool_)) for value in raw_values + ([volume_raw] if volume_raw not in (None, "") else [])):
        raise ValueError("Quote numeric fields cannot contain boolean values.")
    try:
        last = float(raw_values[0])
        change = float(raw_values[1])
        change_pct = float(raw_values[2])
        volume = float(volume_raw) if volume_raw not in (None, "") else np.nan
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Quote numeric fields must contain valid numbers.") from exc
    if not np.isfinite(last) or last <= 0:
        raise ValueError("Quote price must be finite and positive.")
    if not np.isfinite(change) or not np.isfinite(change_pct):
        raise ValueError("Quote change and change percentage must be finite.")
    if not np.isnan(volume) and (not np.isfinite(volume) or volume < 0):
        raise ValueError("Quote volume must be finite and non-negative when supplied.")
    stamp = payload.get("timestamp") or now
    try:
        if isinstance(stamp, str):
            stamp = pd.Timestamp(stamp).to_pydatetime()
        if not isinstance(stamp, datetime):
            raise TypeError("timestamp must be a datetime or ISO-8601 string")
    except Exception as exc:
        raise ValueError("Quote timestamp must be a valid datetime or ISO-8601 value.") from exc
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    stamp = stamp.astimezone(timezone.utc)
    raw_age = (now - stamp).total_seconds()
    age = max(0.0, raw_age)
    status = "FUTURE_TIMESTAMP" if raw_age < -60 else ("FRESH" if age <= 900 else "STALE")
    return {
        "Symbol": normalized_symbol, "Provider": provider, "Last": last,
        "Change": change, "Change %": change_pct, "Volume": volume,
        "Timestamp UTC": stamp.isoformat(), "Age seconds": round(age, 1),
        "Status": status, "Message": "Validated normalized quote",
    }


def validate_quote_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate imported quote snapshots; reject malformed prices and normalize fields."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Uploaded quote file is empty or is not a DataFrame.")
    normalized_columns = [str(c).strip().lower() for c in frame.columns]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise ValueError("Uploaded quote columns must be unique after normalization.")
    lower = dict(zip(normalized_columns, frame.columns))
    symbol_col = lower.get("symbol") or lower.get("ticker")
    price_col = lower.get("last") or lower.get("price") or lower.get("close")
    if not symbol_col or not price_col:
        raise ValueError("CSV must contain Symbol/Ticker and Last/Price/Close columns.")
    rows = []
    for _, row in frame.iterrows():
        symbol = str(row[symbol_col]).strip().upper()
        if not symbol or symbol in {"NAN", "NONE", "<NA>"}:
            continue
        payload = {"last": row[price_col], "change": row.get(lower.get("change", ""), 0),
                   "change_pct": row.get(lower.get("change %", lower.get("change_pct", "")), 0),
                   "volume": row.get(lower.get("volume", ""), None),
                   "timestamp": row.get(lower.get("timestamp utc", lower.get("timestamp", "")), None)}
        if payload["timestamp"] is None or pd.isna(payload["timestamp"]):
            payload["timestamp"] = datetime.now(timezone.utc)
        try:
            rows.append(normalize_quote(symbol, "CSV REPLAY", payload))
        except (TypeError, ValueError, OverflowError):
            continue
    if not rows:
        raise ValueError("No valid quote rows found.")
    return pd.DataFrame(rows, columns=QUOTE_COLUMNS)


class YahooQuoteAdapter:
    name = "Yahoo Finance"
    def fetch(self, symbol: str) -> dict[str, Any]:
        yahoo_symbol = symbol.upper().replace("/", "-")
        if yahoo_symbol.endswith("USDT"):
            yahoo_symbol = yahoo_symbol[:-4] + "-USD"
        elif yahoo_symbol.endswith("BUSD"):
            yahoo_symbol = yahoo_symbol[:-4] + "-USD"
        frame = yf.Ticker(yahoo_symbol).history(period="5d", interval="1d", auto_adjust=False)
        if frame is None or frame.empty or "Close" not in frame:
            raise RuntimeError("Yahoo Finance returned no usable quote.")
        close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        if close.empty:
            raise RuntimeError("Yahoo Finance returned no valid close.")
        last = float(close.iloc[-1])
        previous = float(close.iloc[-2]) if len(close) > 1 else last
        volume = float(frame["Volume"].dropna().iloc[-1]) if "Volume" in frame and not frame["Volume"].dropna().empty else np.nan
        stamp = pd.Timestamp(frame.index[-1]).to_pydatetime()
        return {"last": last, "change": last - previous, "change_pct": (last / previous - 1) * 100 if previous else 0,
                "volume": volume, "timestamp": stamp}


class BinancePublicQuoteAdapter:
    name = "Binance Public"
    base_url = "https://api.binance.com/api/v3/ticker/24hr"
    def __init__(self, session=None):
        self.session = session or requests.Session()
    def fetch(self, symbol: str) -> dict[str, Any]:
        pair = symbol.upper().replace("/", "")
        response = self.session.get(self.base_url, params={"symbol": pair}, timeout=12)
        response.raise_for_status()
        data = response.json()
        return {"last": data.get("lastPrice"), "change": data.get("priceChange"),
                "change_pct": data.get("priceChangePercent"), "volume": data.get("volume"),
                "timestamp": datetime.fromtimestamp(int(data.get("closeTime", 0)) / 1000, tz=timezone.utc)}


def fetch_with_failover(symbol: str, adapters: list[Any], now: datetime | None = None) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    """Try providers in order; return first valid quote and an auditable attempt log."""
    attempts = []
    for adapter in adapters:
        try:
            quote = normalize_quote(symbol, adapter.name, adapter.fetch(symbol), timestamp=now)
            if quote["Status"] in {"STALE", "FUTURE_TIMESTAMP"}:
                raise ValueError(f"Provider quote rejected due to freshness status: {quote['Status']}")
            attempts.append({"Provider": adapter.name, "Status": "SUCCESS", "Message": "Fresh quote validated"})
            quote["Message"] = "Primary/fallback provider returned a fresh, valid quote"
            return quote, attempts
        except Exception as exc:
            attempts.append({"Provider": adapter.name, "Status": "FAILED", "Message": f"{type(exc).__name__}: {str(exc)[:160]}"})
    return None, attempts


def compare_provider_quotes(
    symbol: str,
    adapters: list[Any],
    now: datetime | None = None,
    price_tolerance_bps: float = 50.0,
    max_timestamp_skew_seconds: int = 900,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Collect every provider response and compare price/time dispersion for one symbol."""
    if (not np.isscalar(price_tolerance_bps) or not np.isfinite(price_tolerance_bps)
            or price_tolerance_bps < 0
            or not isinstance(max_timestamp_skew_seconds, (int, np.integer))
            or isinstance(max_timestamp_skew_seconds, (bool, np.bool_))
            or max_timestamp_skew_seconds < 0):
        raise ValueError("Comparison tolerances must be finite non-negative values; timestamp skew must be an integer.")
    reference_time = now or datetime.now(timezone.utc)
    rows: list[dict[str, Any]] = []
    audit: list[dict[str, str]] = []
    for adapter in adapters:
        try:
            quote = normalize_quote(symbol, adapter.name, adapter.fetch(symbol), timestamp=reference_time)
            rows.append(quote)
            audit.append({"Provider": adapter.name, "Status": "SUCCESS", "Message": "Quote collected and normalized"})
        except Exception as exc:
            audit.append({"Provider": adapter.name, "Status": "FAILED",
                          "Message": f"{type(exc).__name__}: {str(exc)[:160]}"})
    if not rows:
        return pd.DataFrame(columns=QUOTE_COLUMNS + ["Consensus Median", "Divergence (bps)",
                                                      "Timestamp Skew (sec)", "Consensus Status"]), audit
    frame = pd.DataFrame(rows)
    median = float(frame["Last"].median())
    stamps = pd.to_datetime(frame["Timestamp UTC"], utc=True)
    reference_stamp = stamps.median()
    frame["Consensus Median"] = median
    frame["Divergence (bps)"] = (frame["Last"] / median - 1.0) * 10000 if median else np.nan
    frame["Timestamp Skew (sec)"] = (stamps - reference_stamp).abs().dt.total_seconds()
    def quality(row):
        flags = []
        if abs(float(row["Divergence (bps)"])) > price_tolerance_bps:
            flags.append("PRICE_DIVERGENCE")
        if float(row["Timestamp Skew (sec)"]) > max_timestamp_skew_seconds:
            flags.append("TIMESTAMP_SKEW")
        if row["Status"] == "STALE":
            flags.append("STALE")
        if row["Status"] == "FUTURE_TIMESTAMP":
            flags.append("FUTURE_TIMESTAMP")
        return "|".join(flags) if flags else "WITHIN_TOLERANCE"
    frame["Consensus Status"] = frame.apply(quality, axis=1)
    return frame, audit


@st.cache_data(ttl=30, show_spinner=False)
def _cached_quote(symbol: str, provider: str) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    adapters = {"Yahoo Finance": YahooQuoteAdapter, "Binance Public": BinancePublicQuoteAdapter}
    adapter = adapters[provider]()
    return fetch_with_failover(symbol, [adapter])


def _symbols(raw: str) -> list[str]:
    return list(dict.fromkeys(x.strip().upper() for x in str(raw).replace("\n", ",").split(",") if x.strip()))[:40]


def market_feed_engine_page() -> None:
    st.title("MARKET DATA FEED CONTROL TOWER")
    st.caption("Provider abstraction · quote normalization · freshness validation · ordered failover · snapshot/replay. REST polling is not a websocket exchange feed.")
    mode = st.radio("Feed mode", ["Provider polling", "CSV snapshot replay"], horizontal=True, key="feed_mode")
    if mode == "CSV snapshot replay":
        uploaded = st.file_uploader("Upload quote snapshot CSV", type=["csv"], key="feed_csv")
        if uploaded is None:
            st.info("Expected columns: Symbol (or Ticker), Last (or Price/Close), optional Change, Change %, Volume and Timestamp UTC.")
            return
        try:
            quotes = validate_quote_frame(pd.read_csv(uploaded))
            st.success(f"Validated {len(quotes)} quote rows.")
            st.dataframe(quotes, use_container_width=True, hide_index=True)
            st.download_button("EXPORT NORMALIZED SNAPSHOT", quotes.to_csv(index=False).encode("utf-8"), "ulil_normalized_quote_snapshot.csv", "text/csv")
        except Exception as exc:
            st.error(f"Snapshot validation failed: {exc}")
        return

    raw = st.text_input("Symbols (comma separated)", "BBCA.JK, BBRI.JK, AAPL, MSFT, BTCUSDT, ETHUSDT", key="feed_symbols")
    symbols = _symbols(raw)
    collection_mode = st.radio(
        "Collection policy",
        ["First valid provider (failover)", "Collect all providers (comparison)"],
        horizontal=True, key="feed_collection_mode",
    )
    provider_mode = st.selectbox(
        "Provider routing policy",
        ["Auto by asset class", "Yahoo Finance only", "Binance Public only"],
        key="feed_provider",
    )
    tolerance = st.number_input("Cross-provider price tolerance (bps)", min_value=0.0,
                                 max_value=10000.0, value=50.0, step=5.0,
                                 key="feed_tolerance_bps")
    skew_limit = st.number_input("Maximum provider timestamp skew (seconds)",
                                 min_value=0, value=900, step=60,
                                 key="feed_skew_seconds")
    if st.button("POLL / REFRESH QUOTES", type="primary", key="feed_refresh"):
        _cached_quote.clear()
    rows, audit, comparisons = [], [], []
    with st.spinner("Polling providers and validating quotes..."):
        for symbol in symbols:
            if provider_mode == "Yahoo Finance only":
                providers = ["Yahoo Finance"]
            elif provider_mode == "Binance Public only":
                providers = ["Binance Public"]
            elif symbol.endswith("USDT") or symbol.endswith("BUSD") or "/" in symbol:
                providers = ["Binance Public", "Yahoo Finance"]
            else:
                providers = ["Yahoo Finance"]
            adapters = [YahooQuoteAdapter() if p == "Yahoo Finance" else BinancePublicQuoteAdapter() for p in providers]
            if collection_mode == "Collect all providers (comparison)":
                comparison, attempts = compare_provider_quotes(
                    symbol, adapters, price_tolerance_bps=tolerance,
                    max_timestamp_skew_seconds=int(skew_limit),
                )
                audit.extend({"Symbol": symbol, **item} for item in attempts)
                if not comparison.empty:
                    comparisons.append(comparison)
                    rows.append(comparison.sort_values("Age seconds").iloc[0].to_dict())
                else:
                    rows.append({"Symbol": symbol, "Provider": "—", "Last": np.nan,
                                 "Change": np.nan, "Change %": np.nan, "Volume": np.nan,
                                 "Timestamp UTC": "—", "Age seconds": np.nan,
                                 "Status": "UNAVAILABLE", "Message": "All configured providers failed"})
            else:
                quote, attempts = fetch_with_failover(symbol, adapters)
                audit.extend({"Symbol": symbol, **item} for item in attempts)
                if quote:
                    rows.append(quote)
                else:
                    rows.append({"Symbol": symbol, "Provider": "—", "Last": np.nan, "Change": np.nan, "Change %": np.nan,
                                 "Volume": np.nan, "Timestamp UTC": "—", "Age seconds": np.nan, "Status": "UNAVAILABLE",
                                 "Message": "All configured providers failed"})
    quotes = pd.DataFrame(rows, columns=QUOTE_COLUMNS)
    if not quotes.empty:
        a,b,c,d = st.columns(4)
        a.metric("INSTRUMENTS", len(quotes))
        b.metric("VALID QUOTES", int(quotes["Last"].notna().sum()))
        c.metric("FRESH", int((quotes["Status"] == "FRESH").sum()))
        d.metric("UNAVAILABLE", int((quotes["Status"] == "UNAVAILABLE").sum()))
        st.subheader("Consolidated quote snapshot")
        st.dataframe(quotes, use_container_width=True, hide_index=True, column_config={
            "Last": st.column_config.NumberColumn(format="%.6f"),
            "Change": st.column_config.NumberColumn(format="%+.6f"),
            "Change %": st.column_config.NumberColumn(format="%+.3f%%"),
            "Volume": st.column_config.NumberColumn(format="%.0f"),
            "Age seconds": st.column_config.NumberColumn(format="%.1f s"),
        })
        st.download_button("EXPORT QUOTE SNAPSHOT", quotes.to_csv(index=False).encode("utf-8"), "ulil_market_feed_snapshot.csv", "text/csv")
        if st.button("ARCHIVE VALID QUOTES TO MARKET DATA WAREHOUSE", key="feed_archive_warehouse"):
            try:
                archived = archive_feed_snapshot(quotes)
                st.success(f"Archived {archived} quote observation(s) to the local market data warehouse.")
            except (ValueError, TypeError) as exc:
                st.error(f"Quote archive rejected: {exc}")

    if comparisons:
        comparison_frame = pd.concat(comparisons, ignore_index=True)
        st.subheader("Cross-provider price & timestamp comparison")
        st.dataframe(comparison_frame, use_container_width=True, hide_index=True, column_config={
            "Last": st.column_config.NumberColumn(format="%.8f"),
            "Consensus Median": st.column_config.NumberColumn(format="%.8f"),
            "Divergence (bps)": st.column_config.NumberColumn(format="%+.2f bps"),
            "Timestamp Skew (sec)": st.column_config.NumberColumn(format="%.1f s"),
            "Age seconds": st.column_config.NumberColumn(format="%.1f s"),
        })
        flagged = int(comparison_frame["Consensus Status"].ne("WITHIN_TOLERANCE").sum())
        st.metric("Provider observations outside configured tolerance", flagged)
        st.download_button("EXPORT PROVIDER COMPARISON CSV",
                           comparison_frame.to_csv(index=False).encode("utf-8"),
                           "ulil_provider_quote_comparison.csv", "text/csv")
        st.caption("The median is calculated only from providers that responded. Two providers do not establish an independent market consensus; differences may reflect instrument mapping, currency, trading hours or data delays.")
    st.subheader("Provider routing audit")
    st.dataframe(pd.DataFrame(audit, columns=["Symbol", "Provider", "Status", "Message"]), use_container_width=True, hide_index=True)
    st.caption("Yahoo Finance supplies provider-dependent historical/delayed reference bars. Binance endpoint is public 24-hour ticker REST data. This page does not provide consolidated exchange quotes, websocket streaming, guaranteed timestamps, or order execution.")

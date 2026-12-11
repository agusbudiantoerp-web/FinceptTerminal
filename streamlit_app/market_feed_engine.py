from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf


QUOTE_COLUMNS = ["Symbol", "Provider", "Last", "Change", "Change %", "Volume", "Timestamp UTC", "Age seconds", "Status", "Message"]


def normalize_quote(symbol: str, provider: str, payload: dict[str, Any], timestamp: datetime | None = None) -> dict[str, Any]:
    """Validate and normalize a provider quote into the terminal quote schema."""
    now = timestamp or datetime.now(timezone.utc)
    last = float(payload.get("last", payload.get("price", np.nan)))
    if not np.isfinite(last) or last <= 0:
        raise ValueError("Quote price must be finite and positive.")
    change = float(payload.get("change", 0.0))
    change_pct = float(payload.get("change_pct", 0.0))
    volume = payload.get("volume")
    volume = float(volume) if volume not in (None, "") else np.nan
    stamp = payload.get("timestamp") or now
    if isinstance(stamp, str):
        stamp = pd.Timestamp(stamp).to_pydatetime()
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    stamp = stamp.astimezone(timezone.utc)
    age = max(0.0, (now - stamp).total_seconds())
    status = "FRESH" if age <= 900 else "STALE"
    return {
        "Symbol": str(symbol).strip().upper(), "Provider": provider, "Last": last,
        "Change": change, "Change %": change_pct, "Volume": volume,
        "Timestamp UTC": stamp.isoformat(), "Age seconds": round(age, 1),
        "Status": status, "Message": "Validated normalized quote",
    }


def validate_quote_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate imported quote snapshots; reject malformed prices and normalize fields."""
    if frame is None or frame.empty:
        raise ValueError("Uploaded quote file is empty.")
    lower = {str(c).strip().lower(): c for c in frame.columns}
    symbol_col = lower.get("symbol") or lower.get("ticker")
    price_col = lower.get("last") or lower.get("price") or lower.get("close")
    if not symbol_col or not price_col:
        raise ValueError("CSV must contain Symbol/Ticker and Last/Price/Close columns.")
    rows = []
    for _, row in frame.iterrows():
        symbol = str(row[symbol_col]).strip().upper()
        if not symbol or symbol == "NAN":
            continue
        payload = {"last": row[price_col], "change": row.get(lower.get("change", ""), 0),
                   "change_pct": row.get(lower.get("change %", lower.get("change_pct", "")), 0),
                   "volume": row.get(lower.get("volume", ""), None),
                   "timestamp": row.get(lower.get("timestamp utc", lower.get("timestamp", "")), None)}
        if payload["timestamp"] is None or pd.isna(payload["timestamp"]):
            payload["timestamp"] = datetime.now(timezone.utc)
        rows.append(normalize_quote(symbol, "CSV REPLAY", payload))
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
            attempts.append({"Provider": adapter.name, "Status": "SUCCESS", "Message": "Quote validated"})
            quote["Message"] = "Primary/fallback provider returned a valid quote"
            return quote, attempts
        except Exception as exc:
            attempts.append({"Provider": adapter.name, "Status": "FAILED", "Message": f"{type(exc).__name__}: {str(exc)[:160]}"})
    return None, attempts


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
    provider_mode = st.selectbox("Provider routing policy", ["Auto by asset class", "Yahoo Finance only", "Binance Public only"], key="feed_provider")
    if st.button("POLL / REFRESH QUOTES", type="primary", key="feed_refresh"):
        _cached_quote.clear()
    rows, audit = [], []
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
    st.subheader("Provider routing audit")
    st.dataframe(pd.DataFrame(audit, columns=["Symbol", "Provider", "Status", "Message"]), use_container_width=True, hide_index=True)
    st.caption("Yahoo Finance supplies provider-dependent historical/delayed reference bars. Binance endpoint is public 24-hour ticker REST data. This page does not provide consolidated exchange quotes, websocket streaming, guaranteed timestamps, or order execution.")

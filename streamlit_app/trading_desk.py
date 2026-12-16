from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import sqlite3
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import yfinance as yf

BINANCE = "https://api.binance.com"

def _paper_db_path() -> Path:
    configured = os.environ.get("ULIL_PAPER_TRADING_DB", "").strip()
    path = Path(configured).expanduser() if configured else (
        Path(__file__).resolve().parent / ".ulil_paper_trading" / "paper_blotter.sqlite3"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_paper_order(order: dict) -> dict:
    record = dict(order)
    record.setdefault("Order ID", uuid.uuid4().hex[:16].upper())
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with sqlite3.connect(_paper_db_path(), timeout=15) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS paper_orders (order_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)")
        connection.execute(
            "INSERT INTO paper_orders(order_id, created_at, payload) VALUES (?, ?, ?)",
            (record["Order ID"], str(record.get("Timestamp UTC", "")), payload),
        )
    return record


def get_paper_orders() -> pd.DataFrame:
    path = _paper_db_path()
    if not path.exists():
        return pd.DataFrame()
    with sqlite3.connect(path, timeout=15) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS paper_orders (order_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)")
        rows = connection.execute("SELECT payload FROM paper_orders ORDER BY created_at DESC, rowid DESC").fetchall()
    return pd.DataFrame([json.loads(row[0]) for row in rows])


def clear_paper_orders() -> int:
    path = _paper_db_path()
    if not path.exists():
        return 0
    with sqlite3.connect(path, timeout=15) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS paper_orders (order_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)")
        cursor = connection.execute("DELETE FROM paper_orders")
        return int(cursor.rowcount)




@st.cache_data(ttl=20, show_spinner=False)
def _binance_number(value, label: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Binance {label} must be numeric, not boolean.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Binance {label} must be numeric.") from exc
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"Binance {label} must be finite and {qualifier}.")
    return number


def normalize_binance_crypto_snapshot(payload) -> pd.DataFrame:
    """Normalize public Binance 24h ticker data; discard malformed instruments."""
    if not isinstance(payload, list):
        raise ValueError("Binance ticker response must be a list.")
    rows = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol", "")).strip().upper()
        if not symbol.endswith("USDT") or not symbol[:-4].isalnum():
            continue
        try:
            last = _binance_number(item.get("lastPrice"), "last price", allow_zero=False)
            change = _binance_number(item.get("priceChangePercent", 0), "24h change")
            high = _binance_number(item.get("highPrice"), "24h high", allow_zero=False)
            low = _binance_number(item.get("lowPrice"), "24h low", allow_zero=False)
            volume = _binance_number(item.get("volume", 0), "base volume")
            quote_volume = _binance_number(item.get("quoteVolume", 0), "quote volume")
            trades_raw = item.get("count", 0)
            if isinstance(trades_raw, (bool, np.bool_)) or int(trades_raw) != float(trades_raw) or int(trades_raw) < 0:
                continue
            if high < low or not low <= last <= high:
                continue
            rows.append({
                "Symbol": symbol, "Last": last, "Change 24h %": change,
                "High 24h": high, "Low 24h": low, "Base volume": volume,
                "Quote volume USDT": quote_volume, "Trades": int(trades_raw),
            })
        except (TypeError, ValueError, OverflowError):
            continue
    if not rows:
        raise ValueError("Binance returned no valid USDT crypto ticker rows.")
    return pd.DataFrame(rows).sort_values("Quote volume USDT", ascending=False).reset_index(drop=True)


def normalize_binance_order_book(payload, limit: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate depth levels and return bids descending and asks ascending."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit not in {5, 10, 20, 50, 100, 500, 1000}:
        raise ValueError("Binance order-book limit must be one of 5, 10, 20, 50, 100, 500 or 1000.")
    if not isinstance(payload, dict) or not isinstance(payload.get("bids"), list) or not isinstance(payload.get("asks"), list):
        raise ValueError("Binance order-book response must contain bids and asks arrays.")
    def levels(raw, label):
        rows = []
        for level in raw[:limit]:
            if not isinstance(level, (list, tuple)) or len(level) < 2:
                continue
            try:
                price = _binance_number(level[0], f"{label} price", allow_zero=False)
                quantity = _binance_number(level[1], f"{label} quantity")
            except ValueError:
                continue
            if quantity > 0:
                rows.append({"Price": price, "Quantity": quantity})
        frame = pd.DataFrame(rows, columns=["Price", "Quantity"])
        return frame
    bids, asks = levels(payload["bids"], "bid"), levels(payload["asks"], "ask")
    if bids.empty or asks.empty:
        raise ValueError("Binance order book has no valid bid or ask levels.")
    bids = bids.sort_values("Price", ascending=False).head(limit).reset_index(drop=True)
    asks = asks.sort_values("Price", ascending=True).head(limit).reset_index(drop=True)
    if float(bids.iloc[0]["Price"]) > float(asks.iloc[0]["Price"]):
        raise ValueError("Binance order book is crossed; reject inconsistent market depth.")
    return bids, asks


def crypto_market_snapshot() -> pd.DataFrame:
    response = requests.get(f"{BINANCE}/api/v3/ticker/24hr", timeout=20, allow_redirects=False)
    if 300 <= response.status_code < 400:
        raise RuntimeError("Binance ticker redirects are blocked.")
    response.raise_for_status()
    return normalize_binance_crypto_snapshot(response.json())


@st.cache_data(ttl=10, show_spinner=False)
def crypto_order_book(symbol: str, limit: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    normalized = str(symbol).strip().upper()
    if not normalized or len(normalized) > 24 or not normalized.isalnum():
        raise ValueError("Crypto symbol must be a valid Binance alphanumeric pair.")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit not in {5, 10, 20, 50, 100, 500, 1000}:
        raise ValueError("Unsupported Binance order-book depth limit.")
    response = requests.get(f"{BINANCE}/api/v3/depth",
                            params={"symbol": normalized, "limit": limit}, timeout=15,
                            allow_redirects=False)
    if 300 <= response.status_code < 400:
        raise RuntimeError("Binance order-book redirects are blocked.")
    response.raise_for_status()
    return normalize_binance_order_book(response.json(), limit)


def _equity_quote(symbol: str) -> float | None:
    data = yf.download(symbol, period="5d", interval="1d", auto_adjust=True, progress=False, threads=False)
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return float(data["Close"].dropna().iloc[-1])


def _paper_submit(asset_class: str, symbol: str, side: str, order_type: str,
                  quantity: float, reference: float, limit_price: float | None,
                  slippage_bps: float, stop_loss: float | None = None,
                  take_profit: float | None = None) -> dict:
    numeric_inputs = {
        "quantity": quantity, "reference price": reference, "slippage": slippage_bps,
        "limit price": limit_price, "stop-loss": stop_loss, "take-profit": take_profit,
    }
    if any(isinstance(value, (bool, np.bool_)) for value in numeric_inputs.values() if value is not None):
        raise ValueError("Paper order numeric inputs cannot be boolean.")
    quantity = float(quantity)
    reference = float(reference)
    slippage_bps = float(slippage_bps)
    if not math.isfinite(quantity) or not math.isfinite(reference) or quantity <= 0 or reference <= 0:
        raise ValueError("Quantity and reference price must be finite positive numbers.")
    if not str(symbol).strip():
        raise ValueError("Instrument symbol is required.")
    if side not in {"BUY", "SELL"}:
        raise ValueError("Side must be BUY or SELL.")
    if order_type not in {"MARKET", "LIMIT"}:
        raise ValueError("Order type must be MARKET or LIMIT.")
    if not math.isfinite(slippage_bps) or not 0 <= slippage_bps <= 10000:
        raise ValueError("Slippage must be a finite value between 0 and 10,000 bps.")
    for label, level in (("Stop-loss", stop_loss), ("Take-profit", take_profit)):
        if level is not None and (not math.isfinite(float(level)) or float(level) <= 0):
            raise ValueError(f"{label} must be a finite positive number.")
    stop_loss = float(stop_loss) if stop_loss is not None else None
    take_profit = float(take_profit) if take_profit is not None else None
    if stop_loss is not None and take_profit is not None:
        if side == "BUY" and not (stop_loss < reference < take_profit):
            raise ValueError("For BUY, stop-loss must be below and take-profit above reference price.")
        if side == "SELL" and not (take_profit < reference < stop_loss):
            raise ValueError("For SELL, take-profit must be below and stop-loss above reference price.")
    elif stop_loss is not None:
        if (side == "BUY" and stop_loss >= reference) or (side == "SELL" and stop_loss <= reference):
            raise ValueError("Stop-loss is on the wrong side of the reference price.")
    elif take_profit is not None:
        if (side == "BUY" and take_profit <= reference) or (side == "SELL" and take_profit >= reference):
            raise ValueError("Take-profit is on the wrong side of the reference price.")

    market_fill = reference * (1 + slippage_bps / 10000 if side == "BUY" else 1 - slippage_bps / 10000)
    if not math.isfinite(market_fill) or market_fill <= 0:
        raise ValueError("Simulated fill price is not finite and positive.")
    if order_type == "LIMIT":
        if limit_price is None or not math.isfinite(float(limit_price)) or float(limit_price) <= 0:
            raise ValueError("A finite positive limit price is required for LIMIT orders.")
        limit_price = float(limit_price)
        crosses = ((side == "BUY" and limit_price >= reference) or
                   (side == "SELL" and limit_price <= reference))
        status = "PAPER FILLED" if crosses else "PAPER OPEN"
        # A simulated limit fill must never violate the user's maximum buy
        # price or minimum sell price, even when modeled slippage is larger.
        fill = (min(market_fill, limit_price) if side == "BUY" else max(market_fill, limit_price)) if crosses else None
    else:
        limit_price = None
        status, fill = "PAPER FILLED", market_fill

    risk_per_unit = abs(reference - stop_loss) if stop_loss is not None else None
    reward_per_unit = abs(take_profit - reference) if take_profit is not None else None
    risk_amount = quantity * risk_per_unit if risk_per_unit is not None else None
    reward_amount = quantity * reward_per_unit if reward_per_unit is not None else None
    risk_reward = (reward_per_unit / risk_per_unit
                   if risk_per_unit and reward_per_unit is not None else None)
    return {
        "Timestamp UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "Asset class": asset_class, "Symbol": str(symbol).strip().upper(), "Side": side,
        "Order type": order_type, "Quantity": quantity,
        "Reference price": reference, "Limit price": limit_price,
        "Stop-loss": stop_loss, "Take-profit": take_profit,
        "Risk amount": risk_amount, "Potential reward": reward_amount,
        "Reward / Risk": risk_reward,
        "Paper fill price": fill, "Notional": quantity * (fill if fill is not None else (limit_price if limit_price is not None else reference)),
        "Status": status, "Execution": "SIMULATED ONLY",
    }


def _paper_order_ticket(asset_class: str, symbols: list[str], quotes: dict[str, float]) -> None:
    st.subheader(f"{asset_class} · Paper order ticket")
    with st.form(f"paper_order_{asset_class.lower().replace(' ','_')}"):
        a, b, c = st.columns(3)
        with a:
            symbol = st.selectbox("Instrument", symbols)
            side = st.selectbox("Side", ["BUY", "SELL"])
        with b:
            order_type = st.selectbox("Order type", ["MARKET", "LIMIT"])
            quantity = st.number_input("Quantity", min_value=0.000001, value=1.0, format="%.6f")
        with c:
            reference = float(quotes.get(symbol, 0))
            st.metric("Reference price", f"{reference:,.6f}")
            limit_price = st.number_input("Limit price (if LIMIT)", min_value=0.0, value=reference)
        risk_col, reward_col = st.columns(2)
        with risk_col:
            stop_loss_input = st.number_input("Stop-loss (0 = disabled)", min_value=0.0, value=0.0, format="%.8f")
        with reward_col:
            take_profit_input = st.number_input("Take-profit (0 = disabled)", min_value=0.0, value=0.0, format="%.8f")
        slippage = st.slider("Paper slippage (bps)", 0, 100, 5, key=f"slip_{asset_class}")
        submit = st.form_submit_button("SUBMIT PAPER ORDER", type="primary")
    if submit:
        try:
            order = _paper_submit(
                asset_class, symbol, side, order_type, float(quantity),
                reference, float(limit_price) if order_type == "LIMIT" else None,
                float(slippage),
                float(stop_loss_input) if stop_loss_input > 0 else None,
                float(take_profit_input) if take_profit_input > 0 else None,
            )
            order = save_paper_order(order)
            st.session_state.setdefault("ulil_paper_blotter", []).insert(0, order)
            st.success(f"{order['Status']} · {order['Execution']}")
        except Exception as exc:
            st.error(str(exc))


def crypto_trading_page() -> None:
    st.title("CRYPTO MARKET & PAPER TRADING")
    st.caption("Public Binance spot market data and simulated paper orders. No wallet connection, API key, withdrawal or live order execution is enabled.")
    if st.button("REFRESH CRYPTO MARKET"):
        crypto_market_snapshot.clear()
        crypto_order_book.clear()
    try:
        frame = crypto_market_snapshot()
    except Exception as exc:
        st.error(f"Binance public market data unavailable: {type(exc).__name__}: {exc}")
        return
    if frame.empty:
        st.warning("No USDT markets were returned.")
        return
    query = st.text_input("Filter crypto symbols", "BTC, ETH, SOL")
    tokens = [x.strip() for x in query.split(",") if x.strip()]
    pattern = "|".join(tokens)
    view = frame[frame["Symbol"].str.contains(pattern, case=False, na=False)] if pattern else frame
    st.dataframe(view.head(100), use_container_width=True, hide_index=True,
                 column_config={"Last": st.column_config.NumberColumn(format="%.8f"),
                                "Change 24h %": st.column_config.NumberColumn(format="%.2f%%"),
                                "Quote volume USDT": st.column_config.NumberColumn(format="%.0f")})
    symbols = view["Symbol"].head(100).tolist()
    if not symbols:
        st.info("No symbols match the filter.")
        return
    selected = st.selectbox("Order book instrument", symbols)
    try:
        bids, asks = crypto_order_book(selected, 20)
        mid = ((float(bids.iloc[0]["Price"]) + float(asks.iloc[0]["Price"])) / 2
               if not bids.empty and not asks.empty else float(view.loc[view.Symbol == selected, "Last"].iloc[0]))
        left, right = st.columns(2)
        with left:
            st.markdown("**BIDS**")
            st.dataframe(bids, use_container_width=True, hide_index=True)
        with right:
            st.markdown("**ASKS**")
            st.dataframe(asks, use_container_width=True, hide_index=True)
        st.caption(f"Indicative top-of-book spread: {float(asks.iloc[0]['Price'])-float(bids.iloc[0]['Price']):.8f}" if not bids.empty and not asks.empty else "Order book unavailable.")
    except Exception as exc:
        st.warning(f"Order book unavailable: {type(exc).__name__}: {exc}")
        mid = float(view.loc[view.Symbol == selected, "Last"].iloc[0])
    quotes = dict(zip(view["Symbol"], view["Last"]))
    quotes[selected] = mid
    _paper_order_ticket("Crypto", symbols, quotes)
    st.caption("Market provider: Binance public spot REST API. Prices and order book may change between refreshes; simulated orders are not sent to an exchange.")


def equity_trading_page() -> None:
    st.title("EQUITY ORDER DESK & PAPER TRADING")
    st.caption("Multi-market equity quote lookup and simulated order workflow. Live broker connections and real order routing require a supported broker adapter and separately configured credentials; neither is enabled here.")
    default = "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, AAPL, MSFT, NVDA"
    symbols = list(dict.fromkeys(s.strip().upper() for s in st.text_input("Equity symbols", default).split(",") if s.strip()))[:30]
    quotes = {}
    with st.spinner("Loading reference prices..."):
        for symbol in symbols:
            try:
                value = _equity_quote(symbol)
                if value is not None:
                    quotes[symbol] = value
            except Exception:
                continue
    if not quotes:
        st.warning("No equity reference prices are available from Yahoo Finance.")
        return
    table = pd.DataFrame([{"Symbol": k, "Reference price": v} for k,v in quotes.items()])
    st.dataframe(table, use_container_width=True, hide_index=True)
    _paper_order_ticket("Equity", list(quotes), quotes)
    st.caption("Provider: Yahoo Finance historical daily close as reference only. This is not a real-time consolidated quote or broker execution service.")


def paper_blotter_page() -> None:
    st.title("PAPER TRADING BLOTTER")
    try:
        frame = get_paper_orders()
    except (OSError, sqlite3.Error, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Paper ledger unavailable: {type(exc).__name__}")
        return
    if frame.empty:
        st.info("No paper orders have been recorded yet.")
        return
    st.caption(f"{len(frame)} simulated order(s) · SQLite paper ledger · no broker execution. Hosted filesystems may be ephemeral; set ULIL_PAPER_TRADING_DB to a persistent-disk path to retain orders across restarts.")
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button("EXPORT PAPER BLOTTER CSV", frame.to_csv(index=False).encode("utf-8"),
                       "ulil_paper_trading_blotter.csv", "text/csv")
    if st.button("CLEAR PAPER BLOTTER"):
        try:
            deleted = clear_paper_orders()
            st.session_state["ulil_paper_blotter"] = []
            st.success(f"Deleted {deleted} paper order(s).")
            st.rerun()
        except (OSError, sqlite3.Error) as exc:
            st.error(f"Could not clear paper ledger: {type(exc).__name__}")

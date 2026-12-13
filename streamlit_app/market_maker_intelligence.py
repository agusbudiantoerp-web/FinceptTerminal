from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

TRADE_REQUIRED = {"Timestamp", "Symbol", "Price", "Size"}
BOOK_BASE = {"Timestamp", "Symbol"}


def parse_trade_tape(upload) -> pd.DataFrame:
    frame = pd.read_csv(upload)
    if not frame.columns.is_unique:
        raise ValueError("Trade tape columns must be unique.")
    missing = TRADE_REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("Trade tape missing: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("Trade tape must contain at least one row.")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
    frame["Symbol"] = frame["Symbol"].astype("string").str.strip().str.upper()
    for col in ("Price", "Size"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[["Timestamp", "Symbol", "Price", "Size"]].isna().any().any():
        raise ValueError("Trade timestamps, symbols, prices and sizes must be populated.")
    if frame["Symbol"].eq("").any() or not np.isfinite(frame[["Price", "Size"]].to_numpy(dtype=float)).all():
        raise ValueError("Trade symbols must be nonempty and price/size values finite.")
    if (frame[["Price", "Size"]] <= 0).any().any():
        raise ValueError("Trade prices and sizes must be positive.")
    if "AggressorSide" in frame:
        frame["AggressorSide"] = frame["AggressorSide"].astype(str).str.upper().str.strip()
        frame["AggressorSide"] = frame["AggressorSide"].replace({"B": "BUY", "S": "SELL", "1": "BUY", "-1": "SELL"})
        frame.loc[~frame["AggressorSide"].isin(["BUY", "SELL"]), "AggressorSide"] = np.nan
    elif {"BidPrice", "AskPrice"}.issubset(frame.columns):
        frame["BidPrice"] = pd.to_numeric(frame["BidPrice"], errors="coerce")
        frame["AskPrice"] = pd.to_numeric(frame["AskPrice"], errors="coerce")
        mid = (frame["BidPrice"] + frame["AskPrice"]) / 2
        side = pd.Series(index=frame.index, dtype="object")
        side.loc[frame["Price"] >= mid] = "BUY"
        side.loc[frame["Price"] <= mid] = "SELL"
        frame["AggressorSide"] = side
    else:
        tick = np.sign(frame["Price"].diff())
        side = pd.Series(index=frame.index, dtype="object")
        side.loc[tick > 0] = "BUY"
        side.loc[tick < 0] = "SELL"
        frame["AggressorSide"] = side
        frame["AggressorMethod"] = "Tick rule proxy"
    frame = frame.sort_values("Timestamp").reset_index(drop=True)
    frame["Signed Volume"] = np.where(frame["AggressorSide"] == "BUY", frame["Size"],
                                np.where(frame["AggressorSide"] == "SELL", -frame["Size"], 0))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        frame["Notional"] = frame["Price"] * frame["Size"]
        frame["Cumulative Delta"] = frame["Signed Volume"].cumsum()
        frame["Trade VWAP"] = frame["Notional"].cumsum() / frame["Size"].cumsum()
    derived = frame[["Signed Volume", "Notional", "Cumulative Delta", "Trade VWAP"]].to_numpy(dtype=float)
    if not np.isfinite(derived).all():
        raise ValueError("Trade-flow notionals and cumulative metrics overflowed or are non-finite.")
    frame["Trade Direction"] = frame["AggressorSide"].fillna("UNKNOWN")
    return frame


def parse_l2_book(upload, levels: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(upload)
    available = []
    for level in range(1, 21):
        names = {f"{side}{field}{level}" for side in ("Bid", "Ask") for field in ("Price", "Size")}
        if names.issubset(frame.columns):
            available.append(level)
        elif any(name in frame.columns for name in names):
            raise ValueError(f"L2 level {level} is incomplete; each level needs Bid/Ask Price and Size.")
    if not frame.columns.is_unique:
        raise ValueError("L2 book columns must be unique.")
    if frame.empty:
        raise ValueError("L2 book must contain at least one snapshot.")
    if not available:
        raise ValueError("No complete Level-2 columns found. Provide BidPrice1, BidSize1, AskPrice1, AskSize1.")
    detected_levels = max(available)
    if available != list(range(1, detected_levels + 1)):
        raise ValueError("L2 levels must be continuous starting at level 1.")
    levels = detected_levels if levels is None else min(int(levels), detected_levels)
    required = BOOK_BASE | {f"{side}{field}{i}" for side in ("Bid", "Ask") for field in ("Price", "Size") for i in range(1, levels + 1)}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("L2 book missing: " + ", ".join(sorted(missing)))
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
    frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
    for col in required - BOOK_BASE:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["Timestamp", "Symbol", "BidPrice1", "AskPrice1"]).copy()
    for level in range(1, levels + 1):
        for side in ("Bid", "Ask"):
            price_col, size_col = f"{side}Price{level}", f"{side}Size{level}"
            one_missing = frame[price_col].isna() ^ frame[size_col].isna()
            if one_missing.any():
                raise ValueError(f"{side} level {level} has a price/size mismatch.")
            if (frame[size_col].dropna() < 0).any():
                raise ValueError(f"{side} level {level} size cannot be negative.")
            if (frame[price_col].dropna() <= 0).any():
                raise ValueError(f"{side} level {level} prices must be positive.")
    valid = (frame["BidPrice1"] > 0) & (frame["AskPrice1"] >= frame["BidPrice1"])
    for level in range(2, levels + 1):
        bid_prev, bid_now = frame[f"BidPrice{level-1}"], frame[f"BidPrice{level}"]
        ask_prev, ask_now = frame[f"AskPrice{level-1}"], frame[f"AskPrice{level}"]
        valid &= bid_now.isna() | bid_prev.isna() | (bid_now <= bid_prev)
        valid &= ask_now.isna() | ask_prev.isna() | (ask_now >= ask_prev)
    frame = frame[valid].copy()
    if frame.empty:
        raise ValueError("No valid, non-crossed and correctly ordered L2 snapshots.")
    frame["Mid"] = (frame["BidPrice1"] + frame["AskPrice1"]) / 2
    frame["Spread (bps)"] = (frame["AskPrice1"] - frame["BidPrice1"]) / frame["Mid"] * 10000
    bid_cols = [f"BidSize{i}" for i in range(1, levels + 1)]
    ask_cols = [f"AskSize{i}" for i in range(1, levels + 1)]
    frame["Bid Depth"] = frame[bid_cols].fillna(0).sum(axis=1)
    frame["Ask Depth"] = frame[ask_cols].fillna(0).sum(axis=1)
    total = frame["Bid Depth"] + frame["Ask Depth"]
    frame["Depth Imbalance"] = np.where(total > 0, (frame["Bid Depth"] - frame["Ask Depth"]) / total, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        frame["Bid Notional"] = sum(frame[f"BidPrice{i}"].fillna(0) * frame[f"BidSize{i}"].fillna(0) for i in range(1, levels + 1))
        frame["Ask Notional"] = sum(frame[f"AskPrice{i}"].fillna(0) * frame[f"AskSize{i}"].fillna(0) for i in range(1, levels + 1))
    depth_metrics = frame[["Bid Depth", "Ask Depth", "Bid Notional", "Ask Notional"]].to_numpy(dtype=float)
    if not np.isfinite(depth_metrics).all():
        raise ValueError("L2 depth or notional metrics overflowed or are non-finite.")
    bid_weighted = sum(frame[f"BidSize{i}"].fillna(0) / np.sqrt(i) for i in range(1, levels + 1))
    ask_weighted = sum(frame[f"AskSize{i}"].fillna(0) / np.sqrt(i) for i in range(1, levels + 1))
    weighted_total = bid_weighted + ask_weighted
    frame["Weighted Book Imbalance"] = np.where(
        weighted_total > 0, (bid_weighted - ask_weighted) / weighted_total, np.nan
    )
    frame["Book Microprice"] = np.where(
        total > 0,
        (frame["AskPrice1"] * frame["Bid Depth"] + frame["BidPrice1"] * frame["Ask Depth"]) / total,
        frame["Mid"],
    )
    depth_rows = []
    for _, row in frame.iterrows():
        for i in range(1, levels + 1):
            depth_rows.extend([
                {"Timestamp": row["Timestamp"], "Side": "Bid", "Level": i, "Price": row[f"BidPrice{i}"], "Size": row[f"BidSize{i}"]},
                {"Timestamp": row["Timestamp"], "Side": "Ask", "Level": i, "Price": row[f"AskPrice{i}"], "Size": row[f"AskSize{i}"]},
            ])
    return frame.sort_values("Timestamp").reset_index(drop=True), pd.DataFrame(depth_rows)


def flow_summary(trades: pd.DataFrame) -> dict:
    buy = float(trades.loc[trades["AggressorSide"] == "BUY", "Size"].sum())
    sell = float(trades.loc[trades["AggressorSide"] == "SELL", "Size"].sum())
    known = buy + sell
    return {
        "Buy Volume": buy, "Sell Volume": sell, "Net Delta": buy - sell,
        "Known-Side Imbalance": (buy - sell) / known if known else np.nan,
        "Buy Notional": float(trades.loc[trades["AggressorSide"] == "BUY", "Notional"].sum()),
        "Sell Notional": float(trades.loc[trades["AggressorSide"] == "SELL", "Notional"].sum()),
        "Trade Count": int(len(trades)),
        "Average Trade Size": float(trades["Size"].mean()),
        "Unknown-Side Trades": int(trades["AggressorSide"].isna().sum()),
    }



def simulate_book_sweep(depth: pd.DataFrame, side: str, quantity: float, mid_price: float) -> tuple[pd.DataFrame, dict]:
    """Walk displayed L2 levels to estimate a hypothetical market-order sweep."""
    side = str(side).upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError("Sweep side must be BUY or SELL.")
    if isinstance(quantity, (bool, np.bool_)) or isinstance(mid_price, (bool, np.bool_)):
        raise ValueError("Sweep quantity and mid price cannot be boolean.")
    try:
        quantity, mid_price = float(quantity), float(mid_price)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Sweep quantity and mid price must be finite positive numbers.") from exc
    if not np.isfinite([quantity, mid_price]).all() or quantity <= 0 or mid_price <= 0:
        raise ValueError("Sweep quantity and mid price must be finite positive numbers.")
    required = {"Side", "Level", "Price", "Size"}
    if not isinstance(depth, pd.DataFrame) or not depth.columns.is_unique or not required.issubset(depth.columns):
        raise ValueError("Depth input must be a dataframe with unique Side, Level, Price and Size columns.")
    levels = depth[depth["Side"].eq("Ask" if side == "BUY" else "Bid")].copy()
    levels = levels.dropna(subset=["Price", "Size", "Level"])
    if not levels.empty:
        numeric = levels[["Price", "Size", "Level"]].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError("Sweep depth levels must contain finite numeric prices, sizes and level identifiers.")
        if (numeric[["Price", "Size"]] <= 0).any().any() or (numeric["Level"] < 1).any():
            raise ValueError("Sweep depth prices, sizes and level identifiers must be positive.")
        levels[["Price", "Size", "Level"]] = numeric
    levels = levels[(levels["Price"] > 0) & (levels["Size"] > 0)]
    levels = levels.sort_values("Price", ascending=(side == "BUY"))
    remaining = float(quantity)
    fills = []
    for _, level in levels.iterrows():
        take = min(remaining, float(level["Size"]))
        if take <= 0:
            continue
        fills.append({
            "Side": side, "Level": int(level["Level"]), "Price": float(level["Price"]),
            "Displayed Size": float(level["Size"]), "Simulated Fill": take,
            "Notional": take * float(level["Price"]),
        })
        remaining -= take
        if remaining <= 1e-12:
            break
    result = pd.DataFrame(fills, columns=["Side", "Level", "Price", "Displayed Size", "Simulated Fill", "Notional"])
    filled = float(result["Simulated Fill"].sum()) if not result.empty else 0.0
    notional = float(result["Notional"].sum()) if not result.empty else 0.0
    if not np.isfinite([remaining, filled, notional]).all():
        raise ValueError("Book sweep quantity or notional calculation overflowed.")
    avg_price = notional / filled if filled else np.nan
    signed = 1.0 if side == "BUY" else -1.0
    summary = {
        "Requested Quantity": float(quantity), "Displayed Quantity Filled": filled,
        "Unfilled Quantity": max(remaining, 0.0), "Fill Rate (%)": filled / quantity * 100,
        "Book Sweep VWAP": avg_price,
        "Slippage vs Mid (bps)": (avg_price / mid_price - 1) * signed * 10000 if filled else np.nan,
        "Displayed Notional": notional,
    }
    return result, summary


def market_maker_quotes(mid: float, volatility_bps: float, inventory: float,
                        risk_aversion: float, base_half_spread_bps: float,
                        max_inventory: float) -> dict:
    values = np.asarray([mid, volatility_bps, inventory, risk_aversion, base_half_spread_bps, max_inventory], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Market-maker inputs must be finite numeric values.")
    if mid <= 0 or max_inventory <= 0 or volatility_bps < 0 or risk_aversion < 0 or base_half_spread_bps <= 0:
        raise ValueError("Mid/max inventory must be positive; volatility and risk aversion nonnegative; base half-spread positive.")
    inventory_ratio = float(np.clip(inventory / max_inventory, -1, 1))
    half = base_half_spread_bps + volatility_bps * 0.5
    reservation = mid * (1 - risk_aversion * inventory_ratio * 0.0001)
    bid = reservation * (1 - half / 10000)
    ask = reservation * (1 + half / 10000)
    result = {"Reservation Price": reservation, "Indicative Bid": bid, "Indicative Ask": ask,
              "Quoted Spread (bps)": (ask - bid) / reservation * 10000,
              "Inventory Skew (bps)": risk_aversion * inventory_ratio}
    if not np.isfinite(list(result.values())).all() or reservation <= 0 or bid <= 0 or ask <= bid:
        raise ValueError("Market-maker quote calculation produced invalid prices; reduce risk or spread inputs.")
    return result


def market_maker_intelligence_page():
    st.title("MARKET MAKER & TRADE FLOW INTELLIGENCE")
    st.caption("Trade-tape classification, cumulative volume delta, multi-level order-book pressure and inventory-aware indicative quoting.")
    trade_file = st.file_uploader("Trade tape CSV", type=["csv"], key="mm_trade")
    book_file = st.file_uploader("Optional Level-2 order book CSV (up to 20 levels)", type=["csv"], key="mm_l2")
    st.caption("Trade tape: Timestamp, Symbol, Price, Size; optional AggressorSide (BUY/SELL) or BidPrice/AskPrice. L2: Timestamp, Symbol, BidPrice1..N, BidSize1..N, AskPrice1..N, AskSize1..N (N up to 20).")
    if trade_file is None:
        st.info("Unggah trade tape untuk mengaktifkan trade-flow analytics.")
        return
    try:
        trades_all = parse_trade_tape(trade_file)
        symbols = sorted(trades_all["Symbol"].unique())
        symbol = st.selectbox("Instrument", symbols, key="mm_symbol")
        trades = trades_all[trades_all["Symbol"] == symbol].copy().sort_values("Timestamp")
        summary = flow_summary(trades)
        book = depth = None
        if book_file is not None:
            book_all, depth_all = parse_l2_book(book_file)
            book = book_all[book_all["Symbol"] == symbol].copy()
            depth = depth_all[depth_all["Timestamp"].isin(book["Timestamp"])].copy()
        st.markdown("### TRADE FLOW SNAPSHOT")
        cols = st.columns(5)
        cols[0].metric("BUY VOLUME", f"{summary['Buy Volume']:,.2f}")
        cols[1].metric("SELL VOLUME", f"{summary['Sell Volume']:,.2f}")
        cols[2].metric("CUMULATIVE DELTA", f"{summary['Net Delta']:,.2f}")
        cols[3].metric("FLOW IMBALANCE", f"{summary['Known-Side Imbalance']:.3f}" if np.isfinite(summary["Known-Side Imbalance"]) else "—")
        cols[4].metric("TRADE COUNT", f"{summary['Trade Count']:,}")
        tabs = st.tabs(["Trade Flow", "Level-2 Book", "Depth Sweep", "Market Maker Quoting", "Export"])
        with tabs[0]:
            chart = go.Figure()
            chart.add_trace(go.Scatter(x=trades["Timestamp"], y=trades["Cumulative Delta"], name="Cumulative Volume Delta", line=dict(width=2)))
            chart.add_trace(go.Scatter(x=trades["Timestamp"], y=trades["Trade VWAP"], name="Trade VWAP", yaxis="y2"))
            chart.update_layout(template="plotly_dark", title="Cumulative Delta & Trade VWAP",
                                yaxis=dict(title="Cumulative signed volume"),
                                yaxis2=dict(title="VWAP", overlaying="y", side="right"))
            st.plotly_chart(chart, use_container_width=True)
            st.plotly_chart(px.histogram(trades, x="Trade Direction", y="Size", color="Trade Direction",
                                         title="Aggressor-Side Volume", template="plotly_dark"), use_container_width=True)
            st.dataframe(trades.tail(500), use_container_width=True, hide_index=True)
            st.caption(f"Unknown-side trades: {summary['Unknown-Side Trades']}. Tick/midpoint classification is an estimate; explicit aggressor labels are preferred.")
        with tabs[1]:
            if book is None or book.empty:
                st.warning("Tidak ada L2 snapshot untuk simbol ini. Upload data lima level untuk depth ladder dan pressure.")
            else:
                latest = book.iloc[-1]
                a, b, c, d = st.columns(4)
                a.metric("BEST BID / ASK", f"{latest['BidPrice1']:,.4f} / {latest['AskPrice1']:,.4f}")
                b.metric("SPREAD", f"{latest['Spread (bps)']:.2f} bps")
                c.metric("TOTAL DEPTH", f"{latest['Bid Depth'] + latest['Ask Depth']:,.2f}")
                d.metric("BOOK IMBALANCE", f"{latest['Depth Imbalance']:.3f}")
                fig = px.bar(depth[depth["Timestamp"] == latest["Timestamp"]], x="Price", y="Size", color="Side",
                             orientation="h", title="Latest Level-2 Depth Ladder", template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
                st.plotly_chart(px.line(book, x="Timestamp", y=["Bid Depth", "Ask Depth", "Depth Imbalance"],
                                        title="Depth & Imbalance History", template="plotly_dark"), use_container_width=True)
                st.dataframe(book.tail(100), use_container_width=True, hide_index=True)
                st.caption(f"Detected {len([c for c in book.columns if c.startswith('BidPrice')])} book levels. Weighted imbalance gives nearer levels greater influence.")
        with tabs[2]:
            if book is None or book.empty or depth is None or depth.empty:
                st.info("Unggah snapshot L2 untuk menghitung sweep terhadap displayed depth.")
            else:
                latest = book.iloc[-1]
                latest_depth = depth[depth["Timestamp"] == latest["Timestamp"]]
                x, y = st.columns(2)
                sweep_side = x.selectbox("Aggressive order side", ["BUY", "SELL"], key="mm_sweep_side")
                sweep_qty = y.number_input("Parent quantity to sweep", min_value=0.000001, value=1000.0, step=100.0, key="mm_sweep_qty")
                if st.button("SIMULATE L2 BOOK SWEEP", key="mm_sweep_run", type="primary"):
                    try:
                        sweep, sweep_metrics = simulate_book_sweep(latest_depth, sweep_side, sweep_qty, float(latest["Mid"]))
                        st.session_state["mm_sweep_result"] = (sweep, sweep_metrics)
                    except ValueError as exc:
                        st.error(str(exc))
                if "mm_sweep_result" in st.session_state:
                    sweep, sweep_metrics = st.session_state["mm_sweep_result"]
                    a, b, c, d = st.columns(4)
                    a.metric("FILL RATE", f"{sweep_metrics['Fill Rate (%)']:.1f}%")
                    b.metric("BOOK SWEEP VWAP", f"{sweep_metrics['Book Sweep VWAP']:,.5f}" if pd.notna(sweep_metrics["Book Sweep VWAP"]) else "—")
                    c.metric("SLIPPAGE VS MID", f"{sweep_metrics['Slippage vs Mid (bps)']:.2f} bps" if pd.notna(sweep_metrics["Slippage vs Mid (bps)"]) else "—")
                    d.metric("UNFILLED", f"{sweep_metrics['Unfilled Quantity']:,.2f}")
                    st.dataframe(sweep, use_container_width=True, hide_index=True)
                    st.json(sweep_metrics)
                    st.caption("Displayed-book sweep is a snapshot-only estimate. It excludes hidden liquidity, queue priority, cancellations, latency, replenishment and market response; it is not an executable fill.")
        with tabs[3]:
            mid = float(book.iloc[-1]["Mid"]) if book is not None and not book.empty else float(trades["Price"].iloc[-1])
            vol = trades["Price"].pct_change().dropna().std() * 10000 if len(trades) > 2 else 0.0
            inv_col, risk_col, spread_col, max_col = st.columns(4)
            inventory = inv_col.number_input("Net inventory units", value=0.0, step=100.0)
            risk = risk_col.slider("Inventory risk aversion", 0.0, 10.0, 2.0, 0.25)
            base_spread = spread_col.number_input("Base half-spread (bps)", min_value=0.1, value=5.0, step=0.5)
            max_inv = max_col.number_input("Maximum inventory units", min_value=1.0, value=10000.0, step=500.0)
            q = market_maker_quotes(mid, vol, inventory, risk, base_spread, max_inv)
            a, b, c = st.columns(3)
            a.metric("INDICATIVE BID", f"{q['Indicative Bid']:,.5f}")
            b.metric("RESERVATION PRICE", f"{q['Reservation Price']:,.5f}")
            c.metric("INDICATIVE ASK", f"{q['Indicative Ask']:,.5f}")
            st.json(q)
            st.caption("Indicative quote model for research only. It does not connect to an exchange, submit orders, model queue priority or guarantee a market-making spread.")
        with tabs[4]:
            st.download_button("EXPORT TRADE FLOW", trades.to_csv(index=False).encode(), "ulil_trade_flow.csv", "text/csv")
            if book is not None and not book.empty:
                st.download_button("EXPORT L2 BOOK", book.to_csv(index=False).encode(), "ulil_l2_book.csv", "text/csv")
            st.json(summary)
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(str(exc))

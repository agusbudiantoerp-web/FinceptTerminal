from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

OHLCV_REQUIRED = {"Date", "Symbol", "Open", "High", "Low", "Close", "Volume"}
BOOK_REQUIRED = {"Timestamp", "Symbol", "BidPrice", "BidSize", "AskPrice", "AskSize"}


def parse_ohlcv(upload) -> pd.DataFrame:
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Cannot read OHLCV CSV: {exc}") from exc
    missing = OHLCV_REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("Missing OHLCV columns: " + ", ".join(sorted(missing)))
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    if frame["Symbol"].isna().any():
        raise ValueError("OHLCV Symbol values must be populated.")
    frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    numeric = ["Open", "High", "Low", "Close", "Volume"]
    if frame.empty:
        raise ValueError("OHLCV CSV contains no data rows.")
    if frame["Date"].isna().any() or frame[numeric].isna().any().any():
        raise ValueError("OHLCV dates and numeric fields must be valid.")
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV numeric fields must be finite.")
    if frame["Symbol"].eq("").any():
        raise ValueError("OHLCV Symbol values must be populated.")
    invalid = (
        (frame[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (frame["Volume"] <= 0)
        | (frame["High"] < frame[["Open", "Close", "Low"]].max(axis=1))
        | (frame["Low"] > frame[["Open", "Close", "High"]].min(axis=1))
    )
    if invalid.any():
        raise ValueError("OHLCV contains non-positive prices/volume or inconsistent high/low values.")
    if frame.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Duplicate Symbol/Date OHLCV bars are not allowed.")
    return frame.sort_values(["Symbol", "Date"]).reset_index(drop=True)


def parse_orderbook(upload) -> pd.DataFrame:
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Cannot read order-book CSV: {exc}") from exc
    missing = BOOK_REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("Missing order-book columns: " + ", ".join(sorted(missing)))
    if frame["Symbol"].isna().any():
        raise ValueError("Order-book Symbol values must be populated.")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
    frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
    for col in ("BidPrice", "BidSize", "AskPrice", "AskSize"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    numeric = ["BidPrice", "BidSize", "AskPrice", "AskSize"]
    if frame.empty:
        raise ValueError("Order-book CSV contains no data rows.")
    if frame["Timestamp"].isna().any() or frame[numeric].isna().any().any():
        raise ValueError("Order-book timestamps and numeric fields must be valid.")
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Order-book numeric fields must be finite.")
    if frame["Symbol"].eq("").any():
        raise ValueError("Order-book Symbol values must be populated.")
    if (frame[["BidPrice", "AskPrice"]] <= 0).any().any() or (frame[["BidSize", "AskSize"]] < 0).any().any():
        raise ValueError("Bid/ask prices must be positive and sizes non-negative.")
    if (frame["AskPrice"] < frame["BidPrice"]).any():
        raise ValueError("Crossed order-book snapshots are not allowed.")
    if frame.duplicated(["Symbol", "Timestamp"]).any():
        raise ValueError("Duplicate Symbol/Timestamp order-book snapshots are not allowed.")
    if frame.empty:
        raise ValueError("No valid non-crossed order-book snapshots.")
    frame["MidPrice"] = frame["BidPrice"] / 2 + frame["AskPrice"] / 2
    frame["Spread"] = frame["AskPrice"] - frame["BidPrice"]
    frame["Spread (bps)"] = frame["Spread"] / frame["MidPrice"] * 10000
    total = frame["BidSize"] + frame["AskSize"]
    if not np.isfinite(frame[["MidPrice", "Spread", "Spread (bps)"]].to_numpy(dtype=float)).all() or not np.isfinite(total).all():
        raise ValueError("Derived order-book spread and depth must remain finite.")
    frame["Top Imbalance"] = np.where(total > 0, (frame["BidSize"] - frame["AskSize"]) / total, np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        frame["Microprice"] = np.where(
            total > 0,
            frame["AskPrice"] * (frame["BidSize"] / total) + frame["BidPrice"] * (frame["AskSize"] / total),
            frame["MidPrice"],
        )
    frame["Top Depth"] = total
    with np.errstate(over="ignore", invalid="ignore"):
        frame["Bid Notional"] = frame["BidPrice"] * frame["BidSize"]
        frame["Ask Notional"] = frame["AskPrice"] * frame["AskSize"]
        frame["Depth Notional"] = frame["Bid Notional"] / 2 + frame["Ask Notional"] / 2
    depth_scale = np.maximum(frame["Bid Notional"], frame["Ask Notional"])
    bid_scaled = np.divide(frame["Bid Notional"], depth_scale, out=np.zeros(len(frame)), where=depth_scale > 0)
    ask_scaled = np.divide(frame["Ask Notional"], depth_scale, out=np.zeros(len(frame)), where=depth_scale > 0)
    frame["Depth Imbalance"] = np.where(
        depth_scale > 0,
        (bid_scaled - ask_scaled) / (bid_scaled + ask_scaled),
        np.nan,
    )
    frame = frame.sort_values(["Symbol", "Timestamp"]).reset_index(drop=True)
    frame["Mid Return (bps)"] = frame.groupby("Symbol", sort=False)["MidPrice"].pct_change() * 10000
    frame["Spread Percentile"] = frame.groupby("Symbol", sort=False)["Spread (bps)"].rank(pct=True) * 100
    derived = ["Microprice", "Top Depth", "Bid Notional", "Ask Notional", "Depth Notional"]
    if (not np.isfinite(frame[derived].to_numpy(dtype=float)).all()
            or not np.isfinite(frame.loc[total > 0, "Top Imbalance"].to_numpy(dtype=float)).all()
            or not np.isfinite(frame.loc[frame["Depth Notional"] > 0, "Depth Imbalance"].to_numpy(dtype=float)).all()):
        raise ValueError("Derived order-book imbalance, microprice and depth must remain finite.")
    return frame



TRADE_REQUIRED = {"Timestamp", "Symbol", "Price", "Size", "Side"}



DEPTH_LEVEL_REQUIRED = {"Timestamp", "Symbol", "Side", "Level", "Price", "Size"}


def parse_orderbook_ladder(upload) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse explicit level-by-level snapshots; never synthesize missing depth."""
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Cannot read depth-ladder CSV: {exc}") from exc
    missing = DEPTH_LEVEL_REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("Missing depth-ladder columns: " + ", ".join(sorted(missing)))
    if frame.empty or frame[["Symbol", "Side"]].isna().any().any():
        raise ValueError("Depth-ladder CSV requires rows with populated Symbol and Side.")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
    frame["Side"] = frame["Side"].astype(str).str.strip().str.upper()
    for column in ("Level", "Price", "Size"):
        if pd.api.types.is_bool_dtype(frame[column]):
            raise ValueError("Depth-ladder numeric fields cannot be boolean.")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    numeric = frame[["Level", "Price", "Size"]].to_numpy(dtype=float)
    if frame["Timestamp"].isna().any() or frame["Symbol"].eq("").any() or not np.isfinite(numeric).all():
        raise ValueError("Depth-ladder timestamps and fields must be finite and valid.")
    if not frame["Side"].isin(["BID", "ASK"]).all():
        raise ValueError("Depth-ladder Side must contain only BID or ASK.")
    if ((frame["Level"] < 1).any() or (frame["Level"] % 1 != 0).any()
            or (frame["Price"] <= 0).any() or (frame["Size"] < 0).any()):
        raise ValueError("Depth-ladder levels must be positive integers, prices positive and sizes non-negative.")
    frame["Level"] = frame["Level"].astype(int)
    key = ["Symbol", "Timestamp", "Side", "Level"]
    if frame.duplicated(key).any():
        raise ValueError("Duplicate depth-ladder side/level within a snapshot is not allowed.")
    frame["Notional"] = frame["Price"] * frame["Size"]
    if not np.isfinite(frame["Notional"].to_numpy(dtype=float)).all():
        raise ValueError("Depth-ladder notional overflowed.")
    frame = frame.sort_values(["Symbol", "Timestamp", "Side", "Level"]).reset_index(drop=True)
    summaries = []
    for (symbol, timestamp), snapshot in frame.groupby(["Symbol", "Timestamp"], sort=True):
        bid = snapshot[snapshot["Side"].eq("BID")].sort_values("Level")
        ask = snapshot[snapshot["Side"].eq("ASK")].sort_values("Level")
        if bid.empty or ask.empty:
            raise ValueError("Each depth-ladder snapshot must include both BID and ASK levels.")
        if bid["Level"].tolist() != list(range(1, len(bid) + 1)) or ask["Level"].tolist() != list(range(1, len(ask) + 1)):
            raise ValueError("Depth-ladder levels must be contiguous from level 1 on each side.")
        if (bid["Price"].diff().dropna() > 0).any() or (ask["Price"].diff().dropna() < 0).any():
            raise ValueError("Depth-ladder prices must descend on BID and ascend on ASK.")
        best_bid, best_ask = float(bid.iloc[0]["Price"]), float(ask.iloc[0]["Price"])
        if best_ask < best_bid:
            raise ValueError("Crossed depth-ladder snapshots are not allowed.")
        bid_size, ask_size = float(bid["Size"].sum()), float(ask["Size"].sum())
        bid_notional, ask_notional = float(bid["Notional"].sum()), float(ask["Notional"].sum())
        top_bid_size, top_ask_size = float(bid.iloc[0]["Size"]), float(ask.iloc[0]["Size"])
        mid = best_bid / 2 + best_ask / 2
        total_notional = bid_notional + ask_notional
        top_size = top_bid_size + top_ask_size
        derived_snapshot = [best_bid, best_ask, mid, (best_ask - best_bid) / mid * 10000,
                            bid_size, ask_size, bid_notional, ask_notional, total_notional]
        if not np.isfinite(derived_snapshot).all():
            raise ValueError("Depth-ladder aggregate metrics overflowed.")
        if total_notional > 0 and not np.isfinite((bid_notional - ask_notional) / total_notional):
            raise ValueError("Depth-ladder imbalance calculation overflowed.")
        summaries.append({
            "Symbol": symbol, "Timestamp": timestamp, "Best Bid": best_bid, "Best Ask": best_ask,
            "MidPrice": mid, "Spread": best_ask - best_bid,
            "Spread (bps)": (best_ask - best_bid) / mid * 10000,
            "Bid Depth": bid_size, "Ask Depth": ask_size,
            "Total Depth": bid_size + ask_size,
            "Bid Notional": bid_notional, "Ask Notional": ask_notional,
            "Total Depth Notional": bid_notional + ask_notional,
            "Depth Imbalance": (bid_notional - ask_notional) / total_notional if total_notional else np.nan,
            "Microprice": (best_ask * top_bid_size + best_bid * top_ask_size) / top_size
                          if top_size else mid,
            "Bid Levels": len(bid), "Ask Levels": len(ask),
        })
    summary = pd.DataFrame(summaries)
    enriched = frame.merge(summary, on=["Symbol", "Timestamp"], how="left", validate="many_to_one")
    enriched["Cumulative Depth"] = enriched.groupby(["Symbol", "Timestamp", "Side"], sort=False)["Size"].cumsum()
    enriched["Cumulative Notional"] = enriched.groupby(["Symbol", "Timestamp", "Side"], sort=False)["Notional"].cumsum()
    cumulative = enriched[["Cumulative Depth", "Cumulative Notional"]].to_numpy(dtype=float)
    if not np.isfinite(cumulative).all():
        raise ValueError("Depth-ladder cumulative depth calculation overflowed.")
    return enriched, summary


def parse_trade_prints(upload) -> pd.DataFrame:
    """Validate user-supplied executed trade prints and derive signed flow diagnostics."""
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Cannot read trade-print CSV: {exc}") from exc
    missing = TRADE_REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("Missing trade-print columns: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("Trade-print CSV contains no data rows.")
    if frame["Symbol"].isna().any() or frame["Side"].isna().any():
        raise ValueError("Trade-print Symbol and Side values must be populated.")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
    frame["Side"] = frame["Side"].astype(str).str.strip().str.upper()
    for column in ("Price", "Size"):
        if pd.api.types.is_bool_dtype(frame[column]):
            raise ValueError("Trade-print Price and Size cannot be boolean.")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if (frame["Timestamp"].isna().any() or frame[["Price", "Size"]].isna().any().any()
            or not np.isfinite(frame[["Price", "Size"]].to_numpy(dtype=float)).all()):
        raise ValueError("Trade-print timestamps and numeric fields must be finite and valid.")
    if frame["Symbol"].eq("").any() or frame["Side"].eq("").any():
        raise ValueError("Trade-print Symbol and Side values must be populated.")
    if not frame["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Trade-print Side must contain only BUY or SELL.")
    if (frame["Price"] <= 0).any() or (frame["Size"] <= 0).any():
        raise ValueError("Trade-print Price and Size must be positive.")
    with np.errstate(over="ignore", invalid="ignore"):
        frame["Notional"] = frame["Price"] * frame["Size"]
    if not np.isfinite(frame["Notional"].to_numpy(dtype=float)).all():
        raise ValueError("Trade-print notional overflowed.")
    frame["Signed Size"] = np.where(frame["Side"].eq("BUY"), frame["Size"], -frame["Size"])
    frame["Signed Notional"] = np.where(frame["Side"].eq("BUY"), frame["Notional"], -frame["Notional"])
    frame = frame.sort_values(["Symbol", "Timestamp"], kind="stable").reset_index(drop=True)
    frame["Cumulative Volume Delta"] = frame.groupby("Symbol", sort=False)["Signed Size"].cumsum()
    frame["Cumulative Signed Notional"] = frame.groupby("Symbol", sort=False)["Signed Notional"].cumsum()
    frame["Trade VWAP"] = (
        frame.groupby("Symbol", sort=False)["Notional"].cumsum()
        / frame.groupby("Symbol", sort=False)["Size"].cumsum()
    )
    if not np.isfinite(frame[["Signed Size", "Signed Notional", "Cumulative Volume Delta",
                              "Cumulative Signed Notional", "Trade VWAP"]].to_numpy(dtype=float)).all():
        raise ValueError("Trade-flow derived metrics overflowed.")
    return frame


def trade_flow_metrics(trades: pd.DataFrame, window: int = 50) -> tuple[pd.DataFrame, dict]:
    """Aggregate signed trade flow; requires actual aggressor-side labels supplied by user."""
    if not isinstance(trades, pd.DataFrame) or trades.empty or trades.columns.has_duplicates:
        raise ValueError("Trade prints must be a non-empty DataFrame with unique columns.")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1 or window > 10000:
        raise ValueError("Trade-flow rolling window must be an integer between 1 and 10000.")
    required = TRADE_REQUIRED | {"Notional", "Signed Size", "Signed Notional"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError("Trade-flow data missing: " + ", ".join(sorted(missing)))
    data = trades.copy().sort_values(["Timestamp", "Symbol"], kind="stable")
    for column in ("Price", "Size", "Notional", "Signed Size", "Signed Notional"):
        if pd.api.types.is_bool_dtype(data[column]):
            raise ValueError("Trade-flow numeric fields cannot be boolean.")
        data[column] = pd.to_numeric(data[column], errors="coerce")
    numeric = data[["Price", "Size", "Notional", "Signed Size", "Signed Notional"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (data[["Price", "Size", "Notional"]] <= 0).any().any():
        raise ValueError("Trade-flow numeric fields must be finite and positive.")
    data["Signed Volume Imbalance"] = (
        data["Signed Size"].rolling(window, min_periods=1).sum()
        / data["Size"].rolling(window, min_periods=1).sum()
    )
    data["Signed Notional Imbalance"] = (
        data["Signed Notional"].rolling(window, min_periods=1).sum()
        / data["Notional"].rolling(window, min_periods=1).sum()
    )
    buys = data[data["Side"].eq("BUY")]
    sells = data[data["Side"].eq("SELL")]
    total_size = float(data["Size"].sum())
    total_notional = float(data["Notional"].sum())
    if not np.isfinite([total_size, total_notional]).all():
        raise ValueError("Trade-flow aggregation overflowed.")
    metrics = {
        "Trade Count": int(len(data)),
        "Buy Volume": float(buys["Size"].sum()),
        "Sell Volume": float(sells["Size"].sum()),
        "Net Aggressive Volume": float(data["Signed Size"].sum()),
        "Buy Notional": float(buys["Notional"].sum()),
        "Sell Notional": float(sells["Notional"].sum()),
        "Net Aggressive Notional": float(data["Signed Notional"].sum()),
        "Volume Imbalance (%)": float(data["Signed Size"].sum() / total_size * 100) if total_size else np.nan,
        "Notional Imbalance (%)": float(data["Signed Notional"].sum() / total_notional * 100) if total_notional else np.nan,
        "Trade VWAP": float(data["Notional"].sum() / total_size) if total_size else np.nan,
        "Average Trade Size": float(total_size / len(data)),
    }
    return data, metrics


def microstructure_metrics(bars: pd.DataFrame, bins: int = 40) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not isinstance(bars, pd.DataFrame) or bars.empty or bars.columns.has_duplicates:
        raise ValueError("OHLCV bars must be a non-empty DataFrame with unique columns.")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2 or bins > 500:
        raise ValueError("Volume profile bins must be an integer between 2 and 500.")
    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError("Missing microstructure fields: " + ", ".join(sorted(missing)))
    numeric = ["Open", "High", "Low", "Close", "Volume"]
    if any(pd.api.types.is_bool_dtype(bars[col]) for col in numeric):
        raise ValueError("Microstructure OHLCV numeric fields cannot be boolean.")
    data = bars.copy()
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    values = data[numeric].to_numpy(dtype=float)
    if (data[numeric].isna().any().any() or not np.isfinite(values).all()
            or (data[["Open", "High", "Low", "Close"]] <= 0).any().any()
            or (data["Volume"] < 0).any()):
        raise ValueError("Microstructure OHLCV inputs must be finite with positive prices and non-negative volume.")
    if ((data["High"] < data[["Open", "Close", "Low"]].max(axis=1)).any()
            or (data["Low"] > data[["Open", "Close", "High"]].min(axis=1)).any()):
        raise ValueError("Microstructure OHLCV high/low range is inconsistent.")
    data = data.sort_values("Date").copy()
    if data["Date"].isna().any() or data["Date"].duplicated().any():
        raise ValueError("Microstructure dates must be valid and unique.")
    data["Return"] = data["Close"].pct_change()
    data["Dollar Volume"] = data["Close"] * data["Volume"]
    if not np.isfinite(data["Dollar Volume"].to_numpy(dtype=float)).all():
        raise ValueError("Dollar volume calculation overflowed; check price and volume scales.")
    data["Amihud"] = data["Return"].abs() / data["Dollar Volume"].replace(0, np.nan)
    data["True Range"] = pd.concat([
        data["High"] - data["Low"],
        (data["High"] - data["Close"].shift()).abs(),
        (data["Low"] - data["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    data["Range (%)"] = (data["High"] - data["Low"]) / data["Close"] * 100
    data["Parkinson Variance"] = (np.log(data["High"] / data["Low"]) ** 2) / (4 * np.log(2))
    data["Garman-Klass Variance"] = (
        0.5 * np.log(data["High"] / data["Low"]) ** 2
        - (2 * np.log(2) - 1) * np.log(data["Close"] / data["Open"]) ** 2
    ).clip(lower=0)
    data["Realized Vol (%)"] = data["Return"].rolling(20, min_periods=5).std() * np.sqrt(252) * 100
    data["Volume MA20"] = data["Volume"].rolling(20, min_periods=5).mean()
    data["Volume Spike"] = data["Volume"] / data["Volume MA20"].replace(0, np.nan)
    data["VWAP Proxy"] = (data["Close"] * data["Volume"]).cumsum() / data["Volume"].cumsum()
    data["VWAP Deviation (%)"] = (data["Close"] / data["VWAP Proxy"] - 1) * 100
    data["Amihud (1e6)"] = data["Amihud"] * 1e6

    typical = (data["High"] + data["Low"] + data["Close"]) / 3
    low, high = float(typical.min()), float(typical.max())
    if high == low:
        edges = np.linspace(low * 0.999, high * 1.001, bins + 1)
    else:
        edges = np.linspace(low, high, bins + 1)
    bucket = pd.cut(typical, bins=edges, include_lowest=True, duplicates="drop")
    profile = pd.DataFrame({"Price Bin": bucket, "Volume": data["Volume"].values,
                            "Dollar Volume": data["Dollar Volume"].values})
    profile = profile.groupby("Price Bin", observed=False).sum().reset_index()
    profile["Price Mid"] = profile["Price Bin"].map(lambda x: (x.left + x.right) / 2 if pd.notna(x) else np.nan)
    profile = profile.dropna(subset=["Price Mid"]).sort_values("Price Mid")
    total_volume = float(profile["Volume"].sum())
    profile["Volume Share (%)"] = profile["Volume"] / total_volume * 100 if total_volume else 0
    poc = float(profile.loc[profile["Volume"].idxmax(), "Price Mid"]) if not profile.empty else np.nan
    dollar_volume = data["Dollar Volume"].replace(0, np.nan)
    amihud = float(data["Amihud"].replace([np.inf, -np.inf], np.nan).dropna().mean())
    rv = float(data["Return"].std() * np.sqrt(252) * 100) if data["Return"].count() > 1 else np.nan
    metrics = {
        "Last Price": float(data["Close"].iloc[-1]),
        "Average Daily Dollar Volume": float(dollar_volume.mean()),
        "Amihud (1e6)": amihud * 1e6 if np.isfinite(amihud) else np.nan,
        "Realized Volatility (%)": rv,
        "Latest Intraday Range (%)": float(data["Range (%)"].iloc[-1]),
        "Average Intraday Range (%)": float(data["Range (%)"].mean()),
        "Volume POC": poc,
        "Volume Concentration (%)": float(profile["Volume Share (%)"].max()) if not profile.empty else np.nan,
        "Average Volume Spike": float(data["Volume Spike"].replace([np.inf, -np.inf], np.nan).mean()),
    }
    return data, profile, metrics


def liquidity_stress(book: pd.DataFrame | None, bars: pd.DataFrame, order_notional: float,
                     spread_shock: float, impact_coefficient: float) -> pd.DataFrame:
    assumptions = [order_notional, spread_shock, impact_coefficient]
    if (any(isinstance(value, (bool, np.bool_)) for value in assumptions)
            or not np.isfinite(assumptions).all()
            or order_notional < 0 or spread_shock < 0 or impact_coefficient < 0):
        raise ValueError("Liquidity stress assumptions must be finite numeric values and non-negative.")
    if (not isinstance(bars, pd.DataFrame) or bars.empty or bars.columns.has_duplicates
            or not {"Close", "Volume"}.issubset(bars.columns)):
        raise ValueError("Liquidity stress requires non-empty OHLCV bars with unique columns and Close/Volume.")
    if any(pd.api.types.is_bool_dtype(bars[col]) for col in ("Close", "Volume")):
        raise ValueError("Liquidity stress Close and Volume fields cannot be boolean.")
    close_volume = bars[["Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    cv = close_volume.to_numpy(dtype=float)
    if (close_volume.isna().any().any() or not np.isfinite(cv).all()
            or (close_volume["Close"] <= 0).any() or (close_volume["Volume"] < 0).any()):
        raise ValueError("Liquidity stress Close must be positive and Volume non-negative finite numeric data.")
    with np.errstate(over="ignore", invalid="ignore"):
        dollar_values = close_volume["Close"] * close_volume["Volume"]
    if not np.isfinite(dollar_values.to_numpy(dtype=float)).all():
        raise ValueError("Average daily dollar volume overflowed.")
    avg_dv = float(dollar_values.replace(0, np.nan).mean())
    if book is not None and not book.empty:
        required_book = ["Spread (bps)", "Top Depth", "Depth Notional"]
        if (not isinstance(book, pd.DataFrame) or book.columns.has_duplicates
                or not set(required_book).issubset(book.columns)):
            raise ValueError("Order-book stress input is missing unique validated spread/depth fields.")
        if any(pd.api.types.is_bool_dtype(book[col]) for col in required_book):
            raise ValueError("Order-book stress fields cannot be boolean.")
        book_numeric = book[required_book].apply(pd.to_numeric, errors="coerce")
        book_values = book_numeric.to_numpy(dtype=float)
        if (book_numeric.isna().any().any() or not np.isfinite(book_values).all()
                or (book_numeric < 0).any().any()):
            raise ValueError("Order-book stress inputs must be finite numeric and non-negative.")
        spread_bps = float(book_numeric["Spread (bps)"].median())
        depth = float(book_numeric["Top Depth"].median())
        depth_notional = float(book_numeric["Depth Notional"].median())
    else:
        spread_bps, depth, depth_notional = np.nan, np.nan, np.nan
    participation = order_notional / avg_dv if avg_dv > 0 else np.nan
    rows = []
    for label, shock in [("Base", 1.0), ("Moderate", 1.5), ("Severe", 2.5), ("Extreme", 4.0)]:
        spread_component = spread_bps * spread_shock * shock if np.isfinite(spread_bps) else np.nan
        impact = impact_coefficient * np.sqrt(max(participation * shock, 0)) * 10000 if np.isfinite(participation) else np.nan
        rows.append({
            "Scenario": label, "Spread Cost (bps)": spread_component,
            "Impact Estimate (bps)": impact,
            "Total Cost Estimate (bps)": spread_component + impact if np.isfinite(spread_component) and np.isfinite(impact) else np.nan,
            "Order / Avg Daily Value (%)": participation * shock * 100 if np.isfinite(participation) else np.nan,
            "Top Depth Units (median)": depth, "Top Depth Notional": depth_notional,
        })
    result = pd.DataFrame(rows)
    derived = ["Spread Cost (bps)", "Impact Estimate (bps)", "Total Cost Estimate (bps)",
               "Order / Avg Daily Value (%)", "Top Depth Units (median)", "Top Depth Notional"]
    values = result[derived].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Liquidity stress output overflowed; reduce order size or stress assumptions.")
    return result


@st.cache_data(ttl=60, show_spinner=False)
def fetch_yahoo_ohlcv(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Fetch public Yahoo Finance OHLCV bars; this is not an exchange-grade feed."""
    symbol = str(symbol).strip().upper()
    if not symbol:
        raise ValueError("Masukkan simbol Yahoo Finance yang valid.")
    frame = yf.download(
        tickers=symbol, period=period, interval=interval, auto_adjust=False,
        actions=False, progress=False, threads=False, timeout=25,
    )
    if frame is None or frame.empty:
        raise ValueError(f"Yahoo Finance tidak mengembalikan data untuk {symbol}.")
    if isinstance(frame.columns, pd.MultiIndex):
        # yfinance versions may return either (field, ticker) or (ticker, field).
        if symbol in frame.columns.get_level_values(-1):
            frame = frame.xs(symbol, axis=1, level=-1)
        elif symbol in frame.columns.get_level_values(0):
            frame = frame.xs(symbol, axis=1, level=0)
        else:
            frame.columns = [str(col[0]) for col in frame.columns]
    frame = frame.reset_index()
    date_col = "Datetime" if "Datetime" in frame.columns else "Date" if "Date" in frame.columns else frame.columns[0]
    frame = frame.rename(columns={date_col: "Date"})
    frame["Symbol"] = symbol
    required = ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError("Kolom OHLCV Yahoo tidak lengkap: " + ", ".join(sorted(missing)))
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=required)
    frame = frame[(frame["Open"] > 0) & (frame["High"] >= frame["Low"]) &
                  (frame["Close"] > 0) & (frame["Volume"] >= 0)]
    if frame.empty:
        raise ValueError(f"Tidak ada bar OHLCV valid untuk {symbol}.")
    return frame.sort_values("Date").reset_index(drop=True)


def market_microstructure_page():
    st.title("MARKET MICROSTRUCTURE & LIQUIDITY INTELLIGENCE")
    st.caption("Order-book diagnostics, volume-at-price, liquidity proxies, realized volatility and scenario-based market-impact research.")
    data_mode = st.radio(
        "OHLCV DATA SOURCE", ["Yahoo Finance", "Upload CSV"],
        horizontal=True, key="micro_data_mode",
    )
    bars_upload = None
    if data_mode == "Yahoo Finance":
        a, b, c = st.columns([1.5, 1, 1])
        with a:
            yahoo_symbol = st.text_input("Yahoo symbol", value="BBCA.JK", key="micro_yahoo_symbol").strip().upper()
        with b:
            period = st.selectbox("History", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3, key="micro_yahoo_period")
        with c:
            interval = st.selectbox("Bar interval", ["1d", "1h", "30m", "15m", "5m", "1m"], index=0, key="micro_yahoo_interval")
        if interval == "1m" and period not in ["1d", "5d", "7d"]:
            st.info("Yahoo Finance membatasi histori interval 1 menit; histori otomatis dibatasi ke 7 hari.")
            period = "7d"
        elif interval in ["5m", "15m", "30m", "1h"] and period in ["2y", "5y"]:
            st.info("Untuk interval intraday, histori dibatasi; periode otomatis disesuaikan menjadi 60 hari.")
            period = "60d"
    else:
        bars_upload = st.file_uploader("Upload OHLCV bars CSV", type=["csv"], key="micro_ohlcv")
    book_upload = st.file_uploader("Upload optional top-of-book snapshots CSV", type=["csv"], key="micro_book")
    depth_upload = st.file_uploader("Upload optional multi-level depth ladder CSV", type=["csv"], key="micro_depth")
    trades_upload = st.file_uploader("Upload optional executed trade prints CSV", type=["csv"], key="micro_trades")
    st.caption("CSV OHLCV: Date, Symbol, Open, High, Low, Close, Volume. Top-of-book: Timestamp, Symbol, BidPrice, BidSize, AskPrice, AskSize. Multi-level depth: Timestamp, Symbol, Side (BID/ASK), Level, Price, Size. Trade prints: Timestamp, Symbol, Price, Size, Side (BUY/SELL).")
    if data_mode == "Upload CSV" and bars_upload is None:
        st.info("Unggah OHLCV CSV atau pilih Yahoo Finance untuk memulai. Tanpa snapshot bid/ask, depth dan spread aktual tidak tersedia.")
        return
    try:
        if data_mode == "Yahoo Finance":
            with st.spinner(f"Mengambil OHLCV {yahoo_symbol} dari Yahoo Finance…"):
                all_bars = fetch_yahoo_ohlcv(yahoo_symbol, period, interval)
        else:
            all_bars = parse_ohlcv(bars_upload)
        symbols = sorted(all_bars["Symbol"].unique())
        selected = st.selectbox("Instrument", symbols, key="micro_symbol")
        bars = all_bars[all_bars["Symbol"] == selected].sort_values("Date").reset_index(drop=True)
        book = None
        if book_upload is not None:
            all_book = parse_orderbook(book_upload)
            if selected in set(all_book["Symbol"]):
                book = all_book[all_book["Symbol"] == selected].copy()
            else:
                st.warning("Snapshot order book tidak memuat simbol terpilih; panel order book dinonaktifkan.")
        depth_ladder = None
        depth_summary = None
        if depth_upload is not None:
            all_depth, all_depth_summary = parse_orderbook_ladder(depth_upload)
            if selected in set(all_depth["Symbol"]):
                depth_ladder = all_depth[all_depth["Symbol"] == selected].copy()
                depth_summary = all_depth_summary[all_depth_summary["Symbol"] == selected].copy()
            else:
                st.warning("Depth ladder tidak memuat simbol terpilih; panel multi-level depth dinonaktifkan.")
        trades = None
        if trades_upload is not None:
            all_trades = parse_trade_prints(trades_upload)
            if selected in set(all_trades["Symbol"]):
                trades = all_trades[all_trades["Symbol"] == selected].copy()
            else:
                st.warning("Trade prints tidak memuat simbol terpilih; panel trade flow dinonaktifkan.")
        data, profile, m = microstructure_metrics(bars, bins=st.slider("Volume profile price bins", 10, 100, 40, 5))
        st.markdown("### MICROSTRUCTURE SNAPSHOT")
        cols = st.columns(5)
        cols[0].metric("LAST PRICE", f"{m['Last Price']:,.4f}")
        cols[1].metric("REALIZED VOL (ANN.)", f"{m['Realized Volatility (%)']:.2f}%" if np.isfinite(m["Realized Volatility (%)"]) else "—")
        cols[2].metric("AMIHUD (×1e6)", f"{m['Amihud (1e6)']:.4f}" if np.isfinite(m["Amihud (1e6)"]) else "—")
        cols[3].metric("AVG DAILY $ VALUE", f"{m['Average Daily Dollar Volume']:,.0f}")
        cols[4].metric("LATEST RANGE", f"{m['Latest Intraday Range (%)']:.2f}%")
        tabs = st.tabs(["Order Book", "Trade Flow", "Volume Profile", "Liquidity & Volatility", "Stress & Impact", "Data Export"])
        with tabs[0]:
            if depth_ladder is not None and not depth_ladder.empty:
                latest_depth = depth_summary.iloc[-1]
                dcols = st.columns(5)
                dcols[0].metric("BEST BID", f"{latest_depth['Best Bid']:,.5f}")
                dcols[1].metric("BEST ASK", f"{latest_depth['Best Ask']:,.5f}")
                dcols[2].metric("MULTI-LEVEL SPREAD", f"{latest_depth['Spread (bps)']:.2f} bps")
                dcols[3].metric("TOTAL DISPLAYED DEPTH", f"{latest_depth['Total Depth']:,.2f}")
                dcols[4].metric("DEPTH IMBALANCE", f"{latest_depth['Depth Imbalance']:.3f}" if np.isfinite(latest_depth["Depth Imbalance"]) else "—")
                st.metric("LEVEL-1 MICROPRICE", f"{latest_depth['Microprice']:,.5f}",
                          f"Mid {latest_depth['MidPrice']:,.5f}")
                selected_ts = st.selectbox("Depth snapshot", depth_summary["Timestamp"].astype(str).tolist(),
                                           index=len(depth_summary)-1, key="micro_depth_snapshot")
                snapshot = depth_ladder[depth_ladder["Timestamp"].astype(str) == selected_ts].copy()
                bid_side = snapshot[snapshot["Side"].eq("BID")].sort_values("Level")
                ask_side = snapshot[snapshot["Side"].eq("ASK")].sort_values("Level")
                depth_fig = go.Figure()
                depth_fig.add_trace(go.Scatter(x=bid_side["Price"], y=bid_side["Cumulative Depth"],
                                               mode="lines+markers", name="Bid cumulative depth",
                                               fill="tozeroy"))
                depth_fig.add_trace(go.Scatter(x=ask_side["Price"], y=ask_side["Cumulative Depth"],
                                               mode="lines+markers", name="Ask cumulative depth",
                                               fill="tozeroy"))
                depth_fig.update_layout(template="plotly_dark", title="Multi-Level Order Book Depth Ladder",
                                        xaxis_title="Price", yaxis_title="Cumulative displayed size")
                st.plotly_chart(depth_fig, use_container_width=True)
                st.dataframe(snapshot[["Side", "Level", "Price", "Size", "Notional",
                                       "Cumulative Depth", "Cumulative Notional"]],
                             use_container_width=True, hide_index=True)
                st.download_button("EXPORT MULTI-LEVEL DEPTH CSV",
                                   depth_ladder.to_csv(index=False).encode("utf-8"),
                                   "ulil_multi_level_depth.csv", "text/csv")
                st.caption("Depth is only the explicitly uploaded snapshot. It is not a live exchange feed; cumulative depth does not imply executable liquidity.")
            if book is None or book.empty:
                if depth_ladder is None or depth_ladder.empty:
                    st.warning("Order book tidak tersedia. Unggah snapshot top-of-book atau multi-level depth untuk spread dan depth aktual.")
            else:
                latest = book.iloc[-1]
                a, b, c, d, e = st.columns(5)
                a.metric("BID–ASK SPREAD", f"{latest['Spread']:,.5f}")
                b.metric("RELATIVE SPREAD", f"{latest['Spread (bps)']:.2f} bps")
                c.metric("TOP DEPTH", f"{latest['Top Depth']:,.2f}")
                d.metric("TOP SIZE IMBALANCE", f"{latest['Top Imbalance']:.3f}" if np.isfinite(latest["Top Imbalance"]) else "—")
                e.metric("NOTIONAL DEPTH IMBALANCE", f"{latest['Depth Imbalance']:.3f}" if np.isfinite(latest["Depth Imbalance"]) else "—")
                st.metric("MICROPRICE", f"{latest['Microprice']:,.5f}", f"Mid {latest['MidPrice']:,.5f}")
                st.caption(f"Bid notional {latest['Bid Notional']:,.2f} · Ask notional {latest['Ask Notional']:,.2f} · Quote mid move {latest['Mid Return (bps)']:.2f} bps · Spread percentile {latest['Spread Percentile']:.1f}%")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=book["Timestamp"], y=book["Spread (bps)"], name="Spread (bps)"))
                fig.add_trace(go.Scatter(x=book["Timestamp"], y=book["Top Imbalance"], name="Top imbalance", yaxis="y2"))
                fig.update_layout(template="plotly_dark", title="Quoted Spread & Top-of-Book Imbalance",
                                  yaxis=dict(title="Spread (bps)"), yaxis2=dict(title="Imbalance", overlaying="y", side="right"))
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(book.tail(100), use_container_width=True, hide_index=True)
                st.caption("Top-of-book imbalance is a snapshot depth imbalance proxy, not signed trade flow. Multi-level depth requires level-by-level book data.")
        with tabs[1]:
            if trades is None or trades.empty:
                st.warning("Trade prints tidak tersedia. Unggah data eksekusi dengan label aggressor BUY/SELL untuk Cumulative Volume Delta dan signed flow.")
            else:
                window = st.slider("Rolling trade-flow window (prints)", 5, 500, 50, 5,
                                   key="micro_trade_flow_window")
                flow, flow_metrics = trade_flow_metrics(trades, window=window)
                kpis = st.columns(5)
                kpis[0].metric("TRADE COUNT", f"{flow_metrics['Trade Count']:,}")
                kpis[1].metric("BUY VOLUME", f"{flow_metrics['Buy Volume']:,.2f}")
                kpis[2].metric("SELL VOLUME", f"{flow_metrics['Sell Volume']:,.2f}")
                kpis[3].metric("NET AGGRESSIVE VOLUME", f"{flow_metrics['Net Aggressive Volume']:,.2f}")
                kpis[4].metric("VOLUME IMBALANCE", f"{flow_metrics['Volume Imbalance (%)']:.2f}%")
                st.metric("TRADE VWAP", f"{flow_metrics['Trade VWAP']:,.5f}",
                          f"Notional imbalance {flow_metrics['Notional Imbalance (%)']:.2f}%")
                flow_fig = go.Figure()
                flow_fig.add_trace(go.Scatter(x=flow["Timestamp"], y=flow["Cumulative Volume Delta"],
                                              name="Cumulative Volume Delta", mode="lines"))
                flow_fig.add_trace(go.Scatter(x=flow["Timestamp"], y=flow["Signed Volume Imbalance"],
                                              name="Rolling signed volume imbalance", yaxis="y2", mode="lines"))
                flow_fig.update_layout(template="plotly_dark", title="Aggressor-Side Flow & Cumulative Volume Delta",
                                       yaxis=dict(title="Cumulative signed volume"),
                                       yaxis2=dict(title="Rolling imbalance", overlaying="y", side="right"))
                st.plotly_chart(flow_fig, use_container_width=True)
                st.dataframe(flow.tail(250), use_container_width=True, hide_index=True)
                st.download_button("EXPORT SIGNED TRADE FLOW CSV", flow.to_csv(index=False).encode("utf-8"),
                                   "ulil_signed_trade_flow.csv", "text/csv")
                st.caption("BUY/SELL aggressor labels are taken from the supplied trade data. No tick-rule inference or fabricated trade direction is applied.")
        with tabs[2]:
            fig = px.bar(profile, x="Price Mid", y="Volume", orientation="v", title="Volume Profile — Volume by Typical-Price Bucket", template="plotly_dark")
            fig.add_vline(x=m["Volume POC"], line_dash="dash", annotation_text="POC")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(profile.sort_values("Volume", ascending=False), use_container_width=True, hide_index=True)
            st.metric("VOLUME POINT OF CONTROL", f"{m['Volume POC']:,.4f}")
            st.caption("OHLCV volume is assigned to each bar's typical price (H+L+C)/3; this is an approximation, not trade-by-trade volume-at-price.")
        with tabs[3]:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=data["Date"], y=data["Realized Vol (%)"], name="20-bar realized vol (ann.)"))
            fig.add_trace(go.Scatter(x=data["Date"], y=data["Range (%)"], name="Intraday high-low range (%)", yaxis="y2"))
            fig.update_layout(template="plotly_dark", title="Realized Volatility & Intraday Range",
                              yaxis=dict(title="Annualized volatility (%)"), yaxis2=dict(title="Range (%)", overlaying="y", side="right"))
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(data[["Date", "Close", "Return", "Range (%)", "True Range", "Realized Vol (%)",
                               "Parkinson Variance", "Garman-Klass Variance", "Amihud (1e6)",
                               "Volume Spike", "VWAP Proxy", "VWAP Deviation (%)"]].tail(250),
                         use_container_width=True, hide_index=True)
            st.caption("Amihud is mean absolute return divided by dollar volume. Realized volatility is close-to-close rolling standard deviation annualized with 252 periods; use intraday bars to obtain intraday realized volatility.")
        with tabs[4]:
            x, y, z = st.columns(3)
            with x:
                order_notional = st.number_input("Hypothetical parent order notional", min_value=0.0, value=10000000.0, step=1000000.0)
            with y:
                spread_shock = st.number_input("Spread multiplier", min_value=0.1, value=1.0, step=0.1)
            with z:
                impact_coeff = st.number_input("Impact coefficient (bps)", min_value=0.0, value=8.0, step=0.5)
            stress = liquidity_stress(book, bars, order_notional, spread_shock, impact_coeff)
            st.dataframe(stress, use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(stress, x="Scenario", y="Total Cost Estimate (bps)", title="Illustrative Liquidity Stress Cost", template="plotly_dark"), use_container_width=True)
            st.caption("Scenario impact is a transparent square-root participation sensitivity against average observed daily dollar volume, not calibrated market impact or executable cost.")
        with tabs[5]:
            st.download_button("EXPORT MICROSTRUCTURE METRICS", data.to_csv(index=False).encode("utf-8"), "ulil_microstructure_metrics.csv", "text/csv")
            st.download_button("EXPORT VOLUME PROFILE", profile.to_csv(index=False).encode("utf-8"), "ulil_volume_profile.csv", "text/csv")
            if book is not None:
                st.download_button("EXPORT ORDER BOOK DIAGNOSTICS", book.to_csv(index=False).encode("utf-8"), "ulil_orderbook_diagnostics.csv", "text/csv")
            st.json(m)
    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))

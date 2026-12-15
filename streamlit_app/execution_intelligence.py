from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


REQUIRED = {"Date", "Symbol", "Open", "High", "Low", "Close", "Volume"}


def parse_ohlcv(upload) -> pd.DataFrame:
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Cannot read OHLCV CSV: {exc}") from exc
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("Missing OHLCV columns: " + ", ".join(sorted(missing)))
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=list(REQUIRED))
    numeric = frame[["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=float)
    frame = frame[np.isfinite(numeric).all(axis=1)]
    frame = frame[
        (frame["Symbol"] != "") &
        (frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1) &
        (frame["Volume"] > 0) &
        (frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1)) &
        (frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1))
    ]
    if frame.empty:
        raise ValueError("No valid OHLCV rows after validation.")
    return frame.sort_values(["Symbol", "Date"]).reset_index(drop=True)



@st.cache_data(ttl=60, show_spinner=False)
def fetch_execution_ohlcv(symbol: str, period: str, interval: str) -> pd.DataFrame:
    symbol = str(symbol).strip().upper()
    if not symbol:
        raise ValueError("Masukkan simbol Yahoo Finance.")
    frame = yf.download(
        tickers=symbol, period=period, interval=interval, auto_adjust=False,
        actions=False, progress=False, threads=False, timeout=25,
    )
    if frame is None or frame.empty:
        raise ValueError(f"Yahoo Finance tidak mengembalikan OHLCV untuk {symbol}.")
    if isinstance(frame.columns, pd.MultiIndex):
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
        raise ValueError("Kolom OHLCV tidak lengkap: " + ", ".join(sorted(missing)))
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=required)
    frame = frame[(frame["Open"] > 0) & (frame["Close"] > 0) & (frame["Volume"] > 0) &
                  (frame["High"] >= frame["Low"]) &
                  (frame["High"] >= frame[["Open", "Close"]].max(axis=1)) &
                  (frame["Low"] <= frame[["Open", "Close"]].min(axis=1))]
    if frame.empty:
        raise ValueError(f"Tidak ada OHLCV valid untuk {symbol}.")
    return frame.sort_values("Date").reset_index(drop=True)


def _numeric_parameter(value, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be numeric, not boolean.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be numeric.") from exc
    if not np.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    return result


def build_execution_schedule(market: pd.DataFrame, side: str, quantity: float,
                             algorithm: str, participation: float = 0.10,
                             half_spread_bps: float = 2.0,
                             impact_bps: float = 5.0) -> pd.DataFrame:
    side = str(side).strip().upper()
    algorithm = str(algorithm).strip().upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError("Side must be BUY or SELL.")
    if algorithm not in {"TWAP", "VWAP", "POV"}:
        raise ValueError("Algorithm must be TWAP, VWAP or POV.")
    quantity = _numeric_parameter(quantity, "Quantity")
    participation = _numeric_parameter(participation, "Participation")
    half_spread_bps = _numeric_parameter(half_spread_bps, "Half-spread")
    impact_bps = _numeric_parameter(impact_bps, "Impact coefficient")
    if quantity <= 0 or not isinstance(market, pd.DataFrame) or market.empty:
        raise ValueError("Quantity and market data must be finite, positive and non-empty.")
    if not np.isfinite(participation) or not 0 < participation <= 1:
        raise ValueError("Participation must be finite and between 0 and 1.")
    if not np.isfinite(half_spread_bps) or half_spread_bps < 0 or not np.isfinite(impact_bps) or impact_bps < 0:
        raise ValueError("Spread and impact assumptions must be finite and non-negative.")
    missing = {"Date", "Close", "Volume"}.difference(market.columns)
    if missing:
        raise ValueError("Market bars missing columns: " + ", ".join(sorted(missing)))
    bars = market.copy()
    bars["Date"] = pd.to_datetime(bars["Date"], errors="coerce", utc=True)
    bars["Close"] = pd.to_numeric(bars["Close"], errors="coerce")
    bars["Volume"] = pd.to_numeric(bars["Volume"], errors="coerce")
    numeric_bars = bars[["Close", "Volume"]].to_numpy(dtype=float)
    if (bars["Date"].isna().any() or not np.isfinite(numeric_bars).all()
            or (bars[["Close", "Volume"]] <= 0).any().any()):
        raise ValueError("Market dates must be valid and Close/Volume finite and positive.")
    if bars["Date"].duplicated().any():
        raise ValueError("Market bars must have unique timestamps; aggregate duplicate bars first.")
    bars = bars.sort_values("Date").reset_index(drop=True)
    volumes = bars["Volume"].astype(float).to_numpy()
    total_volume = float(volumes.sum())
    if not np.isfinite(total_volume) or total_volume <= 0:
        raise ValueError("Total market volume must be finite and positive.")
    if algorithm == "VWAP" and (not np.isfinite(quantity * volumes).all()):
        raise ValueError("VWAP allocation overflowed; reduce order quantity or use scaled volume data.")
    if algorithm == "TWAP":
        targets = np.full(len(bars), quantity / len(bars))
    elif algorithm == "VWAP":
        targets = quantity * volumes / total_volume
    else:
        targets = volumes * participation
    remaining = float(quantity)
    signed = 1.0 if side == "BUY" else -1.0
    rows = []
    for i, row in bars.iterrows():
        desired = float(targets[i])
        fill_qty = min(remaining, desired)
        if algorithm == "POV":
            fill_qty = min(fill_qty, float(row["Volume"]) * participation)
        if fill_qty <= 0:
            continue
        participation_actual = fill_qty / float(row["Volume"])
        # Transparent illustrative impact model; not an exchange fill model.
        with np.errstate(over="ignore", invalid="ignore"):
            impact = impact_bps * np.sqrt(max(participation_actual, 0.0))
            total_adjustment = (half_spread_bps + impact) / 10000.0
            fill_price = float(row["Close"]) * (1.0 + signed * total_adjustment)
            notional = fill_qty * fill_price
        if not np.isfinite([impact, total_adjustment, fill_price, notional]).all() or fill_price <= 0:
            raise ValueError("Execution impact model produced non-finite or non-positive prices/notional.")
        rows.append({
            "Date": row["Date"], "Side": side, "Algorithm": algorithm,
            "Market Close": float(row["Close"]), "Bar Volume": float(row["Volume"]),
            "Target Qty": desired, "Filled Qty": fill_qty,
            "Remaining Qty": max(remaining - fill_qty, 0.0),
            "Participation (%)": participation_actual * 100,
            "Spread Cost (bps)": half_spread_bps, "Impact Estimate (bps)": impact,
            "Simulated Fill Price": fill_price,
            "Notional": notional,
        })
        remaining -= fill_qty
        if remaining <= 1e-9:
            break
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No executable simulated quantity in supplied bars.")
    output_numeric = result[["Filled Qty", "Simulated Fill Price", "Notional"]].to_numpy(dtype=float)
    if not np.isfinite(output_numeric).all():
        raise ValueError("Execution simulation produced non-finite quantities or prices.")
    result.attrs["unfilled_qty"] = max(remaining, 0.0)
    result.attrs["requested_qty"] = float(quantity)
    result.attrs["arrival_price"] = float(bars.iloc[0]["Close"])
    result.attrs["side"] = side
    return result


def execution_summary(schedule: pd.DataFrame) -> dict:
    filled = float(schedule["Filled Qty"].sum())
    notional = float(schedule["Notional"].sum())
    avg = notional / filled if filled else np.nan
    arrival = float(schedule.attrs.get("arrival_price", schedule.iloc[0]["Market Close"]))
    side = schedule.attrs.get("side", schedule.iloc[0]["Side"])
    signed_slippage = (avg / arrival - 1.0) * (1 if side == "BUY" else -1) * 10000
    requested = float(schedule.attrs.get("requested_qty", filled))
    unfilled = float(schedule.attrs.get("unfilled_qty", max(requested - filled, 0)))
    required = {"Market Close", "Bar Volume", "Filled Qty", "Spread Cost (bps)", "Impact Estimate (bps)"}
    missing = required.difference(schedule.columns)
    if missing:
        raise ValueError("Execution schedule missing diagnostics: " + ", ".join(sorted(missing)))
    market_close = pd.to_numeric(schedule["Market Close"], errors="coerce").to_numpy(dtype=float)
    bar_volume = pd.to_numeric(schedule["Bar Volume"], errors="coerce").to_numpy(dtype=float)
    fill_qty = pd.to_numeric(schedule["Filled Qty"], errors="coerce").to_numpy(dtype=float)
    spread_bps = pd.to_numeric(schedule["Spread Cost (bps)"], errors="coerce").to_numpy(dtype=float)
    impact_bps = pd.to_numeric(schedule["Impact Estimate (bps)"], errors="coerce").to_numpy(dtype=float)
    diagnostics = np.column_stack([market_close, bar_volume, fill_qty, spread_bps, impact_bps])
    if not np.isfinite(diagnostics).all() or (market_close <= 0).any() or (bar_volume <= 0).any() or (fill_qty < 0).any():
        raise ValueError("Execution schedule diagnostics must be finite with positive market prices/volume and non-negative fills.")
    window_volume = float(bar_volume.sum())
    market_close_vwap = float(np.average(market_close, weights=bar_volume)) if window_volume > 0 else np.nan
    signed_vwap_slippage = (avg / market_close_vwap - 1.0) * (1 if side == "BUY" else -1) * 10000
    with np.errstate(over="ignore", invalid="ignore"):
        spread_cost = float(np.sum(market_close * fill_qty * spread_bps / 10000))
        impact_cost = float(np.sum(market_close * fill_qty * impact_bps / 10000))
    if not np.isfinite([market_close_vwap, signed_vwap_slippage, spread_cost, impact_cost]).all():
        raise ValueError("Execution schedule cost diagnostics overflowed or are non-finite.")
    return {
        "Requested Qty": requested, "Filled Qty": filled, "Unfilled Qty": unfilled,
        "Fill Rate (%)": filled / requested * 100 if requested else 0.0,
        "Arrival Price": arrival, "Average Fill Price": avg,
        "Implementation Shortfall (bps)": signed_slippage,
        "Execution-Window Close-Volume VWAP Proxy": market_close_vwap,
        "Slippage vs Close-Volume VWAP Proxy (bps)": signed_vwap_slippage,
        "Estimated Spread Cost": spread_cost,
        "Estimated Market Impact Cost": impact_cost,
        "Estimated Execution Cost": abs(avg - arrival) * filled,
        "Average Participation (%)": float(np.average(schedule["Participation (%)"], weights=schedule["Filled Qty"])),
        "Executed Notional": notional,
    }


def parse_fills(upload) -> pd.DataFrame:
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Cannot read fills CSV: {exc}") from exc
    required = {"OrderID", "Symbol", "Side", "Quantity", "ArrivalPrice", "FillPrice", "FilledQuantity"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing fill columns: " + ", ".join(sorted(missing)))
    if frame[["OrderID", "Symbol", "Side"]].isna().any().any():
        raise ValueError("OrderID, Symbol and Side must be populated.")
    frame["OrderID"] = frame["OrderID"].astype(str).str.strip()
    frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
    frame["Side"] = frame["Side"].astype(str).str.strip().str.upper()
    for col in ("Quantity", "ArrivalPrice", "FillPrice", "FilledQuantity"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    # Optional benchmarks are only calculated when supplied by the execution source.
    for col in ("DecisionPrice", "VWAPPrice", "ClosePrice"):
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
            if frame[col].isna().any() or not np.isfinite(frame[col].to_numpy(dtype=float)).all() or (frame[col] <= 0).any():
                raise ValueError(f"{col} must contain finite positive benchmark prices when supplied.")
    if "Fees" not in frame:
        frame["Fees"] = 0.0
    else:
        frame["Fees"] = pd.to_numeric(frame["Fees"], errors="coerce")
    numeric = ["Quantity", "ArrivalPrice", "FillPrice", "FilledQuantity", "Fees"]
    if frame[["OrderID", "Symbol", "Side"]].isna().any().any() or frame[["OrderID", "Symbol"]].eq("").any().any():
        raise ValueError("OrderID and Symbol must be populated.")
    if frame[numeric].isna().any().any() or not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Fill quantities, prices and fees must be finite numeric values.")
    if not frame["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Side must be BUY or SELL.")
    if (frame[["Quantity", "ArrivalPrice", "FillPrice", "FilledQuantity"]] <= 0).any().any():
        raise ValueError("Order quantity, fill quantity and prices must be positive.")
    if (frame["Fees"] < 0).any():
        raise ValueError("Fees cannot be negative.")
    grouped = frame.groupby(["OrderID", "Symbol", "Side"], dropna=False)
    for key, group in grouped:
        if group["Quantity"].nunique() != 1 or group["ArrivalPrice"].nunique() != 1:
            raise ValueError(f"Order-level quantity and arrival price must be consistent: {key}.")
        if group["FilledQuantity"].sum() > group["Quantity"].iloc[0] + 1e-9:
            raise ValueError(f"Aggregate fills exceed parent order quantity: {key}.")
    sign = np.where(frame["Side"].eq("BUY"), 1.0, -1.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        frame["Slippage (bps)"] = (frame["FillPrice"] / frame["ArrivalPrice"] - 1) * sign * 10000
        frame["Shortfall"] = (frame["FillPrice"] - frame["ArrivalPrice"]) * sign * frame["FilledQuantity"]
        frame["Fill Rate (%)"] = frame["FilledQuantity"] / frame["Quantity"] * 100
    derived_columns = ["Slippage (bps)", "Shortfall", "Fill Rate (%)"]
    for benchmark, label in (("DecisionPrice", "Decision"), ("VWAPPrice", "Market VWAP"), ("ClosePrice", "Market Close")):
        if benchmark in frame:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                frame[f"{label} Shortfall"] = (frame["FillPrice"] - frame[benchmark]) * sign * frame["FilledQuantity"]
                frame[f"{label} Slippage (bps)"] = (frame["FillPrice"] / frame[benchmark] - 1) * sign * 10000
            derived_columns.extend([f"{label} Shortfall", f"{label} Slippage (bps)"])
    derived = frame[derived_columns].to_numpy(dtype=float)
    if not np.isfinite(derived).all():
        raise ValueError("Derived fill slippage, shortfall and fill-rate values must be finite.")
    return frame


def summarize_fills(fills: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fill-level TCA into parent-order metrics using filled-quantity weights."""
    required = {"OrderID", "Symbol", "Side", "Quantity", "ArrivalPrice", "FillPrice", "FilledQuantity", "Shortfall", "Fees"}
    missing = required.difference(fills.columns)
    if missing:
        raise ValueError("Missing normalized fill columns: " + ", ".join(sorted(missing)))
    rows = []
    for (order_id, symbol, side), group in fills.groupby(["OrderID", "Symbol", "Side"], sort=True):
        order_qty = float(group["Quantity"].iloc[0])
        filled_qty = float(group["FilledQuantity"].sum())
        arrival = float(group["ArrivalPrice"].iloc[0])
        if not np.isfinite([order_qty, filled_qty, arrival]).all() or order_qty <= 0 or filled_qty <= 0 or arrival <= 0:
            raise ValueError(f"Order quantities and arrival price must be finite and positive: {order_id}.")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            weighted_notional = float((group["FillPrice"] * group["FilledQuantity"]).sum())
            avg_fill = weighted_notional / filled_qty
            shortfall = float(group["Shortfall"].sum())
            fees = float(group["Fees"].sum())
            fill_rate = filled_qty / order_qty * 100
            slippage_bps = shortfall / (arrival * filled_qty) * 10000
            all_in = shortfall + fees
            all_in_bps = all_in / (arrival * filled_qty) * 10000
        derived = [weighted_notional, avg_fill, shortfall, fees, fill_rate, slippage_bps, all_in, all_in_bps]
        benchmark_metrics = {}
        for benchmark, label in (("DecisionPrice", "Decision"), ("VWAPPrice", "Market VWAP"), ("ClosePrice", "Market Close")):
            if benchmark in group:
                benchmark_values = group[benchmark].to_numpy(dtype=float)
                benchmark_notional = float(np.sum(benchmark_values * group["FilledQuantity"].to_numpy(dtype=float)))
                benchmark_avg = benchmark_notional / filled_qty
                benchmark_shortfall = float(group[f"{label} Shortfall"].sum())
                benchmark_bps = benchmark_shortfall / benchmark_notional * 10000
                benchmark_all_in_bps = (benchmark_shortfall + fees) / benchmark_notional * 10000
                benchmark_metrics[f"{label} Benchmark Price"] = benchmark_avg
                benchmark_metrics[f"{label} Shortfall"] = benchmark_shortfall
                benchmark_metrics[f"{label} Slippage (bps)"] = benchmark_bps
                benchmark_metrics[f"{label} All-in (bps)"] = benchmark_all_in_bps
                derived.extend([benchmark_notional, benchmark_avg, benchmark_shortfall, benchmark_bps, benchmark_all_in_bps])
        if not np.isfinite(derived).all():
            raise ValueError(f"Aggregated TCA metrics overflowed or are non-finite: {order_id}.")
        rows.append({
            "OrderID": order_id, "Symbol": symbol, "Side": side,
            "Order Qty": order_qty, "Filled Qty": filled_qty,
            "Unfilled Qty": max(order_qty - filled_qty, 0.0),
            "Fill Rate (%)": fill_rate,
            "Arrival Price": arrival, "Average Fill Price": avg_fill,
            "Implementation Shortfall": shortfall,
            "Slippage (bps)": slippage_bps,
            "Fees": fees,
            "All-in Shortfall": all_in,
            "All-in Shortfall (bps)": all_in_bps,
            "Fill Count": len(group),
            **benchmark_metrics,
            "Venues": ", ".join(sorted(set(group["Venue"].dropna().astype(str)))) if "Venue" in group else "",
            "Algorithms": ", ".join(sorted(set(group["Algo"].dropna().astype(str)))) if "Algo" in group else "",
        })
    return pd.DataFrame(rows)




def summarize_execution_quality(fills: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Attribute normalized execution fills to venue or algorithm without double-counting parent orders."""
    if dimension not in {"Venue", "Algo"}:
        raise ValueError("Execution quality dimension must be Venue or Algo.")
    required = {"OrderID", "ArrivalPrice", "FilledQuantity", "Shortfall", "Fees", "FillPrice"}
    missing = required.difference(fills.columns)
    if missing or dimension not in fills.columns:
        missing = missing | ({dimension} if dimension not in fills.columns else set())
        raise ValueError("Missing execution quality columns: " + ", ".join(sorted(missing)))
    frame = fills.copy()
    labels = frame[dimension].fillna("").astype(str).str.strip()
    frame["Attribution"] = labels.mask(labels.eq(""), "UNSPECIFIED")
    numeric_columns = ["ArrivalPrice", "FilledQuantity", "Shortfall", "Fees", "FillPrice"]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    numeric = frame[numeric_columns].to_numpy(dtype=float)
    if (frame["OrderID"].isna().any() or frame["OrderID"].astype(str).str.strip().eq("").any()
            or not np.isfinite(numeric).all() or (frame["ArrivalPrice"] <= 0).any()
            or (frame["FilledQuantity"] <= 0).any() or (frame["Fees"] < 0).any()):
        raise ValueError("Execution quality inputs must have valid order IDs, finite values, positive prices/fills and non-negative fees.")
    rows = []
    for label, group in frame.groupby("Attribution", sort=True):
        filled = group["FilledQuantity"].to_numpy(dtype=float)
        arrival = group["ArrivalPrice"].to_numpy(dtype=float)
        fill_price = group["FillPrice"].to_numpy(dtype=float)
        shortfall = float(group["Shortfall"].sum())
        fees = float(group["Fees"].sum())
        denominator = float(np.sum(arrival * filled))
        notional = float(np.sum(fill_price * filled))
        if not np.isfinite([shortfall, fees, denominator, notional]).all() or denominator <= 0:
            raise ValueError(f"Execution quality aggregation produced non-finite or invalid totals: {label}.")
        all_in = shortfall + fees
        rows.append({
            dimension: label,
            "Parent Orders": int(group["OrderID"].nunique()),
            "Fill Records": int(len(group)),
            "Filled Quantity": float(filled.sum()),
            "Executed Notional": notional,
            "Average Fill Price": notional / float(filled.sum()),
            "Implementation Shortfall": shortfall,
            "Slippage (bps)": shortfall / denominator * 10000,
            "Fees": fees,
            "All-in Shortfall": all_in,
            "All-in Shortfall (bps)": all_in / denominator * 10000,
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        total_notional = float(result["Executed Notional"].sum())
        total_fills = int(result["Fill Records"].sum())
        positive_cost = float(result["All-in Shortfall"].clip(lower=0).sum())
        if not np.isfinite([total_notional, positive_cost]).all() or total_notional <= 0:
            raise ValueError("Execution quality share denominators must be finite and positive.")
        result["Executed Notional Share (%)"] = result["Executed Notional"] / total_notional * 100
        result["Fill Record Share (%)"] = result["Fill Records"] / total_fills * 100
        result["Fee Rate (bps)"] = result["Fees"] / (
            result["Executed Notional"] / result["Average Fill Price"] * result["Average Fill Price"]
        ) * 10000
        result["All-in Cost per Parent Order"] = result["All-in Shortfall"] / result["Parent Orders"]
        result["Positive Cost Contribution (%)"] = (
            result["All-in Shortfall"].clip(lower=0) / positive_cost * 100
            if positive_cost > 0 else np.nan
        )
        numeric = result.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        finite_columns = [c for c in result.select_dtypes(include=[np.number]).columns
                          if c != "Positive Cost Contribution (%)"]
        if not np.isfinite(result[finite_columns].to_numpy(dtype=float)).all():
            raise ValueError("Execution quality output contains non-finite metrics.")
        if not np.isfinite(numeric[:, :]).all():
            # Positive cost contribution is intentionally undefined when no group has positive cost.
            allowed = result["Positive Cost Contribution (%)"].isna()
            if not (np.isfinite(numeric).all() or allowed.any()):
                raise ValueError("Execution quality output contains non-finite metrics.")
    return result.sort_values(["Slippage (bps)", "Parent Orders"], ascending=[False, False]).reset_index(drop=True)


def summarize_execution_timing(fills: pd.DataFrame, bucket: str = "Hour") -> pd.DataFrame:
    """Summarize fill quality by UTC execution-time bucket; requires source timestamps."""
    if bucket not in {"Hour", "Weekday", "Date"}:
        raise ValueError("Timing bucket must be Hour, Weekday or Date.")
    required = {"Timestamp", "OrderID", "Side", "ArrivalPrice", "FilledQuantity", "Shortfall", "Fees"}
    missing = required.difference(fills.columns)
    if missing:
        raise ValueError("Missing execution timing columns: " + ", ".join(sorted(missing)))
    frame = fills.copy()
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    if frame["Timestamp"].isna().any():
        raise ValueError("Execution timestamps must be valid; values are interpreted in UTC.")
    if not frame["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Execution timing Side must be BUY or SELL.")
    numeric_cols = ["ArrivalPrice", "FilledQuantity", "Shortfall", "Fees"]
    frame[numeric_cols] = frame[numeric_cols].apply(pd.to_numeric, errors="coerce")
    values = frame[numeric_cols].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (frame["ArrivalPrice"] <= 0).any()
            or (frame["FilledQuantity"] <= 0).any() or (frame["Fees"] < 0).any()):
        raise ValueError("Execution timing prices, quantities and costs must be finite and valid.")
    if bucket == "Hour":
        frame["Time Bucket"] = frame["Timestamp"].dt.strftime("%H:00 UTC")
        order = [f"{hour:02d}:00 UTC" for hour in range(24)]
    elif bucket == "Weekday":
        frame["Time Bucket"] = frame["Timestamp"].dt.day_name()
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    else:
        frame["Time Bucket"] = frame["Timestamp"].dt.strftime("%Y-%m-%d")
        order = sorted(frame["Time Bucket"].unique())
    frame["Arrival Notional"] = frame["ArrivalPrice"] * frame["FilledQuantity"]
    frame["Executed Notional"] = frame["FillPrice"] * frame["FilledQuantity"] if "FillPrice" in frame else frame["Arrival Notional"] + frame["Shortfall"] * np.where(frame["Side"].eq("BUY"), 1.0, -1.0)
    rows = []
    for (period, side), group in frame.groupby(["Time Bucket", "Side"], sort=False):
        denominator = float(group["Arrival Notional"].sum())
        filled = float(group["FilledQuantity"].sum())
        shortfall = float(group["Shortfall"].sum())
        fees = float(group["Fees"].sum())
        notional = float(group["Executed Notional"].sum())
        metrics = [denominator, filled, shortfall, fees, notional]
        if not np.isfinite(metrics).all() or denominator <= 0 or filled <= 0:
            raise ValueError(f"Execution timing aggregation is invalid for {period} {side}.")
        rows.append({"Time Bucket": period, "Side": side, "Parent Orders": int(group["OrderID"].nunique()),
                     "Fill Records": int(len(group)), "Filled Quantity": filled, "Executed Notional": notional,
                     "Implementation Shortfall": shortfall, "Slippage (bps)": shortfall / denominator * 10000,
                     "Fees": fees, "Fee Rate (bps)": fees / denominator * 10000,
                     "All-in Cost (bps)": (shortfall + fees) / denominator * 10000})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["_period_order"] = result["Time Bucket"].map({value: i for i, value in enumerate(order)})
        result = result.sort_values(["_period_order", "Side"]).drop(columns="_period_order").reset_index(drop=True)
        if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
            raise ValueError("Execution timing output contains non-finite metrics.")
    return result



def validate_pretrade_orders(orders: pd.DataFrame, max_order_notional: float = 1_000_000_000,
                             price_collar_bps: float = 500.0) -> pd.DataFrame:
    """Apply transparent, local pre-trade controls to an uploaded parent-order blotter."""
    if not isinstance(orders, pd.DataFrame) or orders.empty:
        raise ValueError("A non-empty parent-order blotter is required.")
    required = {"OrderID", "Symbol", "Side", "Quantity", "ReferencePrice", "LimitPrice"}
    missing = required.difference(orders.columns)
    if missing:
        raise ValueError("Pre-trade blotter missing columns: " + ", ".join(sorted(missing)))
    if orders[list(required)].isna().any().any():
        raise ValueError("Pre-trade order identifiers, side, quantity and prices must be populated.")
    frame = orders.copy()
    for col in ("OrderID", "Symbol", "Side"):
        frame[col] = frame[col].astype(str).str.strip()
    frame["Symbol"] = frame["Symbol"].str.upper()
    frame["Side"] = frame["Side"].str.upper()
    if (frame["OrderID"].eq("") | frame["Symbol"].eq("")).any():
        raise ValueError("OrderID and Symbol must be non-empty.")
    if frame["OrderID"].duplicated().any():
        raise ValueError("OrderID values must be unique in the parent-order blotter.")
    if not frame["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Side must be BUY or SELL.")
    raw = frame[["Quantity", "ReferencePrice", "LimitPrice"]].to_numpy(dtype=object)
    if any(isinstance(v, (bool, np.bool_)) for row in raw for v in row):
        raise ValueError("Pre-trade numeric values cannot be boolean.")
    for col in ("Quantity", "ReferencePrice", "LimitPrice"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    values = frame[["Quantity", "ReferencePrice", "LimitPrice"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (frame[["Quantity", "ReferencePrice", "LimitPrice"]] <= 0).any().any():
        raise ValueError("Quantity and order prices must be finite and positive.")
    max_notional = _numeric_parameter(max_order_notional, "Maximum order notional")
    collar = _numeric_parameter(price_collar_bps, "Price collar")
    if max_notional <= 0 or collar < 0:
        raise ValueError("Maximum order notional must be positive and price collar non-negative.")
    frame["Estimated Notional"] = frame["Quantity"] * frame["ReferencePrice"]
    if not np.isfinite(frame["Estimated Notional"].to_numpy(dtype=float)).all():
        raise ValueError("Estimated order notional overflowed.")
    frame["Limit Deviation (bps)"] = (
        (frame["LimitPrice"] / frame["ReferencePrice"] - 1.0)
        * np.where(frame["Side"].eq("BUY"), 1.0, -1.0) * 10000.0
    )
    if not np.isfinite(frame["Limit Deviation (bps)"].to_numpy(dtype=float)).all():
        raise ValueError("Limit-price deviation is non-finite.")
    frame["Notional Check"] = np.where(frame["Estimated Notional"] <= max_notional, "PASS", "BLOCK")
    frame["Price Collar Check"] = np.where(
        frame["Limit Deviation (bps)"].abs() <= collar, "PASS", "BLOCK"
    )
    frame["Pre-trade Status"] = np.where(
        (frame["Notional Check"] == "PASS") & (frame["Price Collar Check"] == "PASS"),
        "APPROVED FOR REVIEW", "BLOCKED"
    )
    frame["Control Reasons"] = frame.apply(
        lambda row: "; ".join(
            reason for condition, reason in (
                (row["Notional Check"] != "PASS", "ORDER_NOTIONAL_LIMIT"),
                (row["Price Collar Check"] != "PASS", "PRICE_COLLAR_BREACH"),
            ) if condition
        ) or "NONE", axis=1
    )
    return frame

def build_rebalance_execution_preview(rebalance_result: dict) -> pd.DataFrame:
    """Convert a rebalancer result into a read-only, value-based execution preview."""
    if not isinstance(rebalance_result, dict) or not isinstance(rebalance_result.get("trades"), pd.DataFrame):
        raise ValueError("A valid portfolio rebalancing result is required.")
    trades = rebalance_result["trades"].copy()
    required = {"Ticker", "Trade Value", "Action"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError("Rebalancing result is missing: " + ", ".join(sorted(missing)))
    if trades["Ticker"].isna().any() or trades["Ticker"].astype(str).str.strip().eq("").any():
        raise ValueError("Rebalancing tickers must be non-empty.")
    if trades["Ticker"].astype(str).str.upper().duplicated().any():
        raise ValueError("Rebalancing tickers must be unique.")
    if not trades["Action"].isin(["BUY", "SELL", "HOLD"]).all():
        raise ValueError("Rebalancing actions must be BUY, SELL or HOLD.")
    raw = trades["Trade Value"].to_numpy(dtype=object)
    if any(isinstance(value, (bool, np.bool_)) for value in raw):
        raise ValueError("Trade values cannot be boolean.")
    try:
        values = pd.to_numeric(trades["Trade Value"], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Trade values must be numeric.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Trade values must be finite.")
    expected = np.where(values > 0.005, "BUY", np.where(values < -0.005, "SELL", "HOLD"))
    if not np.array_equal(expected, trades["Action"].to_numpy()):
        raise ValueError("Trade action does not reconcile with signed trade value.")
    preview = pd.DataFrame({
        "Symbol": trades["Ticker"].astype(str).str.strip().str.upper(),
        "Side": np.where(values > 0.005, "BUY", np.where(values < -0.005, "SELL", "HOLD")),
        "Estimated Notional": np.abs(values),
        "Signed Trade Value": values,
    })
    if "Estimated Cost" in trades:
        costs = pd.to_numeric(trades["Estimated Cost"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("Estimated rebalancing costs must be finite and non-negative.")
        preview["Estimated Cost"] = costs
    preview = preview[preview["Side"].isin(["BUY", "SELL"])].reset_index(drop=True)
    return preview

def execution_intelligence_page():
    st.title("MULTI-ASSET EXECUTION & TRANSACTION COST INTELLIGENCE")
    st.caption("Research-grade execution simulator and TCA workspace. VWAP/TWAP/POV schedules use uploaded OHLCV bars and an explicit illustrative spread/impact model. No live broker routing.")
    sim_tab, tca_tab, pretrade_tab, guide_tab = st.tabs(["Execution Simulator", "Transaction Cost Analysis", "Pre-trade Controls", "Data Specification"])
    with pretrade_tab:
        st.subheader("OMS pre-trade control gate")
        st.caption("Upload a parent-order blotter to apply transparent notional and limit-price controls. This is a local review gate only; it does not route or submit orders.")
        blotter = st.file_uploader("Parent-order blotter CSV", type=["csv"], key="exec_pretrade_upload")
        c1, c2 = st.columns(2)
        with c1:
            max_notional = st.number_input("Maximum order notional (reference currency)", min_value=1.0, value=1_000_000_000.0, step=10_000_000.0, key="exec_pretrade_max_notional")
        with c2:
            price_collar = st.number_input("Maximum adverse limit-price deviation (bps)", min_value=0.0, value=500.0, step=25.0, key="exec_pretrade_price_collar")
        st.markdown("**Required CSV columns:** OrderID, Symbol, Side, Quantity, ReferencePrice, LimitPrice.")
        if blotter is not None:
            try:
                pretrade_orders = pd.read_csv(blotter)
                checked_orders = validate_pretrade_orders(pretrade_orders, max_notional, price_collar)
                approved = int((checked_orders["Pre-trade Status"] == "APPROVED FOR REVIEW").sum())
                blocked = int((checked_orders["Pre-trade Status"] == "BLOCKED").sum())
                m1, m2, m3 = st.columns(3)
                m1.metric("PARENT ORDERS", len(checked_orders))
                m2.metric("APPROVED FOR REVIEW", approved)
                m3.metric("BLOCKED", blocked)
                st.dataframe(checked_orders, use_container_width=True, hide_index=True)
                st.download_button("EXPORT PRE-TRADE CONTROL RESULTS", checked_orders.to_csv(index=False).encode("utf-8"),
                                   "ulil_pretrade_control_results.csv", "text/csv", key="exec_pretrade_export")
            except (ValueError, pd.errors.ParserError) as exc:
                st.error(str(exc))
        else:
            st.info("Upload a CSV blotter to run the pre-trade control checks.")
    with sim_tab:
        rebalance_result = st.session_state.get("ulil_rebalance_result")
        if rebalance_result is not None:
            with st.expander("REBALANCING → EXECUTION INTELLIGENCE HANDOFF", expanded=True):
                try:
                    order_preview = build_rebalance_execution_preview(rebalance_result)
                    if order_preview.empty:
                        st.info("Tidak ada order BUY/SELL yang lolos filter rebalancing.")
                    else:
                        st.caption("Read-only order preview from the latest rebalancing calculation. Values are not share quantities; confirm instrument currency and convert notional to executable quantity before any broker workflow.")
                        st.metric("PLANNED PARENT ORDERS", len(order_preview))
                        st.dataframe(order_preview, use_container_width=True, hide_index=True)
                        st.download_button("EXPORT EXECUTION ORDER PREVIEW", order_preview.to_csv(index=False).encode(), "ulil_rebalance_execution_preview.csv", "text/csv")
                except ValueError as exc:
                    st.warning(f"Rebalancing handoff unavailable: {exc}")
        source = st.radio("MARKET DATA SOURCE", ["Yahoo Finance", "Upload CSV"], horizontal=True, key="exec_data_source")
        uploaded = None
        if source == "Yahoo Finance":
            a, b, c = st.columns([1.5, 1, 1])
            with a:
                yahoo_symbol = st.text_input("Yahoo symbol", "BBCA.JK", key="exec_yahoo_symbol").strip().upper()
            with b:
                period = st.selectbox("History", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=2, key="exec_yahoo_period")
            with c:
                interval = st.selectbox("Bar interval", ["1d", "1h", "30m", "15m", "5m"], index=0, key="exec_yahoo_interval")
            if interval != "1d" and period in ["2y", "5y"]:
                st.info("Yahoo Finance membatasi histori intraday; periode disesuaikan menjadi 60 hari.")
                period = "60d"
        else:
            uploaded = st.file_uploader("Upload market OHLCV CSV", type=["csv"], key="exec_ohlcv")
        st.caption("Required CSV columns: Date, Symbol, Open, High, Low, Close, Volume. Use chronological intraday bars for session-level execution.")
        ready = source == "Yahoo Finance" or uploaded is not None
        if ready:
            try:
                if source == "Yahoo Finance":
                    with st.spinner(f"Mengambil OHLCV {yahoo_symbol}…"):
                        market_all = fetch_execution_ohlcv(yahoo_symbol, period, interval)
                    selected = yahoo_symbol
                else:
                    market_all = parse_ohlcv(uploaded)
                    symbols = sorted(market_all["Symbol"].unique())
                    selected = st.selectbox("Instrument", symbols, key="exec_csv_symbol")
                market = market_all[market_all["Symbol"] == selected].reset_index(drop=True)
                c1, c2, c3 = st.columns(3)
                with c1:
                    side = st.selectbox("Side", ["BUY", "SELL"])
                    quantity = st.number_input("Parent order quantity", min_value=0.000001, value=1000.0, step=100.0)
                with c2:
                    algorithm = st.selectbox("Execution algorithm", ["VWAP", "TWAP", "POV"])
                    participation = st.slider("POV participation cap (%)", 1, 50, 10) / 100
                with c3:
                    half_spread = st.number_input("Assumed half-spread (bps)", min_value=0.0, value=2.0, step=0.5)
                    impact = st.number_input("Impact coefficient (bps)", min_value=0.0, value=5.0, step=0.5)
                if st.button("SIMULATE EXECUTION", type="primary", use_container_width=True):
                    try:
                        result = build_execution_schedule(market, side, quantity, algorithm, participation, half_spread, impact)
                        st.session_state["ulil_exec_result"] = result
                    except ValueError as exc:
                        st.error(str(exc))
                result = st.session_state.get("ulil_exec_result")
                if isinstance(result, pd.DataFrame):
                    summary = execution_summary(result)
                    cards = st.columns(5)
                    cards[0].metric("FILL RATE", f"{summary['Fill Rate (%)']:.1f}%")
                    cards[1].metric("FILLED", f"{summary['Filled Qty']:,.2f}")
                    cards[2].metric("UNFILLED", f"{summary['Unfilled Qty']:,.2f}")
                    cards[3].metric("AVG SLIPPAGE", f"{summary['Implementation Shortfall (bps)']:.2f} bps")
                    cards[4].metric("AVG FILL", f"{summary['Average Fill Price']:,.4f}")
                    cost_cards = st.columns(3)
                    cost_cards[0].metric("WINDOW CLOSE-VWAP PROXY", f"{summary['Execution-Window Close-Volume VWAP Proxy']:,.4f}")
                    cost_cards[1].metric("SPREAD COST EST.", f"{summary['Estimated Spread Cost']:,.2f}")
                    cost_cards[2].metric("IMPACT COST EST.", f"{summary['Estimated Market Impact Cost']:,.2f}")
                    st.caption(f"Signed slippage versus execution-window close-volume VWAP proxy: {summary['Slippage vs Close-Volume VWAP Proxy (bps)']:.2f} bps. This is a bar-close × volume proxy, not exchange trade VWAP.")
                    st.dataframe(result, use_container_width=True, hide_index=True)
                    fig = px.bar(result, x="Date", y="Filled Qty", title="Execution Schedule — Simulated Fills", template="plotly_dark")
                    st.plotly_chart(fig, use_container_width=True)
                    st.download_button("EXPORT EXECUTION SCHEDULE", result.to_csv(index=False).encode(), "ulil_execution_schedule.csv", "text/csv")
                    st.json(summary)
                    st.warning("Simulated fill prices are illustrative: close price adjusted by user assumptions for half-spread and square-root participation impact. This is not a market replay, queue model, broker execution or guaranteed achievable price.")
            except ValueError as exc:
                st.error(str(exc))
    with tca_tab:
        fills_upload = st.file_uploader("Upload broker/execution fills CSV", type=["csv"], key="exec_fills")
        st.caption("Required: OrderID, Symbol, Side, Quantity, ArrivalPrice, FillPrice, FilledQuantity. Optional: Timestamp, Venue, Algo, Fees.")
        if fills_upload is not None:
            try:
                fills = parse_fills(fills_upload)
                grouped = summarize_fills(fills)
                a, b, c, d = st.columns(4)
                a.metric("FILL RECORDS", f"{len(fills):,}")
                b.metric("PARENT ORDERS", f"{len(grouped):,}")
                c.metric("WEIGHTED SLIPPAGE", f"{np.average(grouped['Slippage (bps)'], weights=grouped['Filled Qty']):.2f} bps")
                d.metric("ALL-IN SHORTFALL", f"{grouped['All-in Shortfall'].sum():,.2f}")
                st.plotly_chart(px.bar(grouped, x="OrderID", y="All-in Shortfall (bps)", color="Side", title="All-in Implementation Shortfall by Parent Order", template="plotly_dark"), use_container_width=True)
                benchmark_columns = {
                    "Arrival": "Slippage (bps)",
                    "Decision": "Decision Slippage (bps)",
                    "Market VWAP": "Market VWAP Slippage (bps)",
                    "Market Close": "Market Close Slippage (bps)",
                }
                available_benchmarks = {label: column for label, column in benchmark_columns.items() if column in grouped.columns}
                if len(available_benchmarks) > 1:
                    st.subheader("Multi-benchmark execution scorecard")
                    benchmark_long = grouped.melt(
                        id_vars=["OrderID", "Side"],
                        value_vars=list(available_benchmarks.values()),
                        var_name="Benchmark Metric", value_name="Slippage (bps)",
                    )
                    benchmark_long["Benchmark"] = benchmark_long["Benchmark Metric"].map(
                        {column: label for label, column in available_benchmarks.items()}
                    )
                    st.plotly_chart(
                        px.bar(benchmark_long, x="OrderID", y="Slippage (bps)", color="Benchmark",
                               barmode="group", facet_col="Side",
                               title="Signed Slippage by Benchmark (bps)", template="plotly_dark"),
                        use_container_width=True,
                    )
                    st.caption("Positive signed slippage is adverse; negative is price improvement. Benchmark columns are only shown when supplied in the source fills CSV.")
                if "Venue" in fills.columns or "Algo" in fills.columns:
                    st.subheader("Execution quality attribution")
                    for dimension in ("Venue", "Algo"):
                        if dimension in fills.columns and fills[dimension].fillna("").astype(str).str.strip().ne("").any():
                            attribution = summarize_execution_quality(fills, dimension)
                            st.markdown(f"**By {dimension.lower()}**")
                            st.plotly_chart(
                                px.bar(attribution, x=dimension, y="Executed Notional Share (%)",
                                       title=f"Executed notional share by {dimension.lower()}",
                                       template="plotly_dark"),
                                use_container_width=True,
                            )
                            st.plotly_chart(
                                px.bar(attribution, x=dimension, y="All-in Shortfall (bps)",
                                       title=f"All-in execution cost by {dimension.lower()} (bps)",
                                       template="plotly_dark"),
                                use_container_width=True,
                            )
                            st.dataframe(attribution, use_container_width=True, hide_index=True)
                            st.download_button(
                                f"EXPORT {dimension.upper()} ATTRIBUTION CSV",
                                attribution.to_csv(index=False).encode("utf-8"),
                                f"ulil_execution_{dimension.lower()}_attribution.csv", "text/csv",
                                key=f"exec_{dimension.lower()}_attribution_export",
                            )
                if "Timestamp" in fills.columns:
                    st.subheader("Execution timing analytics (UTC)")
                    timing_bucket = st.selectbox("Time attribution bucket", ["Hour", "Weekday", "Date"], key="exec_timing_bucket")
                    timing = summarize_execution_timing(fills, timing_bucket)
                    if not timing.empty:
                        st.plotly_chart(
                            px.bar(timing, x="Time Bucket", y="All-in Cost (bps)", color="Side", barmode="group",
                                   title=f"All-in execution cost by {timing_bucket.lower()} (UTC)", template="plotly_dark"),
                            use_container_width=True,
                        )
                        st.dataframe(timing, use_container_width=True, hide_index=True)
                        st.download_button("EXPORT EXECUTION TIMING CSV", timing.to_csv(index=False).encode("utf-8"),
                                           "ulil_execution_timing_utc.csv", "text/csv", key="exec_timing_export")
                    else:
                        st.info("No valid timestamp buckets are available in the uploaded fills.")
                st.dataframe(grouped, use_container_width=True, hide_index=True)
                st.download_button("EXPORT PARENT-ORDER TCA CSV", grouped.to_csv(index=False).encode(), "ulil_parent_order_tca.csv", "text/csv")
            except ValueError as exc:
                st.error(str(exc))
    with guide_tab:
        st.markdown("**OHLCV schema**: Date, Symbol, Open, High, Low, Close, Volume. One row per bar; use intraday bars for intraday execution schedules.\n\n**Fills schema**: OrderID, Symbol, Side, Quantity, ArrivalPrice, FillPrice, FilledQuantity. Each row is a fill or aggregated fill record.\n\n**Algorithms**: TWAP allocates evenly across bars; VWAP allocates by observed bar volume; POV caps each bar at the selected percentage of observed volume.\n\n**Limitations**: No order book, queue priority, hidden liquidity, venue routing, fees, taxes, market impact calibration, auction logic, broker connectivity or live trading. Results depend entirely on supplied data and assumptions.")



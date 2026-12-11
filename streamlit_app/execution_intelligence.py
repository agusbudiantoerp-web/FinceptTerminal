from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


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
    frame = frame[(frame["Symbol"] != "") & (frame["Close"] > 0) & (frame["Volume"] > 0)]
    frame = frame[(frame["High"] >= frame["Low"]) & (frame["High"] >= frame["Close"]) &
                  (frame["Low"] <= frame["Close"])]
    if frame.empty:
        raise ValueError("No valid OHLCV rows after validation.")
    return frame.sort_values(["Symbol", "Date"]).reset_index(drop=True)


def build_execution_schedule(market: pd.DataFrame, side: str, quantity: float,
                             algorithm: str, participation: float = 0.10,
                             half_spread_bps: float = 2.0,
                             impact_bps: float = 5.0) -> pd.DataFrame:
    side = side.upper()
    algorithm = algorithm.upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError("Side must be BUY or SELL.")
    if algorithm not in {"TWAP", "VWAP", "POV"}:
        raise ValueError("Algorithm must be TWAP, VWAP or POV.")
    if quantity <= 0 or market.empty:
        raise ValueError("Quantity and market data must be positive/non-empty.")
    if not 0 < participation <= 1:
        raise ValueError("Participation must be between 0 and 1.")
    bars = market.copy().sort_values("Date").reset_index(drop=True)
    volumes = bars["Volume"].astype(float).to_numpy()
    if algorithm == "TWAP":
        targets = np.full(len(bars), quantity / len(bars))
    elif algorithm == "VWAP":
        targets = quantity * volumes / volumes.sum()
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
        impact = impact_bps * np.sqrt(max(participation_actual, 0.0))
        total_adjustment = (half_spread_bps + impact) / 10000.0
        fill_price = float(row["Close"]) * (1.0 + signed * total_adjustment)
        rows.append({
            "Date": row["Date"], "Side": side, "Algorithm": algorithm,
            "Market Close": float(row["Close"]), "Bar Volume": float(row["Volume"]),
            "Target Qty": desired, "Filled Qty": fill_qty,
            "Remaining Qty": max(remaining - fill_qty, 0.0),
            "Participation (%)": participation_actual * 100,
            "Spread Cost (bps)": half_spread_bps, "Impact Estimate (bps)": impact,
            "Simulated Fill Price": fill_price,
            "Notional": fill_qty * fill_price,
        })
        remaining -= fill_qty
        if remaining <= 1e-9:
            break
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No executable simulated quantity in supplied bars.")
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
    return {
        "Requested Qty": requested, "Filled Qty": filled, "Unfilled Qty": unfilled,
        "Fill Rate (%)": filled / requested * 100 if requested else 0.0,
        "Arrival Price": arrival, "Average Fill Price": avg,
        "Implementation Shortfall (bps)": signed_slippage,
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
    for col in ("Quantity", "ArrivalPrice", "FillPrice", "FilledQuantity"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["Side"] = frame["Side"].astype(str).str.upper()
    frame = frame.dropna(subset=list(required))
    frame = frame[frame["Side"].isin(["BUY", "SELL"]) &
                  (frame["Quantity"] > 0) & (frame["FilledQuantity"] > 0) &
                  (frame["ArrivalPrice"] > 0) & (frame["FillPrice"] > 0)]
    if frame.empty:
        raise ValueError("No valid fill records.")
    sign = np.where(frame["Side"].eq("BUY"), 1.0, -1.0)
    frame["Slippage (bps)"] = (frame["FillPrice"] / frame["ArrivalPrice"] - 1) * sign * 10000
    frame["Shortfall"] = (frame["FillPrice"] - frame["ArrivalPrice"]) * sign * frame["FilledQuantity"]
    frame["Fill Rate (%)"] = frame["FilledQuantity"] / frame["Quantity"] * 100
    return frame


def execution_intelligence_page():
    st.title("MULTI-ASSET EXECUTION & TRANSACTION COST INTELLIGENCE")
    st.caption("Research-grade execution simulator and TCA workspace. VWAP/TWAP/POV schedules use uploaded OHLCV bars and an explicit illustrative spread/impact model. No live broker routing.")
    sim_tab, tca_tab, guide_tab = st.tabs(["Execution Simulator", "Transaction Cost Analysis", "Data Specification"])
    with sim_tab:
        uploaded = st.file_uploader("Upload market OHLCV CSV", type=["csv"], key="exec_ohlcv")
        st.caption("Required: Date, Symbol, Open, High, Low, Close, Volume. Use chronological bars for one trading session.")
        if uploaded is not None:
            try:
                market_all = parse_ohlcv(uploaded)
                symbols = sorted(market_all["Symbol"].unique())
                selected = st.selectbox("Instrument", symbols)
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
                grouped = fills.groupby(["OrderID", "Symbol", "Side"], as_index=False).agg(
                    OrderQty=("Quantity", "max"), FilledQty=("FilledQuantity", "sum"),
                    MeanSlippageBps=("Slippage (bps)", "mean"), TotalShortfall=("Shortfall", "sum"))
                a, b, c = st.columns(3)
                a.metric("FILL RECORDS", f"{len(fills):,}")
                b.metric("MEAN SLIPPAGE", f"{fills['Slippage (bps)'].mean():.2f} bps")
                c.metric("TOTAL SHORTFALL", f"{fills['Shortfall'].sum():,.2f}")
                st.plotly_chart(px.bar(grouped, x="OrderID", y="MeanSlippageBps", color="Side", title="Implementation Shortfall by Order", template="plotly_dark"), use_container_width=True)
                st.dataframe(grouped, use_container_width=True, hide_index=True)
                st.download_button("EXPORT TCA SUMMARY", grouped.to_csv(index=False).encode(), "ulil_tca_summary.csv", "text/csv")
            except ValueError as exc:
                st.error(str(exc))
    with guide_tab:
        st.markdown("**OHLCV schema**: Date, Symbol, Open, High, Low, Close, Volume. One row per bar; use intraday bars for intraday execution schedules.\n\n**Fills schema**: OrderID, Symbol, Side, Quantity, ArrivalPrice, FillPrice, FilledQuantity. Each row is a fill or aggregated fill record.\n\n**Algorithms**: TWAP allocates evenly across bars; VWAP allocates by observed bar volume; POV caps each bar at the selected percentage of observed volume.\n\n**Limitations**: No order book, queue priority, hidden liquidity, venue routing, fees, taxes, market impact calibration, auction logic, broker connectivity or live trading. Results depend entirely on supplied data and assumptions.")



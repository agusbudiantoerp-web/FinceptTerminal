"""Portfolio-level parent/child execution planning with transparent paper assumptions."""
from __future__ import annotations

import io
import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = ["Symbol", "Side", "Quantity", "Reference Price", "ADV"]
OPTIONAL = ["Volatility", "Lot Size"]


def validate_orders(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    d = frame.copy()
    d["Symbol"] = d["Symbol"].astype(str).str.strip().str.upper()
    d["Side"] = d["Side"].astype(str).str.strip().str.upper()
    if d["Symbol"].eq("").any() or not d["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Symbol must be populated and Side must be BUY or SELL.")
    for col in ["Quantity", "Reference Price", "ADV"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if d[["Quantity", "Reference Price", "ADV"]].isna().any().any():
        raise ValueError("Quantity, Reference Price and ADV must be numeric.")
    if (d[["Quantity", "Reference Price", "ADV"]] <= 0).any().any():
        raise ValueError("Quantity, Reference Price and ADV must be greater than zero.")
    if "Volatility" not in d:
        d["Volatility"] = 0.02
    d["Volatility"] = pd.to_numeric(d["Volatility"], errors="coerce").fillna(0.02).clip(lower=0)
    if "Lot Size" not in d:
        d["Lot Size"] = 1
    d["Lot Size"] = pd.to_numeric(d["Lot Size"], errors="coerce").fillna(1).clip(lower=1).astype(int)
    d["Quantity"] = d["Quantity"].astype(float)
    return d


def build_execution_schedule(orders: pd.DataFrame, slices: int = 6,
                             participation: float = 0.10, fee_bps: float = 5.0,
                             impact_bps: float = 10.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    if slices < 1 or not 0 < participation <= 1:
        raise ValueError("Slices must be >= 1 and participation must be in (0, 1].")
    d = validate_orders(orders)
    rows, summaries = [], []
    for order_id, row in d.reset_index(drop=True).iterrows():
        lot = int(row["Lot Size"])
        qty = float(row["Quantity"])
        per_slice_cap = max(0, int((float(row["ADV"]) * participation) / slices / lot) * lot)
        base = int(qty // lot) * lot
        remaining = base
        for n in range(1, slices + 1):
            if remaining <= 0:
                break
            child = min(remaining, per_slice_cap) if per_slice_cap > 0 else 0
            child = int(child // lot) * lot
            if child <= 0:
                continue
            participation_pct = child / float(row["ADV"]) * 100
            vol = float(row["Volatility"])
            # Transparent planning proxy; not a calibrated market-impact model.
            volatility_impact = impact_bps * vol / 0.02
            estimated_slippage_bps = max(0.0, volatility_impact * np.sqrt(participation_pct / 10.0))
            cost_bps = fee_bps + estimated_slippage_bps
            gross = child * float(row["Reference Price"])
            rows.append({
                "Parent ID": f"P{order_id + 1:03d}", "Slice": n,
                "Symbol": row["Symbol"], "Side": row["Side"],
                "Child Qty": child, "Reference Price": float(row["Reference Price"]),
                "Gross Notional": gross, "Participation %": participation_pct,
                "Est. Slippage (bps)": estimated_slippage_bps,
                "Fee (bps)": fee_bps, "Est. Cost": gross * cost_bps / 10000,
            })
            remaining -= child
        scheduled = base - remaining
        notional = scheduled * float(row["Reference Price"])
        summaries.append({
            "Parent ID": f"P{order_id + 1:03d}", "Symbol": row["Symbol"],
            "Side": row["Side"], "Parent Qty": qty, "Scheduled Qty": scheduled,
            "Unscheduled Qty": max(0.0, qty - scheduled),
            "Reference Price": float(row["Reference Price"]),
            "Parent Notional": qty * float(row["Reference Price"]),
            "Scheduled Notional": notional,
            "Completion %": scheduled / qty * 100,
        })
    schedule = pd.DataFrame(rows)
    summary = pd.DataFrame(summaries)
    if not schedule.empty:
        schedule["Cumulative Child Qty"] = schedule.groupby("Parent ID")["Child Qty"].cumsum()
    return summary, schedule


def portfolio_execution_page():
    st.title("PORTFOLIO EXECUTION & ALLOCATION")
    st.caption("Portfolio parent orders → child-order schedule → participation and cost estimates. Planning/paper only; no broker routing.")
    template = pd.DataFrame([
        {"Symbol": "BBCA.JK", "Side": "BUY", "Quantity": 1000, "Reference Price": 9500, "ADV": 25000000, "Volatility": 0.02, "Lot Size": 100},
        {"Symbol": "TLKM.JK", "Side": "SELL", "Quantity": 2000, "Reference Price": 3000, "ADV": 18000000, "Volatility": 0.025, "Lot Size": 100},
    ])
    st.download_button("DOWNLOAD ORDER TEMPLATE", template.to_csv(index=False).encode(), "ulil_portfolio_parent_orders.csv", "text/csv")
    upload = st.file_uploader("Upload parent orders CSV", type=["csv"], key="portfolio_execution_csv")
    if upload is None:
        st.info("Unggah CSV parent orders. Kolom wajib: Symbol, Side, Quantity, Reference Price, ADV. Opsional: Volatility (desimal), Lot Size.")
        st.dataframe(template, use_container_width=True, hide_index=True)
        return
    try:
        orders = validate_orders(pd.read_csv(upload))
    except Exception as exc:
        st.error(f"Input tidak valid: {exc}")
        return
    st.subheader("Parent order blotter")
    st.dataframe(orders, use_container_width=True, hide_index=True)
    a, b, c, d = st.columns(4)
    with a: slices = st.number_input("Execution slices", min_value=1, max_value=24, value=6, step=1)
    with b: participation = st.slider("Max ADV participation (%)", 1, 50, 10) / 100
    with c: fee_bps = st.number_input("Fee assumption (bps)", min_value=0.0, max_value=500.0, value=5.0)
    with d: impact_bps = st.number_input("Impact scale (bps at 2% vol)", min_value=0.0, max_value=500.0, value=10.0)
    try:
        summary, schedule = build_execution_schedule(orders, int(slices), participation, fee_bps, impact_bps)
    except Exception as exc:
        st.error(str(exc))
        return
    st.subheader("Execution control tower")
    k1, k2, k3, k4 = st.columns(4)
    total = float(summary["Parent Notional"].sum())
    done = float(summary["Scheduled Notional"].sum())
    cost = float(schedule["Est. Cost"].sum()) if not schedule.empty else 0.0
    with k1: st.metric("Parent notional", f"{total:,.0f}")
    with k2: st.metric("Scheduled notional", f"{done:,.0f}")
    with k3: st.metric("Estimated cost", f"{cost:,.0f}")
    with k4: st.metric("Completion", f"{(summary['Scheduled Qty'].sum()/summary['Parent Qty'].sum()*100):.1f}%")
    st.subheader("Parent order status")
    st.dataframe(summary, use_container_width=True, hide_index=True)
    if not summary.empty and (summary["Unscheduled Qty"] > 0).any():
        st.warning("Sebagian kuantitas belum terjadwal karena batas partisipasi/ADV atau pembulatan lot. Naikkan horizon/slices atau participation hanya jika sesuai kebijakan risiko.")
    st.subheader("Child-order schedule")
    if schedule.empty:
        st.warning("Tidak ada child order yang memenuhi batas partisipasi dan ukuran lot.")
    else:
        st.dataframe(schedule, use_container_width=True, hide_index=True)
        st.download_button("EXPORT CHILD SCHEDULE CSV", schedule.to_csv(index=False).encode(), "ulil_child_execution_schedule.csv", "text/csv")
    st.download_button("EXPORT PARENT SUMMARY CSV", summary.to_csv(index=False).encode(), "ulil_parent_execution_summary.csv", "text/csv")
    st.caption("Model biaya adalah proxy transparan berbasis volatilitas dan partisipasi, bukan prediksi fill. ADV, volatilitas, harga, lot size, market hours, spread, auction, queue priority, taxes and market impact calibration must be independently verified. No live prices or broker acknowledgements are implied.")

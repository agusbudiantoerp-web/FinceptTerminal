"""Portfolio-level parent/child execution planning with transparent paper assumptions."""
from __future__ import annotations

import io
import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = ["Symbol", "Side", "Quantity", "Reference Price", "ADV"]
OPTIONAL = ["Volatility", "Lot Size"]


def validate_orders(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Orders must be a non-empty DataFrame.")
    if frame.columns.has_duplicates:
        raise ValueError("Order columns must be unique.")
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    d = frame.copy()
    if d[["Symbol", "Side"]].isna().any().any():
        raise ValueError("Symbol and Side must be populated.")
    d["Symbol"] = d["Symbol"].astype(str).str.strip().str.upper()
    d["Side"] = d["Side"].astype(str).str.strip().str.upper()
    if d["Symbol"].eq("").any() or not d["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Symbol must be populated and Side must be BUY or SELL.")
    for col in ["Quantity", "Reference Price", "ADV"]:
        if d[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{col} must not contain boolean values.")
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if d[["Quantity", "Reference Price", "ADV"]].isna().any().any():
        raise ValueError("Quantity, Reference Price and ADV must be numeric.")
    numeric = d[["Quantity", "Reference Price", "ADV"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Quantity, Reference Price and ADV must be finite.")
    if (numeric <= 0).any():
        raise ValueError("Quantity, Reference Price and ADV must be greater than zero.")
    if not np.isfinite(d["Quantity"].to_numpy(dtype=float) * d["Reference Price"].to_numpy(dtype=float)).all():
        raise ValueError("Order notional overflowed.")
    if "Volatility" not in d:
        d["Volatility"] = 0.02
    if d["Volatility"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Volatility must not contain boolean values.")
    d["Volatility"] = pd.to_numeric(d["Volatility"], errors="coerce")
    if d["Volatility"].isna().any() or not np.isfinite(d["Volatility"].to_numpy(dtype=float)).all() or (d["Volatility"] < 0).any():
        raise ValueError("Volatility must be finite and non-negative.")
    if "Lot Size" not in d:
        d["Lot Size"] = 1
    if d["Lot Size"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Lot Size must not contain boolean values.")
    lot_sizes = pd.to_numeric(d["Lot Size"], errors="coerce")
    if lot_sizes.isna().any() or not np.isfinite(lot_sizes.to_numpy(dtype=float)).all() or (lot_sizes < 1).any() or (lot_sizes % 1 != 0).any():
        raise ValueError("Lot Size must contain finite positive whole numbers.")
    d["Lot Size"] = lot_sizes.astype(int)
    d["Quantity"] = d["Quantity"].astype(float)
    return d


def _execution_weights(slices: int, algorithm: str, volume_profile: list[float] | None = None) -> np.ndarray:
    algorithm = str(algorithm).upper()
    if algorithm not in {'TWAP', 'VWAP', 'POV'}:
        raise ValueError('Algorithm must be TWAP, VWAP or POV.')
    if algorithm == 'TWAP':
        weights = np.ones(slices, dtype=float)
    else:
        if volume_profile is None:
            raise ValueError(f'{algorithm} requires an explicit per-slice volume profile; use TWAP when no volume profile is available.')
        weights = np.asarray(volume_profile, dtype=float)
        if (weights.ndim != 1 or len(weights) != slices or not np.isfinite(weights).all()
                or (weights < 0).any() or not np.isfinite(weights.sum()) or weights.sum() <= 0):
            raise ValueError('Volume profile must contain one finite non-negative weight per slice and a finite positive total.')
    return weights / weights.sum()

def build_execution_schedule(orders: pd.DataFrame, slices: int = 6, participation: float = 0.10,
                             fee_bps: float = 5.0, impact_bps: float = 10.0, algorithm: str = 'TWAP',
                             volume_profile: list[float] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if isinstance(slices, (bool, np.bool_)) or not isinstance(slices, (int, np.integer)) or slices < 1 or slices > 100:
        raise ValueError('Slices must be a whole number from 1 to 100.')
    if isinstance(participation, (bool, np.bool_)) or not np.isfinite(participation) or not 0 < participation <= 1:
        raise ValueError('Participation must be finite and in (0, 1].')
    if any(isinstance(v, (bool, np.bool_)) or not np.isfinite(v) or v < 0 or v > 500
           for v in (fee_bps, impact_bps)):
        raise ValueError('Fee and impact assumptions must be finite and between 0 and 500 bps.')
    weights = _execution_weights(slices, algorithm, volume_profile)
    d = validate_orders(orders)
    rows, summaries = [], []
    for order_id, row in d.reset_index(drop=True).iterrows():
        lot, qty = int(row['Lot Size']), float(row['Quantity'])
        base, remaining = int(qty // lot) * lot, int(qty // lot) * lot
        for n in range(1, slices + 1):
            if remaining <= 0:
                break
            slice_weight = float(weights[n - 1])
            # Volume-profile algorithms use the supplied slice volume share to
            # derive each interval's market-volume budget and participation cap.
            slice_cap = max(0, int((float(row['ADV']) * participation * slice_weight) / lot) * lot)
            if algorithm.upper() == 'POV':
                target = remaining
            elif n == slices:
                # Allocate any lot-rounding residual in the final interval.
                target = remaining
            else:
                target = max(0, int((base * slice_weight) // lot) * lot)
            child = int(min(target, slice_cap, remaining) // lot) * lot
            if child <= 0:
                continue
            part = child / float(row['ADV']) * 100
            slip = max(0.0, impact_bps * float(row['Volatility']) / 0.02 * np.sqrt(part / 10.0))
            gross = child * float(row['Reference Price'])
            if not np.isfinite([part, slip, gross, gross * (fee_bps + slip) / 10000]).all():
                raise ValueError("Execution schedule cost or notional overflowed.")
            rows.append({'Parent ID': f'P{order_id+1:03d}', 'Algorithm': algorithm.upper(), 'Slice': n,
                         'Target Weight %': float(weights[n-1])*100, 'Symbol': row['Symbol'], 'Side': row['Side'],
                         'Child Qty': child, 'Reference Price': float(row['Reference Price']), 'Gross Notional': gross,
                         'Participation %': part, 'Est. Slippage (bps)': slip, 'Fee (bps)': fee_bps,
                         'Est. Cost': gross * (fee_bps + slip) / 10000})
            remaining -= child
        scheduled = base - remaining
        summaries.append({'Parent ID': f'P{order_id+1:03d}', 'Symbol': row['Symbol'], 'Side': row['Side'],
                          'Parent Qty': qty, 'Scheduled Qty': scheduled, 'Unscheduled Qty': max(0.0, qty-scheduled),
                          'Reference Price': float(row['Reference Price']), 'Parent Notional': qty*float(row['Reference Price']),
                          'Scheduled Notional': scheduled*float(row['Reference Price']), 'Completion %': scheduled/qty*100,
                          'Algorithm': algorithm.upper()})
    schedule, summary = pd.DataFrame(rows), pd.DataFrame(summaries)
    if not summary.empty:
        totals = summary[["Parent Notional", "Scheduled Notional"]].to_numpy(dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            aggregate_totals = totals.sum(axis=0)
        if not np.isfinite(totals).all() or not np.isfinite(aggregate_totals).all():
            raise ValueError("Portfolio execution notional aggregation overflowed.")
    if not schedule.empty:
        schedule['Cumulative Child Qty'] = schedule.groupby('Parent ID')['Child Qty'].cumsum()
        if not np.isfinite(schedule[["Gross Notional", "Est. Cost", "Cumulative Child Qty"]].to_numpy(dtype=float)).all():
            raise ValueError("Portfolio child-order aggregation overflowed.")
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
    algorithm = st.selectbox('Scheduling algorithm', ['TWAP', 'VWAP', 'POV'], help='TWAP uses equal slices. VWAP distributes parent quantity by supplied volume shares. POV consumes remaining quantity subject to each slice volume participation cap. VWAP/POV require explicit volume weights.')
    profile_text = st.text_input('Optional volume weights (comma-separated)', placeholder='1, 1.2, 1.8, 2.0, 1.4, 1')
    profile = None
    if profile_text.strip():
        try: profile = [float(x.strip()) for x in profile_text.split(',')]
        except ValueError:
            st.error('Volume weights must be numeric and comma-separated.')
            return
    try:
        summary, schedule = build_execution_schedule(orders, int(slices), participation, fee_bps, impact_bps, algorithm, profile)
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

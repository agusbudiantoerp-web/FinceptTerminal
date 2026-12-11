from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from option_chain_validation import validate_option_chain

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "fincept-qt" / "scripts" / "Analytics" / "options" / "gex_calculator.py"


def _run(payload: dict) -> dict:
    if not SCRIPT.is_file():
        return {"error": True, "message": "Original Fincept GEX calculator is missing."}
    try:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "compute", json.dumps(payload, allow_nan=False)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=90,
        )
        if not proc.stdout.strip():
            return {"error": True, "message": (proc.stderr or "Native engine returned no output")[-2000:]}
        value = json.loads(proc.stdout.strip().splitlines()[-1])
        return value if isinstance(value, dict) else {"error": True, "message": "Unexpected native output"}
    except subprocess.TimeoutExpired:
        return {"error": True, "message": "GEX engine timed out after 90 seconds."}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"error": True, "message": f"{type(exc).__name__}: {exc}"}


def _example(spot: float) -> list[dict]:
    rows = []
    for mult, ceoi, peoi, ceiv, peiv in [
        (0.90, 18000, 42000, 34.0, 37.0), (0.95, 26000, 61000, 29.0, 31.0),
        (0.975, 38000, 73000, 27.0, 28.5), (1.00, 52000, 56000, 25.0, 26.0),
        (1.025, 69000, 39000, 24.0, 25.0), (1.05, 83000, 24000, 23.0, 24.0),
        (1.10, 57000, 12000, 22.0, 23.0),
    ]:
        rows.append({"strike": round(spot * mult, 2), "ce_oi": ceoi, "pe_oi": peoi, "ce_iv": ceiv, "pe_iv": peiv})
    return rows


def native_gex_page():
    st.title("NATIVE GAMMA EXPOSURE & OPEN-INTEREST INTELLIGENCE")
    st.caption("Direct adapter to Fincept's original Black-76 GEX calculator. Upload or paste a real option chain; sample values are illustrative and are not market quotes.")
    with st.form("native_gex_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            spot = float(st.number_input("Underlying / forward price", min_value=0.01, value=22500.0, step=100.0))
            expiry = st.text_input("Expiry", "30JAN27")
        with c2:
            dte = int(st.number_input("Days to expiry", min_value=1, max_value=3650, value=30))
            rate = float(st.number_input("Interest rate (%)", value=0.0, step=0.25)) / 100.0
        with c3:
            lot = int(st.number_input("Default lot size", min_value=1, value=50))
        raw = st.text_area("Option chain JSON", json.dumps(_example(spot), indent=2), height=300)
        uploaded_chain = st.file_uploader("Or upload option-chain CSV", type=["csv"], key="gex_chain_csv")
        submitted = st.form_submit_button("CALCULATE NATIVE FINCEPT GEX", type="primary", use_container_width=True)
    if not submitted:
        st.info("Option chain fields: strike, ce_oi, pe_oi, ce_iv, pe_iv; IV is entered in percent. Lot size can be supplied per row.")
        return
    try:
        chain = pd.read_csv(uploaded_chain).to_dict(orient="records") if uploaded_chain is not None else json.loads(raw)
        if not isinstance(chain, list) or not chain:
            raise ValueError("Option chain must be a non-empty JSON array or CSV.")
        chain = validate_option_chain(chain, require_open_interest=True)
    except (json.JSONDecodeError, ValueError) as exc:
        st.error(f"Invalid input: {exc}")
        return
    result = _run({"spot": spot, "expiry": expiry, "days_to_expiry": dte, "interest_rate": rate, "lot_size": lot, "chain": chain})
    if result.get("error"):
        st.error(result.get("message", "Native GEX calculation failed."))
        return
    totals = result.get("totals", {})
    walls = result.get("oi_walls", {})
    cols = st.columns(5)
    cols[0].metric("ATM STRIKE", f"{result.get('atm_strike', '—')}")
    cols[1].metric("NET GEX", f"{totals.get('total_net_gex', 0):,.2f}")
    cols[2].metric("PCR · OI", f"{totals.get('pcr_oi', 0):.3f}")
    cols[3].metric("CALL WALL", f"{walls.get('call_wall', '—')}")
    cols[4].metric("PUT WALL", f"{walls.get('put_wall', '—')}")
    frame = pd.DataFrame(result.get("chain", []))
    if not frame.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=frame["strike"], y=frame["ce_gex"], name="Call GEX"))
        fig.add_trace(go.Bar(x=frame["strike"], y=-frame["pe_gex"], name="Put GEX (negative)"))
        fig.add_trace(go.Scatter(x=frame["strike"], y=frame["net_gex"], name="Net GEX", mode="lines+markers"))
        fig.add_vline(x=result.get("atm_strike"), line_dash="dash", annotation_text="ATM")
        fig.update_layout(template="plotly_dark", barmode="relative", title="Gamma Exposure by Strike", xaxis_title="Strike", yaxis_title="GEX (model units)", height=480)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button("EXPORT GEX JSON", json.dumps(result, indent=2, ensure_ascii=False).encode(), "fincept_gex_analysis.json", "application/json")
    st.caption("GEX = Black-76 gamma × open interest × lot size; net GEX = call GEX − put GEX. Sign conventions and units depend on the source's OI and contract specifications. This is an analytical estimate, not dealer positioning, a guaranteed support/resistance level, or a trading signal.")

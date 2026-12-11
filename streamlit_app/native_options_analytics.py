from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from option_chain_validation import group_surface_csv, validate_option_chain

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ROOT / "fincept-qt" / "scripts" / "Analytics" / "options"


def _run_native(script_name: str, payload: dict) -> dict:
    script = OPTIONS / script_name
    if not script.is_file():
        return {"error": True, "message": f"Native Fincept script missing: {script_name}"}
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "compute", json.dumps(payload, allow_nan=False)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=90,
        )
        if not proc.stdout.strip():
            return {"error": True, "message": (proc.stderr or "Native engine returned no output")[-2500:]}
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        if proc.returncode and not isinstance(result, dict):
            return {"error": True, "message": (proc.stderr or "Native engine failed")[-2500:]}
        return result if isinstance(result, dict) else {"result": result}
    except subprocess.TimeoutExpired:
        return {"error": True, "message": "Native options engine timed out after 90 seconds."}
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {"error": True, "message": f"{type(exc).__name__}: {exc}"}


def _sample_chain(spot: float) -> list[dict]:
    return [
        {"strike": round(spot * x, 2), "ce_iv": iv + 1.2, "pe_iv": iv + 2.0}
        for x, iv in [(0.90, 34.0), (0.95, 29.0), (1.00, 25.0), (1.05, 23.0), (1.10, 22.0)]
    ]


def native_options_analytics_page():
    st.title("NATIVE OPTIONS & VOLATILITY ANALYTICS")
    st.caption("Adapter to Fincept's original Black-76 implied-volatility smile and surface engines. Supply a verified option chain; the sample is illustrative only.")
    mode = st.radio("Workspace", ["IV Smile · single expiry", "IV Surface · multiple expiries"], horizontal=True)
    with st.form("native_options_form"):
        spot = float(st.number_input("Underlying / forward price", min_value=0.01, value=22500.0, step=100.0))
        rate = float(st.number_input("Continuously compounded interest rate (%)", value=0.0, step=0.25)) / 100.0
        sample = _sample_chain(spot)
        if mode.startswith("IV Smile"):
            expiry = st.text_input("Expiry label", "30JAN27")
            dte = int(st.number_input("Days to expiry", min_value=1, max_value=3650, value=30))
            raw = st.text_area("Option chain JSON", json.dumps(sample, indent=2), height=220)
            uploaded_chain = st.file_uploader("Or upload option-chain CSV", type=["csv"], key="iv_smile_chain_csv")
        else:
            expiries = [
                {"expiry": "30JAN27", "days_to_expiry": 30, "chain": sample},
                {"expiry": "27FEB27", "days_to_expiry": 58, "chain": [{**r, "ce_iv": r["ce_iv"] - 1.0, "pe_iv": r["pe_iv"] - 0.8} for r in sample]},
                {"expiry": "27MAR27", "days_to_expiry": 86, "chain": [{**r, "ce_iv": r["ce_iv"] - 1.7, "pe_iv": r["pe_iv"] - 1.3} for r in sample]},
            ]
            raw = st.text_area("Expiry chains JSON", json.dumps(expiries, indent=2), height=330)
            uploaded_chain = st.file_uploader("Or upload multi-expiry surface CSV", type=["csv"], key="iv_surface_chain_csv")
        run = st.form_submit_button("RUN ORIGINAL FINCEPT VOLATILITY ENGINE", type="primary", use_container_width=True)
    if not run:
        st.info("Masukkan data option chain dari sumber yang Anda percaya, lalu jalankan analisis.")
        return
    try:
        uploaded_frame = pd.read_csv(uploaded_chain) if uploaded_chain is not None else None
        if uploaded_frame is not None and mode.startswith("IV Surface"):
            data = group_surface_csv(uploaded_frame)
        else:
            data = uploaded_frame.to_dict(orient="records") if uploaded_frame is not None else json.loads(raw)
        if not isinstance(data, list) or not data:
            raise ValueError("Input harus berupa JSON array atau CSV yang tidak kosong.")
        if mode.startswith("IV Smile"):
            data = validate_option_chain(data)
            payload = {"spot": spot, "expiry": expiry, "days_to_expiry": dte, "interest_rate": rate, "chain": data}
            result = _run_native("iv_smile.py", payload)
        else:
            for expiry_row in data:
                if not isinstance(expiry_row, dict) or not isinstance(expiry_row.get("chain"), list):
                    raise ValueError("Each expiry must contain a chain array.")
                days = int(expiry_row.get("days_to_expiry", 0))
                if days <= 0:
                    raise ValueError("Each expiry must have positive days_to_expiry.")
                expiry_row["chain"] = validate_option_chain(expiry_row["chain"])
            payload = {"spot": spot, "interest_rate": rate, "expiries": data}
            result = _run_native("iv_surface.py", payload)
    except (json.JSONDecodeError, ValueError) as exc:
        st.error(f"Input tidak valid: {exc}")
        return
    if result.get("error"):
        st.error(result.get("message", "Native options engine failed."))
        return
    st.success("Fincept native volatility analytics completed.")
    if mode.startswith("IV Smile"):
        frame = pd.DataFrame(result.get("chain", []))
        if not frame.empty:
            frame["smile_iv_pct"] = frame["smile_iv"] * 100
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=frame["strike"], y=frame["smile_iv_pct"], mode="lines+markers", name="OTM IV"))
            fig.update_layout(template="plotly_dark", title="Implied Volatility Smile", xaxis_title="Strike", yaxis_title="Implied volatility (%)", height=430)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(frame, use_container_width=True, hide_index=True)
        cols = st.columns(3)
        cols[0].metric("ATM STRIKE", f"{result.get('atm_strike', '—')}")
        cols[1].metric("ATM IV", f"{(result.get('atm_iv') or 0) * 100:.2f}%")
        cols[2].metric("PUT-CALL SKEW", f"{(result.get('skew') or 0) * 100:.2f}%")
    else:
        strikes, expiries, surface = result.get("strikes", []), result.get("expiries", []), result.get("surface", [])
        if strikes and expiries and surface:
            fig = go.Figure(data=[go.Surface(x=strikes, y=[e.get("dte") for e in expiries], z=[[None if v is None else v * 100 for v in row] for row in surface], colorbar={"title": "IV %"})])
            fig.update_layout(template="plotly_dark", title="Implied Volatility Surface", scene={"xaxis_title": "Strike", "yaxis_title": "Days to expiry", "zaxis_title": "IV (%)"}, height=560)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pd.DataFrame(result.get("points", [])), use_container_width=True, hide_index=True)
    st.download_button("EXPORT NATIVE RESULT JSON", json.dumps(result, indent=2, ensure_ascii=False).encode(), "fincept_options_analytics.json", "application/json")
    st.caption("Black-76 engine. Results are model outputs from supplied option-chain inputs, not live exchange quotes or trading signals. Verify contract multipliers, exercise style, settlement, rates and data timestamps.")

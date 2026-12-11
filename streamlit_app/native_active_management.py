from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "fincept-qt" / "scripts" / "Analytics" / "portfolioManagement" / "active_management.py"


def _run_active(command: str, payload: dict) -> dict:
    if not ENGINE.is_file():
        return {"error": "Original Fincept active_management.py engine is missing."}
    try:
        proc = subprocess.run(
            [sys.executable, str(ENGINE), command, json.dumps(payload, allow_nan=False)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            return {"error": (proc.stderr or "Native active-management engine returned no output")[-3000:]}
        result = json.loads(lines[-1])
        if proc.returncode != 0 or (isinstance(result, dict) and result.get("error")):
            return {"error": result.get("error", proc.stderr[-3000:] if proc.stderr else "Native engine failed")}
        return result if isinstance(result, dict) else {"error": "Unexpected native engine response"}
    except subprocess.TimeoutExpired:
        return {"error": "Fincept active-management engine timed out after 120 seconds."}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _fetch_aligned(history_fn, portfolio_symbol: str, benchmark_symbol: str, period: str):
    p = history_fn(portfolio_symbol, period)
    b = history_fn(benchmark_symbol, period)
    if p is None or b is None or p.empty or b.empty or "Close" not in p or "Close" not in b:
        return None, None, "Harga portofolio atau benchmark tidak tersedia."
    pc = pd.to_numeric(p["Close"], errors="coerce").rename("portfolio")
    bc = pd.to_numeric(b["Close"], errors="coerce").rename("benchmark")
    aligned = pd.concat([pc, bc], axis=1).sort_index().dropna()
    returns = aligned.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < 30:
        return None, None, f"Observasi return bersama hanya {len(returns)}; minimal 30 diperlukan."
    return returns["portfolio"].astype(float).tolist(), returns["benchmark"].astype(float).tolist(), None


def native_active_management_page(history_fn):
    st.title("NATIVE FINCEPT ACTIVE MANAGEMENT")
    st.caption("Native Fincept engine for active return, information ratio, tracking risk, value-added measurement and manager-selection analytics. No orders are routed.")
    with st.form("native_active_management_form"):
        a, b, c = st.columns(3)
        with a:
            portfolio_symbol = st.text_input("Portfolio / proxy ticker", "BBCA.JK").strip().upper()
            benchmark_symbol = st.text_input("Benchmark ticker", "^JKSE").strip().upper()
        with b:
            period = st.selectbox("Historical window", ["6mo", "1y", "2y", "5y"], index=1)
            fee_bps = float(st.number_input("Annual management fee (bps)", min_value=0.0, max_value=2000.0, value=0.0, step=5.0))
        with c:
            track_years = float(st.number_input("Manager track record (years)", min_value=0.0, max_value=60.0, value=3.0, step=0.5))
            aum = float(st.number_input("Manager AUM (USD billions; score input)", min_value=0.0, max_value=10000.0, value=1.0, step=0.5))
        run = st.form_submit_button("RUN ORIGINAL FINCEPT ACTIVE MANAGEMENT ENGINE", type="primary", use_container_width=True)
    if not run:
        st.info("Pilih ticker proxy portofolio dan benchmark. Gunakan instrumen yang memiliki riwayat harga pada Yahoo Finance.")
        return
    with st.spinner("Mengambil harga historis dan menghitung active-management metrics..."):
        p, b, error = _fetch_aligned(history_fn, portfolio_symbol, benchmark_symbol, period)
        if error:
            st.error(error)
            return
        result = _run_active("comprehensive_analysis", {
            "portfolio_data": {"returns": p, "track_record_years": track_years, "aum_billions": aum, "management_fee_bps": fee_bps},
            "benchmark_data": {"returns": b},
        })
    if result.get("error"):
        st.error(result["error"])
        return
    st.success("Original Fincept active-management engine completed.")
    st.json(result, expanded=True)
    st.download_button(
        "EXPORT ACTIVE MANAGEMENT JSON",
        json.dumps({"inputs": {"portfolio_symbol": portfolio_symbol, "benchmark_symbol": benchmark_symbol, "period": period, "fee_bps": fee_bps}, "analysis": result}, indent=2, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)).encode(),
        "ulil_fincept_active_management.json", "application/json",
    )
    st.caption("Analisis historis berbasis return harga yang tersedia. Proxy ticker bukan otomatis portofolio aktual; biaya, arus kas, dividen, benchmark, dan periode perlu diverifikasi sebelum interpretasi.")

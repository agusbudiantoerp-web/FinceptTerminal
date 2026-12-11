from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "fincept-qt" / "scripts" / "Analytics" / "portfolioManagement" / "portfolio_analytics.py"


def _run_allocation(payload: dict) -> dict:
    if not ENGINE.is_file():
        return {"error": "Original Fincept portfolio_analytics.py engine is missing."}
    try:
        proc = subprocess.run([sys.executable, str(ENGINE), "allocation_analysis", json.dumps(payload, allow_nan=False)],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        lines = [x for x in proc.stdout.splitlines() if x.strip()]
        if not lines:
            return {"error": (proc.stderr or "Native allocation engine returned no output")[-2000:]}
        result = json.loads(lines[-1])
        if proc.returncode or (isinstance(result, dict) and result.get("error")):
            return {"error": result.get("error", proc.stderr[-2000:] if proc.stderr else "Native engine failed")}
        return result if isinstance(result, dict) else {"error": "Unexpected native engine response"}
    except subprocess.TimeoutExpired:
        return {"error": "Native portfolio allocation engine timed out."}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def native_concentration_page():
    st.title("NATIVE FINCEPT PORTFOLIO CONCENTRATION")
    st.caption("Original Fincept allocation-analysis engine: Herfindahl-Hirschman concentration, effective number of holdings, top-3/top-5 concentration and diversification score.")
    example = [
        {"symbol": "BBCA.JK", "value": 350000000},
        {"symbol": "BBRI.JK", "value": 250000000},
        {"symbol": "BMRI.JK", "value": 200000000},
        {"symbol": "TLKM.JK", "value": 120000000},
        {"symbol": "ASII.JK", "value": 80000000},
    ]
    raw = st.text_area("Holdings JSON (use either value or weight per holding)", json.dumps(example, indent=2), height=260)
    if st.button("RUN ORIGINAL FINCEPT CONCENTRATION ENGINE", type="primary", use_container_width=True):
        try:
            holdings = json.loads(raw)
            if not isinstance(holdings, list) or not holdings or not all(isinstance(x, dict) for x in holdings):
                raise ValueError("Input harus berupa array JSON berisi objek holdings.")
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Input tidak valid: {exc}")
            return
        result = _run_allocation({"holdings": holdings})
        if result.get("error"):
            st.error(result["error"])
            return
        st.success("Native Fincept concentration analysis completed.")
        a, b, c, d = st.columns(4)
        a.metric("HHI CONCENTRATION", f"{result.get('hhi_concentration', 0):.4f}")
        b.metric("EFFECTIVE HOLDINGS", f"{result.get('effective_num_stocks', 0):.2f}")
        c.metric("TOP 3 CONCENTRATION", f"{result.get('top_3_concentration_pct', 0):.2f}%")
        d.metric("DIVERSIFICATION SCORE", f"{result.get('diversification_score', 0):.1f}/100")
        weights = result.get("weights", {})
        if weights:
            st.subheader("Normalized holdings weights")
            frame = pd.DataFrame([{"Symbol": k, "Weight": v} for k, v in weights.items()])
            st.dataframe(frame.style.format({"Weight": "{:.2%}"}), use_container_width=True, hide_index=True)
        st.json(result, expanded=True)
        st.download_button("EXPORT CONCENTRATION REPORT", json.dumps(result, indent=2, ensure_ascii=False).encode(), "ulil_fincept_concentration.json", "application/json")
        st.caption("HHI is the sum of squared normalized weights. The built-in concentration label uses the native engine's HHI threshold; it is a descriptive statistic, not a regulatory classification or investment recommendation.")

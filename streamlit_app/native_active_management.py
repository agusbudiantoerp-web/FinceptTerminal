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


def calculate_active_return_diagnostics(portfolio_returns, benchmark_returns, annual_fee_bps=0.0, annualization=252):
    """Calculate net and gross relative-return diagnostics from aligned daily returns."""
    if isinstance(annualization, (bool, np.bool_)) or annualization not in (250, 252, 365):
        raise ValueError("Annualization must be 250, 252 or 365.")
    if isinstance(annual_fee_bps, (bool, np.bool_)):
        raise ValueError("Annual fee must be numeric, finite and non-negative.")
    try:
        fee_bps = float(annual_fee_bps)
        portfolio = np.asarray(portfolio_returns, dtype=float)
        benchmark = np.asarray(benchmark_returns, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Returns and annual fee must be numeric.") from exc
    if not np.isfinite(fee_bps) or fee_bps < 0:
        raise ValueError("Annual fee must be finite and non-negative.")
    if portfolio.ndim != 1 or benchmark.ndim != 1 or len(portfolio) != len(benchmark):
        raise ValueError("Portfolio and benchmark returns must be one-dimensional and equally sized.")
    if len(portfolio) < 30:
        raise ValueError("At least 30 aligned daily return observations are required.")
    if not np.isfinite(portfolio).all() or not np.isfinite(benchmark).all():
        raise ValueError("Returns must contain only finite values.")
    if (portfolio <= -1).any() or (benchmark <= -1).any():
        raise ValueError("Simple returns must be greater than -100%.")
    gross = (1.0 + portfolio) / (1.0 + benchmark) - 1.0
    net = (1.0 + portfolio - fee_bps / 10000.0 / annualization) / (1.0 + benchmark) - 1.0
    gross_te = float(np.std(gross, ddof=1) * np.sqrt(annualization))
    net_te = float(np.std(net, ddof=1) * np.sqrt(annualization))
    net_mean = float(np.mean(net) * annualization)
    wealth = np.cumprod(1.0 + net)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
    drawdown = wealth / peaks - 1.0
    return {
        "observations": int(len(portfolio)),
        "annualized_gross_active_return": float(np.mean(gross) * annualization),
        "annualized_net_active_return": net_mean,
        "annualized_tracking_error": gross_te,
        "net_annualized_tracking_error": net_te,
        "gross_information_ratio": float(np.mean(gross) * annualization / gross_te) if gross_te > 1e-15 else np.nan,
        "net_information_ratio": float(net_mean / net_te) if net_te > 1e-15 else np.nan,
        "net_active_hit_rate": float(np.mean(net > 0)),
        "worst_net_active_day": float(np.min(net)),
        "maximum_relative_drawdown": float(np.min(drawdown)),
        "annual_management_fee_bps": fee_bps,
        "annualization": annualization,
    }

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
    try:
        diagnostics = calculate_active_return_diagnostics(p, b, fee_bps)
    except ValueError as exc:
        st.error(f"Active-return diagnostics: {exc}")
        return
    st.success("Original Fincept active-management engine completed.")
    st.subheader("Active Return & Manager Skill Diagnostics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Net Active Return (annualized)", diagnostics["annualized_net_active_return"], format="percent")
    m2.metric("Net Information Ratio", diagnostics["net_information_ratio"])
    m3.metric("Tracking Error (annualized)", diagnostics["annualized_tracking_error"], format="percent")
    m4.metric("Net Active Hit Rate", diagnostics["net_active_hit_rate"], format="percent")
    d1, d2, d3 = st.columns(3)
    d1.metric("Maximum Relative Drawdown", diagnostics["maximum_relative_drawdown"], format="percent")
    d2.metric("Worst Net Active Day", diagnostics["worst_net_active_day"], format="percent")
    d3.metric("Aligned Observations", diagnostics["observations"])
    st.caption("Net relative returns deduct a simple daily allocation of the annual management fee. Annualized mean active return and information ratio are descriptive estimates, not forecasts; proxy tickers and benchmark selection affect interpretation.")
    with st.expander("Full Fincept engine response and diagnostic inputs"):
        st.json({"active_return_diagnostics": diagnostics, "fincept_engine": result}, expanded=True)
    st.download_button(
        "EXPORT ACTIVE MANAGEMENT JSON",
        json.dumps({"inputs": {"portfolio_symbol": portfolio_symbol, "benchmark_symbol": benchmark_symbol, "period": period, "fee_bps": fee_bps}, "analysis": result}, indent=2, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)).encode(),
        "ulil_fincept_active_management.json", "application/json",
    )
    st.caption("Analisis historis berbasis return harga yang tersedia. Proxy ticker bukan otomatis portofolio aktual; biaya, arus kas, dividen, benchmark, dan periode perlu diverifikasi sebelum interpretasi.")

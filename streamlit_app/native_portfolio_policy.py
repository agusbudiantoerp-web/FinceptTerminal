from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO = ROOT / "fincept-qt" / "scripts" / "Analytics" / "portfolioManagement" / "portfolio_management.py"
PLANNING = ROOT / "fincept-qt" / "scripts" / "Analytics" / "portfolioManagement" / "portfolio_planning.py"


def _run(script: Path, command: str, payload: dict) -> dict:
    if not script.is_file():
        return {"error": f"Original Fincept engine missing: {script.name}"}
    try:
        proc = subprocess.run([sys.executable, str(script), command, json.dumps(payload, allow_nan=False)],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=90)
        lines = [x for x in proc.stdout.splitlines() if x.strip()]
        if not lines:
            return {"error": (proc.stderr or "Native engine returned no output")[-2500:]}
        data = json.loads(lines[-1])
        if proc.returncode or (isinstance(data, dict) and data.get("error")):
            return {"error": data.get("error", proc.stderr[-2500:] if proc.stderr else "Native engine failed")}
        return data if isinstance(data, dict) else {"result": data}
    except subprocess.TimeoutExpired:
        return {"error": "Original Fincept planning engine timed out."}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def native_portfolio_policy_page():
    st.title("NATIVE FINCEPT PORTFOLIO POLICY & RETIREMENT")
    st.caption("Original Fincept portfolio-management framework and retirement projection engine. Strategic weights are rule-of-thumb guidance, not a market-optimized allocation.")
    tab1, tab2, tab3 = st.tabs(["Investor Policy & Allocation", "Pension Plan Analysis", "Retirement Projection"])
    with tab1:
        with st.form("native_investor_policy_form"):
            c1, c2 = st.columns(2)
            with c1:
                investor_type = st.selectbox("Investor type", ["individual", "institutional", "pension", "endowment", "foundation", "insurance_company", "bank", "swf"])
                objective = st.selectbox("Investment objective", ["total_return", "capital_appreciation", "capital_preservation", "current_income"])
                risk = st.selectbox("Risk tolerance", ["conservative", "moderate", "aggressive"])
                age = int(st.number_input("Investor age", min_value=0, max_value=120, value=40))
            with c2:
                horizon = int(st.number_input("Investment horizon (years)", min_value=0, max_value=100, value=15))
                liquidity = float(st.number_input("Liquidity needs (%)", min_value=0.0, max_value=100.0, value=10.0)) / 100
                tax = float(st.number_input("Marginal tax rate (%)", min_value=0.0, max_value=100.0, value=22.0)) / 100
                amount = float(st.number_input("Investment amount", min_value=0.0, value=1_000_000_000.0, step=100_000_000.0))
            run_policy = st.form_submit_button("RUN ORIGINAL PORTFOLIO MANAGEMENT ENGINE", type="primary", use_container_width=True)
        if run_policy:
            type_map = {"pension": "pension", "swf": "swf"}
            payload = {"investor_data": {"type": type_map.get(investor_type, investor_type), "objective": objective,
                       "risk_tolerance": risk, "age": age, "time_horizon": horizon,
                       "liquidity_needs": liquidity, "marginal_tax_rate": tax, "investment_amount": amount}}
            result = _run(PORTFOLIO, "comprehensive_management_analysis", payload)
            if result.get("error"):
                st.error(result["error"])
            else:
                st.success("Native Fincept portfolio-management framework completed.")
                st.json(result, expanded=True)
                st.download_button("EXPORT INVESTMENT POLICY JSON", json.dumps(result, indent=2, ensure_ascii=False).encode(), "ulil_fincept_investment_policy.json", "application/json")
    with tab2:
        with st.form("native_pension_form"):
            plan = st.selectbox("Pension plan", ["compare", "dc", "db"])
            p1, p2, p3 = st.columns(3)
            with p1:
                p_age = int(st.number_input("Participant age", min_value=18, max_value=100, value=35))
                income = float(st.number_input("Annual income", min_value=0.0, value=300_000_000.0, step=10_000_000.0))
            with p2:
                mobility = st.selectbox("Job mobility", ["low", "moderate", "high"])
                knowledge = st.selectbox("Investment knowledge", ["low", "moderate", "high"])
            with p3:
                p_risk = st.selectbox("Participant risk tolerance", ["low", "moderate", "high"], index=1)
            run_pension = st.form_submit_button("RUN PENSION ANALYSIS", type="primary", use_container_width=True)
        if run_pension:
            result = _run(PORTFOLIO, "pension_analysis", {"plan_type": plan, "participant_data": {
                "age": p_age, "income": income, "job_mobility": mobility,
                "investment_knowledge": knowledge, "risk_tolerance": p_risk}})
            if result.get("error"):
                st.error(result["error"])
            else:
                st.json(result, expanded=True)
                st.download_button("EXPORT PENSION ANALYSIS", json.dumps(result, indent=2, ensure_ascii=False).encode(), "ulil_fincept_pension_analysis.json", "application/json")
    with tab3:
        with st.form("native_retirement_projection_form"):
            r1, r2, r3 = st.columns(3)
            with r1:
                current_age = float(st.number_input("Current age", min_value=0.0, max_value=119.0, value=35.0))
                retirement_age = float(st.number_input("Retirement age", min_value=1.0, max_value=120.0, value=60.0))
            with r2:
                savings = float(st.number_input("Current savings", min_value=0.0, value=500_000_000.0, step=10_000_000.0))
                contribution = float(st.number_input("Annual contribution", min_value=0.0, value=60_000_000.0, step=5_000_000.0))
            with r3:
                expected = float(st.number_input("Expected annual return (%)", min_value=-99.0, max_value=99.0, value=7.0)) / 100
                inflation = float(st.number_input("Annual inflation (%)", min_value=-50.0, max_value=99.0, value=3.0)) / 100
            run_retirement = st.form_submit_button("CALCULATE RETIREMENT PROJECTION", type="primary", use_container_width=True)
        if run_retirement:
            result = _run(PLANNING, "retirement_planning", {"current_age": current_age,
                "retirement_age": retirement_age, "current_savings": savings,
                "annual_contribution": contribution, "expected_return": expected, "inflation": inflation})
            if result.get("error"):
                st.error(result["error"])
            else:
                st.metric("Projected savings at retirement", f"{result.get('projected_savings', 0):,.0f}")
                st.metric("Inflation-adjusted value (today's money)", f"{result.get('inflation_adjusted_value', 0):,.0f}")
                st.metric("Estimated monthly income (today's money)", f"{result.get('monthly_income', 0):,.0f}")
                st.json(result, expanded=True)
                st.download_button("EXPORT RETIREMENT PROJECTION", json.dumps(result, indent=2, ensure_ascii=False).encode(), "ulil_fincept_retirement_projection.json", "application/json")
                st.caption("Projection is deterministic, assumes constant nominal annual contributions at year-end, and is not a forecast or guaranteed outcome.")

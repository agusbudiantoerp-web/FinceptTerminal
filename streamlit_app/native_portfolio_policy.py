from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

from retirement_risk import simulate_retirement_outcomes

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
    tab1, tab2, tab3, tab4 = st.tabs(["Investor Policy & Allocation", "Pension Plan Analysis", "Retirement Projection", "Monte Carlo Retirement Risk"])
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
    with tab4:
        st.markdown("Model the range of retirement outcomes under return volatility, annual fees, inflation and contribution growth. This is a scenario analysis, not a forecast.")
        with st.form("monte_carlo_retirement_form"):
            a, b, c = st.columns(3)
            with a:
                mc_age = float(st.number_input("Current age", min_value=0.0, max_value=119.0, value=35.0, key="mc_age"))
                mc_retire = float(st.number_input("Retirement age", min_value=1.0, max_value=120.0, value=60.0, key="mc_retire"))
                mc_savings = float(st.number_input("Current savings", min_value=0.0, value=500_000_000.0, step=10_000_000.0, key="mc_savings"))
            with b:
                mc_contribution = float(st.number_input("Annual contribution", min_value=0.0, value=60_000_000.0, step=5_000_000.0, key="mc_contribution"))
                mc_return = float(st.number_input("Expected annual return (%)", min_value=-99.0, max_value=299.0, value=7.0, key="mc_return")) / 100
                mc_vol = float(st.number_input("Annual volatility (%)", min_value=0.0, max_value=300.0, value=12.0, key="mc_vol")) / 100
            with c:
                mc_inflation = float(st.number_input("Annual inflation (%)", min_value=-50.0, max_value=99.0, value=3.0, key="mc_inflation")) / 100
                mc_fee = float(st.number_input("Annual investment fee (%)", min_value=0.0, max_value=99.0, value=0.5, key="mc_fee")) / 100
                mc_growth = float(st.number_input("Contribution growth (%)", min_value=-50.0, max_value=99.0, value=3.0, key="mc_growth")) / 100
            mc_target = float(st.number_input("Target retirement value (today's money; 0 = no target)", min_value=0.0, value=2_000_000_000.0, step=100_000_000.0, key="mc_target"))
            d, e = st.columns(2)
            with d:
                mc_runs = int(st.select_slider("Simulation paths", options=[1000, 2500, 5000, 10000, 25000, 50000], value=10000))
            with e:
                mc_seed = int(st.number_input("Reproducible random seed", min_value=0, max_value=2_147_483_647, value=42, key="mc_seed"))
            run_mc = st.form_submit_button("RUN MONTE CARLO RETIREMENT ANALYSIS", type="primary", use_container_width=True)
        if run_mc:
            try:
                mc = simulate_retirement_outcomes(mc_age, mc_retire, mc_savings, mc_contribution,
                    mc_return, mc_vol, mc_inflation, mc_fee, mc_growth, mc_target, mc_runs, mc_seed)
                p = mc["real_percentiles_today_currency"]
                m1, m2, m3 = st.columns(3)
                m1.metric("Median retirement value (today's money)", f"{p['p50']:,.0f}")
                m2.metric("Downside P10 (today's money)", f"{p['p10']:,.0f}")
                m3.metric("Upside P90 (today's money)", f"{p['p90']:,.0f}")
                st.metric("Illustrative monthly income · 4% rule on median real value",
                          f"{mc['monthly_income_p50_today_currency_4pct_rule']:,.0f}")
                if mc["probability_meeting_real_target"] is not None:
                    st.metric("Probability of reaching real-value target",
                              f"{mc['probability_meeting_real_target']:.1%}")
                import pandas as pd
                percentile_rows = [{"Percentile": k.upper(), "Nominal at retirement": v,
                                     "Today's money": p[k]} for k, v in mc["nominal_percentiles"].items()]
                st.dataframe(pd.DataFrame(percentile_rows), use_container_width=True, hide_index=True)
                yearly = pd.DataFrame(mc["yearly_percentiles"]).set_index("year")
                st.line_chart(yearly[["real_p10", "real_p50", "real_p90"]], use_container_width=True)
                payload = json.dumps(mc, indent=2, ensure_ascii=False).encode()
                st.download_button("EXPORT MONTE CARLO RESULTS (JSON)", payload,
                                   "ulil_retirement_monte_carlo.json", "application/json")
                st.caption("Annual returns are lognormal scenarios calibrated to the selected arithmetic mean and volatility. Fees reduce expected return; contributions are deposited at year-end. Percentiles are not confidence guarantees, and the 4% withdrawal rule is illustrative.")
            except (ValueError, OverflowError) as exc:
                st.error(f"Retirement simulation could not run: {exc}")

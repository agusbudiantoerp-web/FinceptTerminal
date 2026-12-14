from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st


def _money(value: float, currency: str = "USD") -> str:
    return f"{currency} {value:,.2f}"



def build_lbo_sensitivity(
    entry_ebitda: float,
    entry_multiple: float,
    entry_debt_pct: float,
    ebitda_growth_rates: list[float],
    exit_multiples: list[float],
    holding_years: int,
    cumulative_debt_paydown: float,
    exit_cash: float,
    entry_fees_pct: float = 0.02,
) -> pd.DataFrame:
    """Return gross sponsor MOIC and IRR for each EBITDA-growth / exit-multiple scenario."""
    numeric = {
        "entry_ebitda": entry_ebitda, "entry_multiple": entry_multiple,
        "entry_debt_pct": entry_debt_pct, "cumulative_debt_paydown": cumulative_debt_paydown,
        "exit_cash": exit_cash, "entry_fees_pct": entry_fees_pct,
    }
    for name, value in numeric.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric.") from None
        if not np.isfinite(number):
            raise ValueError(f"{name} must be finite.")
    if entry_ebitda <= 0 or entry_multiple <= 0:
        raise ValueError("Entry EBITDA and entry multiple must be positive.")
    if not 0 <= entry_debt_pct <= 0.9:
        raise ValueError("Entry debt percentage must be between 0% and 90%.")
    if cumulative_debt_paydown < 0 or exit_cash < 0 or entry_fees_pct < 0:
        raise ValueError("Debt paydown, exit cash and entry fees cannot be negative.")
    if isinstance(holding_years, bool) or not isinstance(holding_years, (int, np.integer)) or not 1 <= holding_years <= 10:
        raise ValueError("Holding period must be an integer from 1 to 10 years.")
    growths = np.asarray(ebitda_growth_rates, dtype=float)
    multiples = np.asarray(exit_multiples, dtype=float)
    if growths.ndim != 1 or multiples.ndim != 1 or not len(growths) or not len(multiples):
        raise ValueError("Growth and exit-multiple scenarios must be non-empty one-dimensional lists.")
    if not np.isfinite(growths).all() or np.any(growths <= -1):
        raise ValueError("EBITDA growth scenarios must be finite and greater than -100%.")
    if not np.isfinite(multiples).all() or np.any(multiples <= 0):
        raise ValueError("Exit multiples must be finite and positive.")
    entry_ev = entry_ebitda * entry_multiple
    sponsor_equity = entry_ev * (1 - entry_debt_pct + entry_fees_pct)
    entry_debt = entry_ev * entry_debt_pct
    exit_debt = max(0.0, entry_debt - cumulative_debt_paydown)
    rows = []
    for growth in growths:
        exit_ebitda = entry_ebitda * (1 + float(growth)) ** holding_years
        for multiple in multiples:
            exit_ev = exit_ebitda * float(multiple)
            exit_equity = exit_ev + exit_cash - exit_debt
            moic = exit_equity / sponsor_equity
            irr = moic ** (1 / holding_years) - 1 if moic > 0 else np.nan
            rows.append({
                "EBITDA Growth": float(growth), "Exit Multiple": float(multiple),
                "Exit EBITDA": exit_ebitda, "Exit EV": exit_ev, "Exit Debt": exit_debt,
                "Exit Equity": exit_equity, "Sponsor Equity": sponsor_equity,
                "Gross MOIC": moic, "Gross IRR": irr,
            })
    return pd.DataFrame(rows)

def corporate_finance_page() -> None:
    """Transparent DCF, trading-comps, merger and LBO workbench."""
    st.title("CORPORATE FINANCE & M&A ANALYTICS")
    st.caption(
        "User-input-driven valuation tools. No missing market or company data is fabricated. "
        "Models are simplified analytical workbenches, not transaction opinions."
    )
    tabs = st.tabs(["DCF VALUATION", "TRADING COMPARABLES", "M&A ACCRETION / DILUTION", "LBO RETURNS"])

    with tabs[0]:
        st.subheader("Discounted cash flow")
        a, b, c = st.columns(3)
        with a:
            fcf0 = st.number_input("Latest annual unlevered FCF", value=100.0, step=10.0, help="Use a consistent currency unit, e.g. USD millions.")
            growth = st.number_input("Annual FCF growth (%)", value=8.0, step=0.5) / 100
        with b:
            wacc = st.number_input("WACC (%)", value=10.0, min_value=0.1, step=0.25) / 100
            terminal_growth = st.number_input("Terminal growth (%)", value=3.0, step=0.25) / 100
        with c:
            years = int(st.selectbox("Explicit forecast (years)", [3, 5, 7, 10], index=1))
            net_debt = st.number_input("Net debt (same currency unit)", value=150.0, step=10.0)
            shares = st.number_input("Diluted shares (millions or units)", value=100.0, min_value=0.0001, step=10.0)
        if st.button("CALCULATE DCF", key="run_dcf", type="primary"):
            if wacc <= terminal_growth:
                st.error("WACC harus lebih besar daripada terminal growth.")
            elif fcf0 <= 0 or shares <= 0:
                st.error("FCF dan jumlah saham harus positif.")
            else:
                forecast = [fcf0 * (1 + growth) ** year for year in range(1, years + 1)]
                pv = [cash / (1 + wacc) ** year for year, cash in enumerate(forecast, 1)]
                terminal_value = forecast[-1] * (1 + terminal_growth) / (wacc - terminal_growth)
                pv_terminal = terminal_value / (1 + wacc) ** years
                ev = float(sum(pv) + pv_terminal)
                equity = ev - net_debt
                per_share = equity / shares
                st.metric("ENTERPRISE VALUE", _money(ev))
                x, y, z = st.columns(3)
                x.metric("EQUITY VALUE", _money(equity))
                y.metric("IMPLIED VALUE / SHARE", f"{per_share:,.4f}")
                z.metric("PV OF TERMINAL VALUE", f"{pv_terminal:,.2f}", f"{pv_terminal / ev:.1%} of EV")
                st.dataframe(pd.DataFrame({"Year": range(1, years + 1), "FCF": forecast, "PV of FCF": pv}), hide_index=True, use_container_width=True)
                sens = []
                for discount in [wacc - .02, wacc - .01, wacc, wacc + .01, wacc + .02]:
                    row = {"WACC / g": f"{discount:.1%}"}
                    for g in [terminal_growth - .01, terminal_growth, terminal_growth + .01]:
                        if discount > g:
                            tv = forecast[-1] * (1 + g) / (discount - g)
                            val = (sum(cash / (1 + discount) ** yr for yr, cash in enumerate(forecast, 1)) + tv / (1 + discount) ** years - net_debt) / shares
                            row[f"g={g:.1%}"] = val
                        else:
                            row[f"g={g:.1%}"] = np.nan
                    sens.append(row)
                st.subheader("Sensitivity · implied value per share")
                st.dataframe(pd.DataFrame(sens), hide_index=True, use_container_width=True)
                st.download_button("EXPORT DCF FORECAST CSV", pd.DataFrame({"Year": range(1, years + 1), "FCF": forecast, "PV of FCF": pv}).to_csv(index=False).encode(), "ulil_dcf_forecast.csv", "text/csv")

    with tabs[1]:
        st.subheader("Trading comparables")
        st.caption("Enter observed peer multiples and target-company financials. Peer values are not fetched or invented.")
        a, b, c = st.columns(3)
        with a:
            ebitda = st.number_input("Target LTM EBITDA", value=120.0, step=10.0, key="comp_ebitda")
            net_debt_c = st.number_input("Target net debt", value=200.0, step=10.0, key="comp_debt")
        with b:
            peer_ev_ebitda = st.text_area("Peer EV / EBITDA multiples (comma-separated)", "7.5,8.0,8.8,9.2")
            revenue = st.number_input("Target LTM revenue", value=800.0, step=50.0)
        with c:
            peer_ev_sales = st.text_area("Peer EV / Sales multiples (comma-separated)", "1.1,1.3,1.5,1.7")
            shares_c = st.number_input("Diluted shares", value=100.0, min_value=0.0001, step=10.0, key="comp_shares")
        if st.button("VALUE FROM PEERS", key="run_comps", type="primary"):
            try:
                evm = np.array([float(x.strip()) for x in peer_ev_ebitda.split(",") if x.strip()], dtype=float)
                evs = np.array([float(x.strip()) for x in peer_ev_sales.split(",") if x.strip()], dtype=float)
                if not len(evm) or not len(evs) or np.any(evm <= 0) or np.any(evs <= 0) or ebitda <= 0 or revenue <= 0:
                    raise ValueError("Financial values and peer multiples must be positive.")
                rows = []
                for label, mult, base in [("EV / EBITDA", evm, ebitda), ("EV / Sales", evs, revenue)]:
                    for q, value in [("25th percentile", np.percentile(mult, 25)), ("Median", np.median(mult)), ("75th percentile", np.percentile(mult, 75))]:
                        ev = float(value * base)
                        rows.append({"Method": label, "Statistic": q, "Peer multiple": value, "Enterprise value": ev, "Equity value": ev - net_debt_c, "Value / share": (ev - net_debt_c) / shares_c})
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.download_button("EXPORT COMPARABLES CSV", pd.DataFrame(rows).to_csv(index=False).encode(), "ulil_trading_comps.csv", "text/csv")
            except ValueError as exc:
                st.error(str(exc))

    with tabs[2]:
        st.subheader("Merger accretion / dilution")
        a, b, c = st.columns(3)
        with a:
            acq_ni = st.number_input("Acquirer standalone net income", value=500.0, step=25.0)
            tgt_ni = st.number_input("Target standalone net income", value=100.0, step=10.0)
            synergy = st.number_input("Annual pre-tax synergies", value=40.0, step=5.0)
        with b:
            purchase_price = st.number_input("Equity purchase price", value=900.0, step=25.0)
            stock_pct = st.slider("Stock-funded portion (%)", 0, 100, 50) / 100
            acq_share_price = st.number_input("Acquirer share price", value=50.0, min_value=0.01, step=1.0)
        with c:
            debt_rate = st.number_input("New debt interest (%)", value=7.0, step=0.25) / 100
            tax_rate = st.number_input("Tax rate (%)", value=25.0, min_value=0.0, max_value=60.0, step=1.0) / 100
            acq_shares = st.number_input("Acquirer diluted shares", value=100.0, min_value=0.0001, step=10.0)
        with st.expander("Advanced transaction assumptions", expanded=False):
            debt_pct = st.slider("Debt-funded portion (%)", 0, 100, 30, key="ma_debt_pct") / 100
            debt_rate = st.number_input("Debt interest rate (%)", value=7.0, min_value=0.0, step=0.25, key="ma_debt_rate") / 100
            cash_yield = st.number_input("Cash yield / foregone return (%)", value=3.0, min_value=0.0, step=0.25, key="ma_cash_yield") / 100
            synergy_realization = st.slider("Year-one synergy realization (%)", 0, 100, 70, key="ma_synergy_realization") / 100
            incremental_da = st.number_input("Incremental purchase-accounting D&A", value=0.0, min_value=0.0, step=5.0, key="ma_incremental_da")
            integration_costs = st.number_input("Year-one integration costs", value=0.0, min_value=0.0, step=5.0, key="ma_integration_costs")
        if st.button("RUN ACCRETION / DILUTION", key="run_ma", type="primary"):
            try:
                result = calculate_merger_accretion_dilution(
                    acquirer_net_income=acq_ni, target_net_income=tgt_ni,
                    acquirer_shares=acq_shares, acquirer_share_price=acq_share_price,
                    purchase_price=purchase_price, stock_funding_pct=stock_pct,
                    debt_funding_pct=debt_pct, debt_interest_rate=debt_rate,
                    cash_yield=cash_yield, tax_rate=tax_rate, pretax_synergies=synergy,
                    synergy_realization_pct=synergy_realization,
                    incremental_d_and_a=incremental_da, integration_costs=integration_costs,
                )
                d, e, f = st.columns(3)
                d.metric("YEAR-ONE PRO FORMA EPS", f"{result['year_one_pro_forma_eps']:.4f}")
                e.metric("YEAR-ONE EPS ACCRETION / (DILUTION)", f"{result['year_one_accretion_pct']:+.2f}%")
                f.metric("RUN-RATE EPS ACCRETION / (DILUTION)", f"{result['run_rate_accretion_pct']:+.2f}%")
                st.dataframe(pd.DataFrame([{"Metric": k.replace("_", " ").title(), "Value": v} for k, v in result.items()]), hide_index=True, use_container_width=True)
                st.caption("Year-one model includes partial synergy realization, financing cost, foregone cash yield, incremental purchase-accounting D&A and integration costs. Excludes detailed purchase-price allocation, refinancing schedules, NOLs, fees, share-price feedback and multi-year synergy ramp.")
            except ValueError as exc:
                st.error(str(exc))

    with tabs[3]:
        st.subheader("Leveraged buyout return model")
        a, b, c = st.columns(3)
        with a:
            entry_ebitda = st.number_input("Entry EBITDA", value=100.0, step=10.0)
            entry_multiple = st.number_input("Entry EV / EBITDA", value=8.0, min_value=0.1, step=0.25)
            debt_pct = st.slider("Entry debt / purchase EV (%)", 0, 90, 60) / 100
        with b:
            ebitda_growth = st.number_input("Annual EBITDA growth (%)", value=8.0, step=0.5) / 100
            exit_multiple = st.number_input("Exit EV / EBITDA", value=8.0, min_value=0.1, step=0.25)
            holding_years = int(st.selectbox("Holding period (years)", [3, 4, 5, 6, 7], index=2))
        with c:
            debt_paydown = st.number_input("Cumulative debt paydown", value=100.0, step=10.0)
            exit_cash = st.number_input("Exit cash balance", value=25.0, step=5.0)
            fees_pct = st.number_input("Entry fees (% of EV)", value=2.0, step=0.25) / 100
        if st.button("CALCULATE LBO RETURNS", key="run_lbo", type="primary"):
            if entry_ebitda <= 0:
                st.error("Entry EBITDA must be positive.")
            else:
                entry_ev = entry_ebitda * entry_multiple
                entry_debt = entry_ev * debt_pct
                sponsor_equity = entry_ev - entry_debt + entry_ev * fees_pct
                exit_ebitda = entry_ebitda * (1 + ebitda_growth) ** holding_years
                exit_ev = exit_ebitda * exit_multiple
                exit_debt = max(0.0, entry_debt - debt_paydown)
                exit_equity = exit_ev + exit_cash - exit_debt
                moic = exit_equity / sponsor_equity if sponsor_equity > 0 else np.nan
                irr = moic ** (1 / holding_years) - 1 if moic > 0 else np.nan
                x, y, z = st.columns(3)
                x.metric("SPONSOR EQUITY", _money(sponsor_equity))
                y.metric("MOIC", f"{moic:.2f}x" if np.isfinite(moic) else "—")
                z.metric("GROSS IRR", f"{irr:.2%}" if np.isfinite(irr) else "—")
                st.write(f"Entry EV: {_money(entry_ev)} · Exit EBITDA: {_money(exit_ebitda)} · Exit EV: {_money(exit_ev)} · Exit debt: {_money(exit_debt)} · Exit equity: {_money(exit_equity)}")
                growth_scenarios = [ebitda_growth - .05, ebitda_growth, ebitda_growth + .05]
                exit_scenarios = [max(.1, exit_multiple - 1), exit_multiple, exit_multiple + 1]
                sensitivity = build_lbo_sensitivity(
                    entry_ebitda, entry_multiple, debt_pct, growth_scenarios,
                    exit_scenarios, holding_years, debt_paydown, exit_cash, fees_pct,
                )
                st.subheader("LBO sensitivity · gross sponsor returns")
                st.caption("Scenario grid varies annual EBITDA growth by ±5 percentage points and exit EV / EBITDA by ±1. Gross returns exclude interim distributions and detailed debt-interest/cash-sweep schedules.")
                st.dataframe(sensitivity, hide_index=True, use_container_width=True)
                st.download_button("EXPORT LBO SENSITIVITY CSV", sensitivity.to_csv(index=False).encode(), "ulil_lbo_sensitivity.csv", "text/csv")

                with st.expander("OPERATING CASH FLOW & DEBT PAYDOWN WATERFALL", expanded=False):
                    st.caption("Builds an annual cash flow and debt schedule from explicit operating assumptions. It is separate from the simplified manual cumulative-paydown sensitivity above.")
                    d1, d2, d3 = st.columns(3)
                    with d1:
                        schedule_interest = st.number_input("Cash interest rate (%)", min_value=0.0, max_value=100.0, value=8.0, step=0.25, key="lbo_schedule_interest") / 100
                        schedule_tax = st.number_input("Cash tax rate (%)", min_value=0.0, max_value=100.0, value=25.0, step=1.0, key="lbo_schedule_tax") / 100
                    with d2:
                        schedule_da = st.number_input("D&A / EBITDA (%)", min_value=0.0, max_value=100.0, value=15.0, step=1.0, key="lbo_schedule_da") / 100
                        schedule_capex = st.number_input("Capex / EBITDA (%)", min_value=0.0, max_value=100.0, value=20.0, step=1.0, key="lbo_schedule_capex") / 100
                    with d3:
                        schedule_nwc = st.number_input("NWC investment / incremental EBITDA (%)", min_value=0.0, max_value=100.0, value=5.0, step=1.0, key="lbo_schedule_nwc") / 100
                        schedule_amort = st.number_input("Mandatory amortization / initial debt (%)", min_value=0.0, max_value=100.0, value=5.0, step=1.0, key="lbo_schedule_amort") / 100
                    schedule_sweep = st.slider("Excess cash sweep (%)", 0, 100, 75, key="lbo_schedule_sweep") / 100
                    if st.button("BUILD ANNUAL DEBT SCHEDULE", key="run_lbo_debt_schedule"):
                        try:
                            schedule, schedule_summary = simulate_lbo_debt_schedule(
                                entry_ebitda=entry_ebitda, entry_multiple=entry_multiple,
                                entry_debt_pct=debt_pct, ebitda_growth=ebitda_growth,
                                holding_years=holding_years, exit_multiple=exit_multiple,
                                debt_interest_rate=schedule_interest, tax_rate=schedule_tax,
                                da_pct_ebitda=schedule_da, capex_pct_ebitda=schedule_capex,
                                nwc_pct_incremental_ebitda=schedule_nwc,
                                mandatory_amortization_pct=schedule_amort,
                                cash_sweep_pct=schedule_sweep, entry_fees_pct=fees_pct,
                                exit_cash=exit_cash,
                            )
                            a, b, c = st.columns(3)
                            a.metric("SCHEDULE EXIT DEBT", _money(schedule_summary["exit_debt"]))
                            b.metric("SCHEDULE MOIC", f'{schedule_summary["gross_moic"]:.2f}x')
                            c.metric("SCHEDULE GROSS IRR", f'{schedule_summary["gross_irr"]:.2%}')
                            st.dataframe(schedule, hide_index=True, use_container_width=True)
                            st.download_button("EXPORT ANNUAL DEBT SCHEDULE CSV",
                                schedule.to_csv(index=False).encode(),
                                "ulil_lbo_annual_debt_schedule.csv", "text/csv")
                            st.caption("Cash taxes use max(EBIT minus cash interest, 0) × tax rate; NWC investment applies only to positive incremental EBITDA. No depreciation tax shields beyond this simplified taxable-income proxy, debt tranches, covenants, revolver, refinancing, interim sponsor distributions or tax-loss carryforwards.")
                        except ValueError as exc:
                            st.error(str(exc))

                st.caption("Simplified single-entry/single-exit LBO. Debt paydown is user-entered cumulative paydown; interest, cash sweeps, interim distributions, fees at exit and tax leakage are not modeled.")


def calculate_merger_accretion_dilution(
    acquirer_net_income: float,
    target_net_income: float,
    acquirer_shares: float,
    acquirer_share_price: float,
    purchase_price: float,
    stock_funding_pct: float,
    debt_funding_pct: float,
    debt_interest_rate: float,
    cash_yield: float,
    tax_rate: float,
    pretax_synergies: float = 0.0,
    synergy_realization_pct: float = 1.0,
    incremental_d_and_a: float = 0.0,
    integration_costs: float = 0.0,
) -> dict:
    """Transparent year-one and run-rate merger EPS bridge; rates and percentages are decimals."""
    values = {
        "acquirer_net_income": acquirer_net_income, "target_net_income": target_net_income,
        "acquirer_shares": acquirer_shares, "acquirer_share_price": acquirer_share_price,
        "purchase_price": purchase_price, "stock_funding_pct": stock_funding_pct,
        "debt_funding_pct": debt_funding_pct, "debt_interest_rate": debt_interest_rate,
        "cash_yield": cash_yield, "tax_rate": tax_rate, "pretax_synergies": pretax_synergies,
        "synergy_realization_pct": synergy_realization_pct, "incremental_d_and_a": incremental_d_and_a,
        "integration_costs": integration_costs,
    }
    for name, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric.") from None
        if not np.isfinite(number):
            raise ValueError(f"{name} must be finite.")
    if acquirer_net_income <= 0 or acquirer_shares <= 0 or acquirer_share_price <= 0:
        raise ValueError("Acquirer net income, shares and share price must be positive.")
    if target_net_income < 0 or purchase_price < 0 or pretax_synergies < 0 or incremental_d_and_a < 0 or integration_costs < 0:
        raise ValueError("Target income, purchase price, synergies, D&A and integration costs cannot be negative.")
    for name, value in (("stock_funding_pct", stock_funding_pct), ("debt_funding_pct", debt_funding_pct),
                        ("tax_rate", tax_rate), ("synergy_realization_pct", synergy_realization_pct)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    if stock_funding_pct + debt_funding_pct > 1 + 1e-12:
        raise ValueError("Stock and debt funding percentages cannot exceed 100% combined.")
    if debt_interest_rate < 0 or cash_yield < 0:
        raise ValueError("Debt interest and cash yield cannot be negative.")
    stock_value = purchase_price * stock_funding_pct
    debt_value = purchase_price * debt_funding_pct
    cash_value = purchase_price - stock_value - debt_value
    new_shares = stock_value / acquirer_share_price
    interest_expense = debt_value * debt_interest_rate
    foregone_cash_income = cash_value * cash_yield
    after_tax_financing = (interest_expense + foregone_cash_income) * (1 - tax_rate)
    realized_synergy = pretax_synergies * synergy_realization_pct
    after_tax_synergy = realized_synergy * (1 - tax_rate)
    after_tax_amortization = incremental_d_and_a * (1 - tax_rate)
    after_tax_integration = integration_costs * (1 - tax_rate)
    standalone_eps = acquirer_net_income / acquirer_shares
    pro_forma_shares = acquirer_shares + new_shares
    base_earnings = acquirer_net_income + target_net_income
    run_rate_ni = base_earnings + after_tax_synergy - after_tax_financing - after_tax_amortization
    year_one_ni = run_rate_ni - after_tax_integration
    run_rate_eps = run_rate_ni / pro_forma_shares
    year_one_eps = year_one_ni / pro_forma_shares
    return {
        "standalone_eps": standalone_eps, "year_one_pro_forma_eps": year_one_eps,
        "run_rate_pro_forma_eps": run_rate_eps,
        "year_one_accretion_pct": (year_one_eps / standalone_eps - 1) * 100,
        "run_rate_accretion_pct": (run_rate_eps / standalone_eps - 1) * 100,
        "pro_forma_net_income_year_one": year_one_ni, "pro_forma_net_income_run_rate": run_rate_ni,
        "pro_forma_shares": pro_forma_shares, "new_shares_issued": new_shares,
        "stock_consideration": stock_value, "debt_funding": debt_value, "cash_funding": cash_value,
        "pretax_interest_expense": interest_expense, "after_tax_foregone_cash_income": foregone_cash_income * (1-tax_rate),
        "after_tax_synergies": after_tax_synergy, "after_tax_incremental_d_and_a": after_tax_amortization,
        "after_tax_integration_costs": after_tax_integration,
    }


def simulate_lbo_debt_schedule(
    entry_ebitda: float,
    entry_multiple: float,
    entry_debt_pct: float,
    ebitda_growth: float,
    holding_years: int,
    exit_multiple: float,
    debt_interest_rate: float,
    tax_rate: float,
    da_pct_ebitda: float,
    capex_pct_ebitda: float,
    nwc_pct_incremental_ebitda: float = 0.0,
    mandatory_amortization_pct: float = 0.0,
    cash_sweep_pct: float = 1.0,
    entry_fees_pct: float = 0.02,
    exit_cash: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Annual simplified LBO operating cash flow and debt paydown waterfall."""
    values = {
        "entry_ebitda": entry_ebitda, "entry_multiple": entry_multiple,
        "entry_debt_pct": entry_debt_pct, "ebitda_growth": ebitda_growth,
        "exit_multiple": exit_multiple, "debt_interest_rate": debt_interest_rate,
        "tax_rate": tax_rate, "da_pct_ebitda": da_pct_ebitda,
        "capex_pct_ebitda": capex_pct_ebitda,
        "nwc_pct_incremental_ebitda": nwc_pct_incremental_ebitda,
        "mandatory_amortization_pct": mandatory_amortization_pct,
        "cash_sweep_pct": cash_sweep_pct, "entry_fees_pct": entry_fees_pct,
        "exit_cash": exit_cash,
    }
    for name, value in values.items():
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be numeric, not boolean.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric.") from None
        if not np.isfinite(number):
            raise ValueError(f"{name} must be finite.")
    if entry_ebitda <= 0 or entry_multiple <= 0 or exit_multiple <= 0:
        raise ValueError("Entry EBITDA and entry/exit multiples must be positive.")
    if not 0 <= entry_debt_pct <= 0.9:
        raise ValueError("Entry debt percentage must be between 0 and 0.9.")
    if ebitda_growth <= -1:
        raise ValueError("EBITDA growth must be greater than -100%.")
    if isinstance(holding_years, bool) or not isinstance(holding_years, (int, np.integer)) or not 1 <= holding_years <= 10:
        raise ValueError("Holding period must be an integer from 1 to 10.")
    for name, value in (("debt_interest_rate", debt_interest_rate), ("tax_rate", tax_rate),
                        ("da_pct_ebitda", da_pct_ebitda), ("capex_pct_ebitda", capex_pct_ebitda),
                        ("nwc_pct_incremental_ebitda", nwc_pct_incremental_ebitda),
                        ("mandatory_amortization_pct", mandatory_amortization_pct),
                        ("cash_sweep_pct", cash_sweep_pct), ("entry_fees_pct", entry_fees_pct)):
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    if exit_cash < 0:
        raise ValueError("Exit cash cannot be negative.")
    entry_ev = entry_ebitda * entry_multiple
    initial_debt = entry_ev * entry_debt_pct
    sponsor_equity = entry_ev - initial_debt + entry_ev * entry_fees_pct
    debt = initial_debt
    prior_ebitda = entry_ebitda
    rows = []
    for year in range(1, holding_years + 1):
        ebitda = entry_ebitda * (1 + ebitda_growth) ** year
        da = ebitda * da_pct_ebitda
        capex = ebitda * capex_pct_ebitda
        delta_nwc = max(0.0, ebitda - prior_ebitda) * nwc_pct_incremental_ebitda
        interest = debt * debt_interest_rate
        ebit = ebitda - da
        cash_tax = max(0.0, ebit - interest) * tax_rate
        cash_flow_before_debt = ebitda - interest - cash_tax - capex - delta_nwc
        mandatory = min(debt, initial_debt * mandatory_amortization_pct)
        after_mandatory = max(0.0, cash_flow_before_debt - mandatory)
        sweep = min(max(0.0, debt - mandatory), after_mandatory * cash_sweep_pct)
        total_paydown = mandatory + sweep
        ending_debt = max(0.0, debt - total_paydown)
        retained_cash = max(0.0, cash_flow_before_debt - total_paydown)
        row = {
            "Year": year, "EBITDA": ebitda, "D&A": da, "EBIT": ebit,
            "Beginning Debt": debt, "Cash Interest": interest, "Cash Taxes": cash_tax,
            "Capital Expenditure": capex, "Change in NWC": delta_nwc,
            "Cash Flow Before Debt Paydown": cash_flow_before_debt,
            "Mandatory Amortization": mandatory, "Cash Sweep": sweep,
            "Total Debt Paydown": total_paydown, "Ending Debt": ending_debt,
            "Retained Cash": retained_cash,
        }
        if not np.isfinite(np.asarray(list(row.values()), dtype=float)).all():
            raise ValueError("LBO debt schedule produced non-finite results.")
        rows.append(row)
        debt, prior_ebitda = ending_debt, ebitda
    schedule = pd.DataFrame(rows)
    exit_ebitda = float(schedule.iloc[-1]["EBITDA"])
    exit_ev = exit_ebitda * exit_multiple
    exit_equity = exit_ev + exit_cash - debt
    moic = exit_equity / sponsor_equity
    irr = moic ** (1 / holding_years) - 1 if moic > 0 else float("nan")
    summary = {
        "entry_enterprise_value": entry_ev, "initial_debt": initial_debt,
        "sponsor_equity": sponsor_equity, "exit_ebitda": exit_ebitda,
        "exit_enterprise_value": exit_ev, "exit_debt": debt,
        "exit_equity_value": exit_equity, "gross_moic": moic, "gross_irr": irr,
    }
    if not np.isfinite(np.asarray(list(summary.values()), dtype=float)).all():
        raise ValueError("LBO return summary produced non-finite results.")
    return schedule, summary

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st


def _money(value: float, currency: str = "USD") -> str:
    return f"{currency} {value:,.2f}"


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
        if st.button("RUN ACCRETION / DILUTION", key="run_ma", type="primary"):
            if acq_ni <= 0 or acq_shares <= 0 or acq_share_price <= 0 or purchase_price < 0:
                st.error("Periksa net income, harga saham, purchase price dan jumlah saham.")
            else:
                stock_value = purchase_price * stock_pct
                debt_value = purchase_price - stock_value
                new_shares = stock_value / acq_share_price
                after_tax_synergy = synergy * (1 - tax_rate)
                after_tax_interest = debt_value * debt_rate * (1 - tax_rate)
                pro_forma_ni = acq_ni + tgt_ni + after_tax_synergy - after_tax_interest
                pro_forma_shares = acq_shares + new_shares
                standalone_eps = acq_ni / acq_shares
                pro_forma_eps = pro_forma_ni / pro_forma_shares
                accretion = pro_forma_eps / standalone_eps - 1
                d, e, f = st.columns(3)
                d.metric("PRO FORMA EPS", f"{pro_forma_eps:.4f}")
                e.metric("EPS ACCRETION / (DILUTION)", f"{accretion:+.2%}")
                f.metric("NEW SHARES ISSUED", f"{new_shares:,.3f}")
                st.write(f"Stock consideration: {_money(stock_value)} · New debt: {_money(debt_value)} · After-tax synergy: {_money(after_tax_synergy)} · After-tax interest: {_money(after_tax_interest)}")
                st.caption("Simplified annual run-rate model. Excludes purchase-accounting amortisation, fees, refinancing, tax attributes, integration timing and financing constraints.")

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
                st.caption("Simplified single-entry/single-exit LBO. Debt paydown is user-entered cumulative paydown; interest, cash sweeps, interim distributions, fees at exit and tax leakage are not modeled.")

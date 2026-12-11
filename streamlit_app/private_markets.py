from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _xirr(cashflows, dates):
    if len(cashflows) < 2 or min(dates) == max(dates):
        return np.nan
    days = np.array([(d - dates[0]).days / 365.0 for d in dates], dtype=float)
    values = np.asarray(cashflows, dtype=float)
    if not (np.any(values < 0) and np.any(values > 0)):
        return np.nan
    def npv(rate):
        return float(np.sum(values / np.power(1 + rate, days)))
    low, high = -0.9999, 10.0
    f_low, f_high = npv(low), npv(high)
    while f_low * f_high > 0 and high < 1e6:
        high *= 2
        f_high = npv(high)
    if f_low * f_high > 0:
        return np.nan
    for _ in range(200):
        mid = (low + high) / 2
        f_mid = npv(mid)
        if abs(f_mid) < 1e-8:
            return mid
        if f_low * f_mid <= 0:
            high, f_high = mid, f_mid
        else:
            low, f_low = mid, f_mid
    return (low + high) / 2


def private_markets_page():
    st.title("PRIVATE MARKETS, PE / VC & ALTERNATIVE INVESTMENTS")
    st.caption("Analytical models for private-fund performance, venture financing and simplified exit waterfalls. User-entered assumptions; not legal, tax, or investment advice.")
    tabs = st.tabs(["Fund Performance", "VC Financing & Dilution", "Exit Waterfall"])
    with tabs[0]:
        st.subheader("Private capital cash-flow performance")
        default = "2022-01-15,-10000000,Initial commitment\n2022-07-15,-2000000,Capital call\n2023-06-30,1500000,Distribution\n2024-06-30,2500000,Distribution\n2025-06-30,3000000,Distribution\n2026-12-01,9000000,Residual NAV / exit"
        raw = st.text_area("Cash flows · ISO date, amount (+ distribution / - contribution), description", default, height=190, key="pe_cashflows")
        rows = []
        try:
            for line in raw.splitlines():
                if not line.strip():
                    continue
                parts = line.split(",", 2)
                if len(parts) < 2:
                    raise ValueError("Each row needs date and amount.")
                rows.append((date.fromisoformat(parts[0].strip()), float(parts[1].strip()), parts[2].strip() if len(parts) > 2 else ""))
            rows.sort(key=lambda x: x[0])
            if len(rows) < 2:
                raise ValueError("At least two cash flows are required.")
            dates = [x[0] for x in rows]
            flows = np.array([x[1] for x in rows], dtype=float)
            if not np.any(flows < 0) or not np.any(flows > 0):
                raise ValueError("Cash flows must contain both contributions and distributions.")
            paid_in = float(-flows[flows < 0].sum())
            distributed = float(flows[flows > 0].sum())
            tvpi = distributed / paid_in if paid_in else np.nan
            dpi = distributed / paid_in if paid_in else np.nan
            irr = _xirr(flows, dates)
            nav = float(st.number_input("Residual NAV not included in cash-flow rows", min_value=0.0, value=0.0, step=100000.0, key="pe_nav"))
            rvpi = nav / paid_in if paid_in else np.nan
            total_tvpi = (distributed + nav) / paid_in if paid_in else np.nan
            a, b, c, d = st.columns(4)
            a.metric("Paid-in capital", f"{paid_in:,.0f}")
            b.metric("DPI", f"{dpi:.3f}x")
            c.metric("RVPI", f"{rvpi:.3f}x")
            d.metric("TVPI", f"{total_tvpi:.3f}x")
            st.metric("XIRR", f"{irr*100:.2f}%" if np.isfinite(irr) else "Not solvable")
            frame = pd.DataFrame(rows, columns=["Date", "Cash Flow", "Description"])
            frame["Cumulative net cash flow"] = frame["Cash Flow"].cumsum()
            st.dataframe(frame, use_container_width=True, hide_index=True)
            fig = go.Figure(go.Bar(x=frame["Date"], y=frame["Cash Flow"], name="Cash flow"))
            fig.update_layout(template="plotly_dark", height=330, title="Fund cash-flow timeline")
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("EXPORT FUND CASH FLOWS", frame.to_csv(index=False).encode(), "private_fund_cashflows.csv", "text/csv")
        except Exception as exc:
            st.error(f"Cash-flow input error: {exc}")
        st.caption("DPI = distributions / paid-in; RVPI = residual NAV / paid-in; TVPI = (distributions + residual NAV) / paid-in. XIRR uses actual calendar days and a numerical root solver.")
    with tabs[1]:
        st.subheader("Venture financing round & dilution")
        a, b, c = st.columns(3)
        with a: pre = float(st.number_input("Pre-money valuation", min_value=1.0, value=40000000.0, step=1000000.0))
        with b: investment = float(st.number_input("New investment", min_value=1.0, value=10000000.0, step=500000.0))
        with c: option_pool = float(st.number_input("Post-money option pool (%)", min_value=0.0, max_value=50.0, value=10.0, step=1.0)) / 100
        founders = float(st.number_input("Founder shares before round", min_value=1.0, value=10000000.0, step=100000.0))
        post = pre + investment
        investor_pct = investment / post
        pool_pct = option_pool
        founder_pct = max(0.0, 1.0 - investor_pct - pool_pct)
        if founder_pct < 0:
            st.error("Option pool and new-money ownership exceed 100%.")
        else:
            ownership = pd.DataFrame([
                {"Holder": "Founders / existing holders", "Post-money ownership %": founder_pct * 100},
                {"Holder": "New investor", "Post-money ownership %": investor_pct * 100},
                {"Holder": "Option pool (post-money)", "Post-money ownership %": pool_pct * 100},
            ])
            x, y, z = st.columns(3)
            x.metric("Post-money valuation", f"{post:,.0f}")
            y.metric("New investor ownership", f"{investor_pct*100:.2f}%")
            z.metric("Founder dilution", f"{(1-founder_pct)*100:.2f}%")
            st.dataframe(ownership, use_container_width=True, hide_index=True)
            fig = go.Figure(go.Pie(labels=ownership["Holder"], values=ownership["Post-money ownership %"], hole=.5))
            fig.update_layout(template="plotly_dark", height=360, title="Post-round ownership")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Illustrative fully diluted ownership. Founder share count input: {founders:,.0f}. This simplified model assumes a post-money option pool and does not model SAFEs, notes, liquidation preferences, warrants, anti-dilution, or multiple share classes.")
    with tabs[2]:
        st.subheader("Simplified exit proceeds waterfall")
        a, b, c = st.columns(3)
        with a: exit_value = float(st.number_input("Equity exit value", min_value=0.0, value=80000000.0, step=1000000.0))
        with b: pref_invested = float(st.number_input("Preferred invested capital", min_value=0.0, value=10000000.0, step=500000.0))
        with c: pref_multiple = float(st.number_input("Liquidation preference multiple", min_value=0.0, value=1.0, step=0.25))
        participation = st.selectbox("Preferred security", ["Non-participating preferred", "Participating preferred"])
        common_pct = float(st.number_input("Common holders' fully diluted ownership (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0)) / 100
        pref_pct = 1 - common_pct
        preference = pref_invested * pref_multiple
        if participation == "Non-participating preferred":
            pref_as_common = exit_value * pref_pct
            pref_take = min(exit_value, max(preference, pref_as_common))
            common_take = max(0.0, exit_value - pref_take)
        else:
            pref_take = min(exit_value, preference)
            residual = max(0.0, exit_value - pref_take)
            common_take = residual * common_pct
            pref_take += residual * pref_pct
        waterfall = pd.DataFrame([
            {"Security": "Preferred investor", "Proceeds": pref_take},
            {"Security": "Common holders", "Proceeds": common_take},
        ])
        st.dataframe(waterfall, use_container_width=True, hide_index=True)
        fig = go.Figure(go.Bar(x=waterfall["Security"], y=waterfall["Proceeds"], text=waterfall["Proceeds"].map(lambda v: f"{v:,.0f}"), textposition="auto"))
        fig.update_layout(template="plotly_dark", height=330, title="Illustrative exit proceeds")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Simplified two-class waterfall only. Real preferred terms can include seniority, participation caps, conversion elections, dividends, pay-to-play, carve-outs, management incentive plans, and legal definitions of proceeds.")

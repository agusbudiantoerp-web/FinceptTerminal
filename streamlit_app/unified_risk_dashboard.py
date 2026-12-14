from __future__ import annotations

from statistics import NormalDist
import math

import numpy as np
import pandas as pd
import streamlit as st

from portfolio_ledger import list_accounts, account_snapshot


def build_risk_snapshot(accounts: list[dict], snapshots: dict[str, dict],
                        marks: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Value paper positions at explicit marks; never convert currencies implicitly."""
    position_rows = []
    account_rows = []
    for account in accounts:
        account_id = account["account_id"]
        snap = snapshots[account_id]
        currency = str(account["currency"]).upper()
        market_value = 0.0
        unrealized = 0.0
        for pos in snap["positions"]:
            symbol = str(pos["symbol"]).upper()
            mark = marks.get(symbol)
            if mark is None or not np.isfinite(float(mark)) or float(mark) <= 0:
                continue
            qty = float(pos["quantity"])
            avg = float(pos["average_cost"])
            value = qty * float(mark)
            upnl = qty * (float(mark) - avg)
            market_value += value
            unrealized += upnl
            position_rows.append({
                "Account ID": account_id, "Currency": currency, "Symbol": symbol,
                "Quantity": qty, "Average Cost": avg, "Mark Price": float(mark),
                "Market Value": value, "Unrealized P&L": upnl,
                "Realized P&L": float(pos.get("realized_pnl", 0.0)),
                "Mark Status": "MARK PROVIDED" if symbol in marks else "MISSING",
            })
        cash = float(snap["cash"])
        account_rows.append({
            "Account ID": account_id, "Account Name": account["account_name"],
            "Currency": currency, "Cash": cash, "Gross Exposure": market_value,
            "Equity (cash + marked positions)": cash + market_value,
            "Unrealized P&L": unrealized, "Realized P&L": float(snap["realized_pnl"]),
            "Positions Valued": sum(1 for p in snap["positions"] if p["symbol"].upper() in marks),
            "Positions Total": len(snap["positions"]),
        })
    positions = pd.DataFrame(position_rows)
    account_frame = pd.DataFrame(account_rows)
    if positions.empty:
        concentration = pd.DataFrame(columns=["Currency", "Symbol", "Market Value", "Weight %"])
    else:
        concentration = positions.groupby(["Currency", "Symbol"], as_index=False)["Market Value"].sum()
        concentration["Currency Total"] = concentration.groupby("Currency")["Market Value"].transform("sum")
        concentration["Weight %"] = np.where(
            concentration["Currency Total"] > 0,
            concentration["Market Value"] / concentration["Currency Total"] * 100, 0.0)
        concentration = concentration.drop(columns=["Currency Total"]).sort_values(
            ["Currency", "Market Value"], ascending=[True, False])
    return account_frame, positions, concentration


def concentration_metrics(concentration: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if concentration.empty:
        return pd.DataFrame(columns=["Currency", "Holdings", "Top 1 Weight %", "Top 5 Weight %", "HHI"])
    for currency, group in concentration.groupby("Currency"):
        weights = group["Weight %"].astype(float) / 100.0
        rows.append({
            "Currency": currency, "Holdings": len(group),
            "Top 1 Weight %": float(weights.nlargest(1).sum() * 100),
            "Top 5 Weight %": float(weights.nlargest(5).sum() * 100),
            "HHI": float((weights ** 2).sum()),
        })
    return pd.DataFrame(rows)


def stress_test(positions: pd.DataFrame, shocks: dict[str, float]) -> pd.DataFrame:
    if positions.empty:
        return pd.DataFrame(columns=["Currency", "Scenario", "P&L Impact"])
    rows = []
    for scenario, shock in shocks.items():
        if not np.isfinite(float(shock)) or float(shock) < -1:
            raise ValueError("Stress shock must be finite and not below -100%.")
        grouped = positions.assign(
            Impact=positions["Market Value"].astype(float) * float(shock)
        ).groupby("Currency", as_index=False)["Impact"].sum()
        for _, item in grouped.iterrows():
            rows.append({"Currency": item["Currency"], "Scenario": scenario,
                         "Shock %": float(shock) * 100, "P&L Impact": float(item["Impact"])})
    return pd.DataFrame(rows)


def calculate_var_cvar(returns: pd.Series, confidence: float = 0.95) -> dict[str, float | int]:
    values = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 30:
        raise ValueError("VaR/CVaR requires at least 30 valid daily portfolio returns.")
    if not 0.90 <= confidence <= 0.99:
        raise ValueError("Confidence must be between 90% and 99%.")
    if np.any(values <= -1.0):
        raise ValueError("Daily portfolio returns must be greater than -100%.")
    losses = -values
    var_hist = float(np.quantile(losses, confidence))
    tail = losses[losses >= var_hist]
    cvar_hist = max(var_hist, float(tail.mean())) if len(tail) else var_hist
    mu = float(values.mean())
    sigma = float(values.std(ddof=1))
    z = NormalDist().inv_cdf(float(confidence))
    density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    parametric_var = -mu + z * sigma
    parametric_cvar = -mu + sigma * density / (1.0 - float(confidence))
    # Square-root-of-time scaling is a transparent approximation, not a
    # full multi-period revaluation or a guarantee under serial dependence.
    wealth = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
    drawdowns = wealth / peaks - 1.0
    annual_volatility = sigma * math.sqrt(252.0)
    return {
        "Observations": int(len(values)), "Confidence": confidence,
        "Historical VaR (1D)": var_hist, "Historical CVaR (1D)": cvar_hist,
        "Parametric VaR (1D)": float(parametric_var),
        "Parametric CVaR (1D)": float(parametric_cvar),
        "Historical VaR (10D approx.)": var_hist * math.sqrt(10.0),
        "Historical CVaR (10D approx.)": cvar_hist * math.sqrt(10.0),
        "Parametric VaR (10D approx.)": float(parametric_var * math.sqrt(10.0)),
        "Parametric CVaR (10D approx.)": float(parametric_cvar * math.sqrt(10.0)),
        "Daily Mean Return": mu, "Daily Volatility": sigma,
        "Annualized Volatility": float(annual_volatility),
        "Maximum Drawdown": float(drawdowns.min()),
        "Worst Daily Return": float(values.min()),
        "Return Skewness": float(pd.Series(values).skew()),
        "Excess Kurtosis": float(pd.Series(values).kurt()),
    }


def unified_risk_dashboard_page() -> None:
    st.title("UNIFIED PORTFOLIO RISK DASHBOARD")
    st.caption("Multi-account paper portfolio exposure · concentration · scenario stress · return-series VaR/CVaR.")
    st.info("Valuasi menggunakan mark price yang Anda masukkan. Akun dengan mata uang berbeda ditampilkan terpisah; tidak ada konversi FX otomatis.")
    accounts = list_accounts()
    snapshots = {a["account_id"]: account_snapshot(a["account_id"]) for a in accounts}
    symbols = sorted({p["symbol"].upper() for s in snapshots.values() for p in s["positions"]})
    st.subheader("Market marks")
    marks = {}
    if symbols:
        cols = st.columns(min(3, len(symbols)))
        for i, symbol in enumerate(symbols):
            avg_values = [float(p["average_cost"]) for s in snapshots.values()
                          for p in s["positions"] if p["symbol"].upper() == symbol]
            default = float(np.mean(avg_values)) if avg_values else 1.0
            marks[symbol] = cols[i % len(cols)].number_input(
                f"{symbol} · mark price", min_value=0.000001, value=max(default, 0.000001),
                key=f"unified_risk_mark_{symbol}")
        st.caption("Nilai awal mark hanya referensi average cost, bukan harga pasar terkini. Perbarui dengan harga yang Anda verifikasi.")
    account_frame, positions, concentration = build_risk_snapshot(accounts, snapshots, marks)
    st.subheader("Account exposure")
    if account_frame.empty:
        st.info("Belum ada akun.")
    else:
        st.dataframe(account_frame, use_container_width=True, hide_index=True)
        currency_totals = account_frame.groupby("Currency", as_index=False)[
            ["Cash", "Gross Exposure", "Equity (cash + marked positions)", "Unrealized P&L", "Realized P&L"]
        ].sum()
        st.subheader("Currency-separated portfolio totals")
        st.dataframe(currency_totals, use_container_width=True, hide_index=True)
        st.download_button("EXPORT ACCOUNT RISK CSV", account_frame.to_csv(index=False).encode(),
                           "ulil_unified_account_risk.csv", "text/csv")
    st.subheader("Position exposure & concentration")
    if positions.empty:
        st.warning("Belum ada posisi yang dapat dinilai.")
    else:
        st.dataframe(positions, use_container_width=True, hide_index=True)
        st.dataframe(concentration_metrics(concentration), use_container_width=True, hide_index=True)
        st.download_button("EXPORT POSITION RISK CSV", positions.to_csv(index=False).encode(),
                           "ulil_unified_position_risk.csv", "text/csv")
        st.download_button("EXPORT CONCENTRATION CSV", concentration.to_csv(index=False).encode(),
                           "ulil_portfolio_concentration.csv", "text/csv")
    st.subheader("Portfolio stress scenarios")
    shocks = {
        "Broad market -5%": -0.05, "Broad market -10%": -0.10,
        "Broad market -20%": -0.20, "Broad market +10%": 0.10,
    }
    stress = stress_test(positions, shocks)
    if not stress.empty:
        st.dataframe(stress, use_container_width=True, hide_index=True)
        st.download_button("EXPORT STRESS TEST CSV", stress.to_csv(index=False).encode(),
                           "ulil_portfolio_stress.csv", "text/csv")
    st.caption("Stress scenarios are deterministic parallel shocks, not forecasts. Short positions and derivatives are not represented in the current long-only ledger.")
    st.subheader("Historical & parametric VaR / CVaR")
    st.caption("Upload a daily portfolio return series (decimal returns, e.g. 0.01 = +1%). Do not upload individual asset returns as if they were portfolio returns.")
    template = pd.DataFrame({"Date": pd.date_range(end=pd.Timestamp.today().normalize(), periods=35),
                             "Portfolio Return": [0.0] * 35})
    st.download_button("DOWNLOAD RETURN CSV TEMPLATE", template.to_csv(index=False).encode(),
                       "ulil_portfolio_daily_returns_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload daily portfolio returns CSV", type=["csv"], key="unified_risk_returns")
    confidence = st.selectbox("VaR confidence", [0.90, 0.95, 0.99], index=1)
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
            if "Portfolio Return" not in frame.columns:
                raise ValueError("CSV must contain a 'Portfolio Return' column.")
            metrics = calculate_var_cvar(frame["Portfolio Return"], confidence)
            st.dataframe(pd.DataFrame([metrics]), use_container_width=True, hide_index=True)
            st.caption("VaR/CVaR are loss fractions of portfolio NAV. 10-day figures use square-root-of-time scaling (approximation only); annualized volatility uses 252 trading days. Maximum drawdown is computed from compounded uploaded returns. Historical estimates are sample-dependent; parametric estimates assume normal returns.")
        except Exception as exc:
            st.error(f"VaR/CVaR tidak dihitung: {exc}")
    st.caption("Risk dashboard is an analytical overlay on paper ledger data, not a regulated risk engine or investment advice. FX translation, derivatives Greeks/margin, issuer look-through and historical NAV tracking are not inferred.")

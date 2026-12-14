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



def stress_test_by_position(
    positions: pd.DataFrame,
    scenario_shocks: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Revalue long cash-equity positions under symbol-specific scenario shocks."""
    required_positions = {"Currency", "Symbol", "Market Value"}
    required_shocks = {"Scenario", "Symbol", "Shock %"}
    if not required_positions.issubset(positions.columns):
        raise ValueError(f"Positions require columns: {sorted(required_positions)}.")
    if not required_shocks.issubset(scenario_shocks.columns):
        raise ValueError(f"Scenario shocks require columns: {sorted(required_shocks)}.")
    if positions.empty:
        return pd.DataFrame(), pd.DataFrame()
    shocks = scenario_shocks.loc[:, ["Scenario", "Symbol", "Shock %"]].copy()
    shocks["Scenario"] = shocks["Scenario"].astype(str).str.strip()
    shocks["Symbol"] = shocks["Symbol"].astype(str).str.strip().str.upper()
    shocks["Shock %"] = pd.to_numeric(shocks["Shock %"], errors="coerce")
    if shocks[["Scenario", "Symbol", "Shock %"]].isna().any().any():
        raise ValueError("Scenario, Symbol and Shock % must be populated with numeric shocks.")
    if (shocks["Scenario"] == "").any() or (shocks["Symbol"] == "").any():
        raise ValueError("Scenario and Symbol cannot be blank.")
    if shocks.duplicated(["Scenario", "Symbol"]).any():
        raise ValueError("Each scenario can contain only one shock per symbol.")
    if not np.isfinite(shocks["Shock %"].to_numpy(dtype=float)).all():
        raise ValueError("Shock percentages must be finite.")
    if (shocks["Shock %"] < -100.0).any():
        raise ValueError("Long-only position shocks cannot be below -100%.")
    symbols = set(positions["Symbol"].astype(str).str.upper())
    unknown = sorted(set(shocks["Symbol"]) - symbols)
    if unknown:
        raise ValueError(f"Shock matrix contains symbols absent from valued positions: {', '.join(unknown)}.")
    base = positions.copy()
    base["Symbol"] = base["Symbol"].astype(str).str.upper()
    base["Market Value"] = pd.to_numeric(base["Market Value"], errors="coerce")
    if base["Market Value"].isna().any() or not np.isfinite(base["Market Value"]).all():
        raise ValueError("Position market values must be finite numbers.")
    if (base["Market Value"] < 0).any():
        raise ValueError("This stress engine currently supports long-only positions.")
    scenarios = sorted(shocks["Scenario"].unique())
    grid = pd.MultiIndex.from_product([scenarios, base.index], names=["Scenario", "_row"]).to_frame(index=False)
    grid = grid.merge(base.reset_index(names="_row"), on="_row", how="left")
    grid = grid.merge(shocks, on=["Scenario", "Symbol"], how="left")
    grid["Shock %"] = grid["Shock %"].fillna(0.0)
    grid["P&L Impact"] = grid["Market Value"] * grid["Shock %"] / 100.0
    grid["Stressed Market Value"] = grid["Market Value"] + grid["P&L Impact"]
    detail = grid[["Scenario", "Currency", "Symbol", "Market Value", "Shock %", "P&L Impact", "Stressed Market Value"]]
    summary = detail.groupby(["Scenario", "Currency"], as_index=False).agg({
        "Market Value": "sum",
        "P&L Impact": "sum",
        "Stressed Market Value": "sum",
    }).rename(columns={"Market Value": "Base Market Value"})
    summary["Return %"] = np.where(
        summary["Base Market Value"] > 0,
        summary["P&L Impact"] / summary["Base Market Value"] * 100.0,
        0.0,
    )
    return detail, summary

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
        "Historical VaR": var_hist, "Historical CVaR": cvar_hist,
        "Parametric VaR": float(parametric_var), "Parametric CVaR": float(parametric_cvar),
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



def backtest_historical_var(
    returns: pd.Series,
    confidence: float = 0.95,
    window: int = 250,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Expanding-free rolling historical VaR backtest using only prior observations."""
    values = pd.to_numeric(returns, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).dropna().astype(float)
    if not 0.90 <= float(confidence) <= 0.99:
        raise ValueError("Confidence must be between 90% and 99%.")
    if isinstance(window, bool) or int(window) != window or int(window) < 30:
        raise ValueError("Rolling window must be an integer of at least 30 observations.")
    window = int(window)
    if len(values) <= window:
        raise ValueError(f"Need more than {window} valid returns for an out-of-sample VaR backtest.")
    if (values <= -1.0).any():
        raise ValueError("Daily portfolio returns must be greater than -100%.")

    losses = -values.to_numpy(dtype=float)
    dates = values.index
    rows = []
    for i in range(window, len(losses)):
        forecast = float(np.quantile(losses[i-window:i], confidence, method="linear"))
        realized = float(losses[i])
        rows.append({
            "Date": dates[i], "VaR Forecast": forecast,
            "Realized Loss": realized, "Exception": bool(realized > forecast),
            "Excess Loss": max(0.0, realized - forecast),
        })
    result = pd.DataFrame(rows)
    exceptions = result["Exception"].to_numpy(dtype=bool)
    n = int(len(exceptions))
    x = int(exceptions.sum())
    expected = 1.0 - float(confidence)
    # Keep breach chronology visible: a cluster of exceptions can be more
    # concerning than the same count spread evenly across the sample.
    exception_streak = []
    current_streak = 0
    maximum_streak = 0
    for is_exception in exceptions:
        current_streak = current_streak + 1 if is_exception else 0
        maximum_streak = max(maximum_streak, current_streak)
        exception_streak.append(current_streak)
    result["Cumulative Exceptions"] = np.cumsum(exceptions.astype(int))
    result["Exception Streak"] = exception_streak
    result["Rolling 60D Exception Rate %"] = (
        pd.Series(exceptions.astype(float)).rolling(60, min_periods=1).mean().to_numpy() * 100.0
    )
    result["Excess Loss %"] = result["Excess Loss"] * 100.0

    def bernoulli_log_likelihood(successes: int, total: int, probability: float) -> float:
        p = min(max(float(probability), 1e-12), 1.0 - 1e-12)
        failures = total - successes
        return successes * math.log(p) + failures * math.log1p(-p)

    observed = x / n
    lr_pof = max(0.0, 2.0 * (
        bernoulli_log_likelihood(x, n, observed)
        - bernoulli_log_likelihood(x, n, expected)
    ))
    pof_p = math.erfc(math.sqrt(lr_pof / 2.0))

    n00 = n01 = n10 = n11 = 0
    for previous, current in zip(exceptions[:-1], exceptions[1:]):
        if not previous and not current:
            n00 += 1
        elif not previous and current:
            n01 += 1
        elif previous and not current:
            n10 += 1
        else:
            n11 += 1
    transitions = n00 + n01 + n10 + n11
    independence_p = np.nan
    lr_ind = np.nan
    if transitions > 0 and (n01 + n11) > 0 and (n00 + n10) > 0:
        pi = (n01 + n11) / transitions
        pi0 = n01 / (n00 + n01) if (n00 + n01) else pi
        pi1 = n11 / (n10 + n11) if (n10 + n11) else pi
        ll_unconditional = bernoulli_log_likelihood(n01 + n11, transitions, pi)
        ll_conditional = (
            bernoulli_log_likelihood(n01, n00 + n01, pi0)
            + bernoulli_log_likelihood(n11, n10 + n11, pi1)
        )
        lr_ind = max(0.0, 2.0 * (ll_conditional - ll_unconditional))
        independence_p = math.erfc(math.sqrt(lr_ind / 2.0))
    lr_cc = lr_pof + lr_ind if np.isfinite(lr_ind) else np.nan
    conditional_p = math.erfc(math.sqrt(lr_cc / 2.0)) if np.isfinite(lr_cc) else np.nan
    summary: dict[str, float | int] = {
        "Backtest Observations": n,
        "Rolling Window": window,
        "Confidence": float(confidence),
        "Expected Exception Rate %": expected * 100.0,
        "Observed Exceptions": x,
        "Expected Exceptions": float(n * expected),
        "Exception Count / Expected": float(x / (n * expected)) if expected > 0 else np.nan,
        "Observed Exception Rate %": observed * 100.0,
        "Maximum Consecutive Exceptions": int(maximum_streak),
        "Average VaR Forecast %": float(result["VaR Forecast"].mean() * 100.0),
        "Average Realized Loss %": float(result["Realized Loss"].mean() * 100.0),
        "Average Excess Loss on Exceptions %": (
            float(result.loc[result["Exception"], "Excess Loss"].mean() * 100.0)
            if x else 0.0
        ),
        "Maximum Excess Loss on Exceptions %": (
            float(result.loc[result["Exception"], "Excess Loss"].max() * 100.0)
            if x else 0.0
        ),
        "Kupiec POF LR": lr_pof,
        "Kupiec POF p-value": pof_p,
        "Christoffersen Independence LR": float(lr_ind) if np.isfinite(lr_ind) else np.nan,
        "Christoffersen Independence p-value": float(independence_p) if np.isfinite(independence_p) else np.nan,
        "Conditional Coverage LR": float(lr_cc) if np.isfinite(lr_cc) else np.nan,
        "Conditional Coverage p-value": float(conditional_p) if np.isfinite(conditional_p) else np.nan,
    }
    return result, summary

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
    if not positions.empty:
        scenario_names = ["Broad sell-off", "Technology shock", "Defensive rotation", "Bull market"]
        default_shocks = {"Broad sell-off": -15.0, "Technology shock": -25.0,
                          "Defensive rotation": 5.0, "Bull market": 10.0}
        default_rows = [
            {"Scenario": scenario, "Symbol": symbol, "Shock %": default_shocks[scenario]}
            for scenario in scenario_names for symbol in sorted(positions["Symbol"].unique())
        ]
        default_matrix = pd.DataFrame(default_rows)
        uploaded_shocks = st.file_uploader("Optional custom scenario matrix CSV (Scenario, Symbol, Shock %)", type=["csv"], key="unified_risk_scenario_upload")
        try:
            scenario_matrix = pd.read_csv(uploaded_shocks) if uploaded_shocks is not None else default_matrix
            if uploaded_shocks is None:
                scenario_matrix = st.data_editor(scenario_matrix, use_container_width=True, hide_index=True,
                                                  num_rows="dynamic", key="unified_risk_scenario_editor")
            stress_detail, stress_summary = stress_test_by_position(positions, scenario_matrix)
            st.dataframe(stress_summary, use_container_width=True, hide_index=True)
            st.dataframe(stress_detail, use_container_width=True, hide_index=True)
            st.download_button("EXPORT STRESS SUMMARY CSV", stress_summary.to_csv(index=False).encode(),
                               "ulil_portfolio_stress_summary.csv", "text/csv")
            st.download_button("EXPORT STRESS POSITION DETAIL CSV", stress_detail.to_csv(index=False).encode(),
                               "ulil_portfolio_stress_positions.csv", "text/csv")
            template_shocks = pd.DataFrame([
                {"Scenario": "Market shock", "Symbol": symbol, "Shock %": -10.0}
                for symbol in sorted(positions["Symbol"].unique())
            ])
            st.download_button("DOWNLOAD SCENARIO CSV TEMPLATE", template_shocks.to_csv(index=False).encode(),
                               "ulil_stress_scenario_template.csv", "text/csv")
        except Exception as exc:
            st.error(f"Stress scenario matrix tidak dapat dihitung: {exc}")
    st.caption("Per-symbol deterministic shocks are user-defined scenarios, not forecasts. Currency totals remain separate. Missing symbol shocks are treated as 0%; short positions, derivatives and FX translation are outside this long-only ledger model.")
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
    st.subheader("Rolling historical VaR backtesting")
    st.caption("Upload a daily portfolio return series with more observations than the selected rolling window. Each VaR forecast uses only the preceding window; exceptions and coverage tests are out-of-sample diagnostics, not a guarantee of future risk.")
    backtest_window = st.number_input("VaR estimation window (trading days)", min_value=30, max_value=2000, value=250, step=10, key="unified_risk_backtest_window")
    backtest_upload = st.file_uploader("Upload daily portfolio returns for VaR backtesting", type=["csv"], key="unified_risk_backtest_returns")
    if backtest_upload is not None:
        try:
            backtest_frame = pd.read_csv(backtest_upload)
            if "Portfolio Return" not in backtest_frame.columns:
                raise ValueError("CSV must contain a 'Portfolio Return' column.")
            if "Date" in backtest_frame.columns:
                backtest_frame["Date"] = pd.to_datetime(backtest_frame["Date"], errors="coerce")
                if backtest_frame["Date"].isna().any():
                    raise ValueError("Date column contains invalid or missing dates.")
                backtest_frame = backtest_frame.sort_values("Date").set_index("Date")
                if backtest_frame.index.has_duplicates:
                    raise ValueError("Date column must not contain duplicate observations.")
            backtest, backtest_summary = backtest_historical_var(
                backtest_frame["Portfolio Return"], confidence, int(backtest_window)
            )
            st.dataframe(pd.DataFrame([backtest_summary]), use_container_width=True, hide_index=True)
            st.dataframe(backtest, use_container_width=True, hide_index=True)
            st.download_button("EXPORT VaR BACKTEST CSV", backtest.to_csv(index=False).encode(),
                               "ulil_historical_var_backtest.csv", "text/csv")
            st.caption("Kupiec POF and Christoffersen independence/conditional-coverage p-values use asymptotic chi-square(1) approximations. Small exception samples can make these tests low-powered; a p-value below 5% indicates rejection of the tested coverage hypothesis, not proof of a particular cause.")
        except Exception as exc:
            st.error(f"VaR backtest tidak dapat dihitung: {exc}")
    st.caption("Risk dashboard is an analytical overlay on paper ledger data, not a regulated risk engine or investment advice. FX translation, derivatives Greeks/margin, issuer look-through and historical NAV tracking are not inferred.")

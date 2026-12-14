from __future__ import annotations

import json
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = ["Date", "NAV"]


def normalize_performance_history(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or not set(REQUIRED).issubset(frame.columns):
        raise ValueError("CSV wajib memiliki kolom Date dan NAV.")
    cols = REQUIRED + [c for c in ["Benchmark NAV", "Risk Free Rate"] if c in frame.columns]
    data = frame[cols].copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    data["NAV"] = pd.to_numeric(data["NAV"], errors="coerce")
    if data["Date"].isna().any() or data["NAV"].isna().any():
        raise ValueError("Tanggal dan NAV harus valid.")
    if not np.isfinite(data["NAV"].to_numpy(dtype=float)).all() or (data["NAV"] <= 0).any():
        raise ValueError("NAV harus finite dan lebih besar dari nol.")
    if data["Date"].duplicated().any():
        raise ValueError("Tanggal NAV duplikat; konsolidasikan snapshot per tanggal terlebih dahulu.")
    if "Benchmark NAV" in data:
        data["Benchmark NAV"] = pd.to_numeric(data["Benchmark NAV"], errors="coerce")
        vals = data["Benchmark NAV"].dropna().to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals <= 0).any():
            raise ValueError("Benchmark NAV yang diisi harus finite dan positif.")
    if "Risk Free Rate" in data:
        data["Risk Free Rate"] = pd.to_numeric(data["Risk Free Rate"], errors="coerce")
        vals = data["Risk Free Rate"].dropna().to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals < 0).any() or (vals > 1).any():
            raise ValueError("Risk Free Rate harus annual decimal antara 0 dan 1.")
    data = data.sort_values("Date").reset_index(drop=True)
    if len(data) < 3:
        raise ValueError("Minimal tiga NAV snapshots diperlukan untuk analisis risiko.")
    if (data["Date"].diff().dropna().dt.total_seconds() <= 0).any():
        raise ValueError("Tanggal NAV harus berurutan.")
    return data



def build_warehouse_risk_history_from_bars(frame: pd.DataFrame, symbols, min_observations: int = 60) -> pd.DataFrame:
    """Build an equal-weight, synchronized NAV history from validated warehouse closes."""
    required = {"symbol", "timestamp", "close"}
    if not isinstance(frame, pd.DataFrame) or not required.issubset(frame.columns):
        raise ValueError("Warehouse bars must contain symbol, timestamp and close columns.")
    if isinstance(min_observations, bool) or not isinstance(min_observations, int) or not 2 <= min_observations <= 100000:
        raise ValueError("Minimum synchronized observations must be an integer from 2 to 100,000.")
    requested = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if len(requested) < 2 or len(requested) > 40:
        raise ValueError("Warehouse risk analysis requires 2 to 40 unique instruments.")
    data = frame[["symbol", "timestamp", "close"]].copy()
    data["symbol"] = data["symbol"].astype(str).str.strip().str.upper()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data[data["symbol"].isin(requested)]
    if data.empty or data["timestamp"].isna().any() or data["close"].isna().any():
        raise ValueError("Warehouse history contains no usable rows or invalid timestamps/prices.")
    if not np.isfinite(data["close"].to_numpy(dtype=float)).all() or (data["close"] <= 0).any():
        raise ValueError("Warehouse close prices must be finite and positive.")
    if data.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Warehouse contains duplicate symbol/timestamp bars; resolve duplicates first.")
    found = set(data["symbol"].unique())
    missing = sorted(set(requested) - found)
    if missing:
        raise ValueError("Missing warehouse history for: " + ", ".join(missing))
    prices = data.pivot(index="timestamp", columns="symbol", values="close").reindex(columns=requested).sort_index()
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < min_observations:
        raise ValueError(f"Only {len(returns)} synchronized return observations; at least {min_observations} are required.")
    portfolio_returns = returns.mean(axis=1).to_numpy(dtype=float)
    if not np.isfinite(portfolio_returns).all() or (portfolio_returns <= -1).any():
        raise ValueError("Equal-weight warehouse portfolio returns are invalid.")
    nav = 100.0 * np.cumprod(1.0 + portfolio_returns)
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("Warehouse-derived NAV is not finite and positive.")
    return pd.DataFrame({"Date": returns.index, "NAV": nav})


def build_warehouse_risk_history(symbols, interval: str = "1d", start: str | None = None,
                                 end: str | None = None, path: str | None = None,
                                 min_observations: int = 60) -> pd.DataFrame:
    """Read synchronized closes from the local OHLCV warehouse and build equal-weight NAV."""
    try:
        from .market_data_warehouse import read_bars
    except ImportError:
        from market_data_warehouse import read_bars
    if interval not in {"1d", "1wk", "1mo"}:
        raise ValueError("Risk Cockpit warehouse interval must be 1d, 1wk or 1mo.")
    bars = read_bars(symbols=symbols, interval=interval, path=path, start=start, end=end, limit=1000000)
    return build_warehouse_risk_history_from_bars(bars, symbols, min_observations)


def calculate_performance_risk(frame: pd.DataFrame, periods_per_year: int = 252) -> dict:
    if periods_per_year not in (12, 52, 252, 365):
        raise ValueError("Periods per year harus 12, 52, 252, atau 365.")
    data = normalize_performance_history(frame)
    returns = data["NAV"].pct_change().dropna()
    if len(returns) < 2:
        raise ValueError("Observasi return tidak cukup.")
    rf = data["Risk Free Rate"].iloc[1:].fillna(0.0) / periods_per_year if "Risk Free Rate" in data else pd.Series(0.0, index=returns.index)
    excess = returns.to_numpy() - rf.to_numpy()
    vol = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(periods_per_year))
    mean_excess = float(np.mean(excess) * periods_per_year)
    sharpe = mean_excess / vol if vol > 0 else np.nan
    sortino = mean_excess / downside_dev if downside_dev > 0 else np.nan
    running_peak = data["NAV"].cummax()
    drawdown = data["NAV"] / running_peak - 1.0
    max_dd = float(drawdown.min())
    days = (data["Date"].iloc[-1] - data["Date"].iloc[0]).total_seconds() / 86400
    total_return = float(data["NAV"].iloc[-1] / data["NAV"].iloc[0] - 1)
    cagr = float((data["NAV"].iloc[-1] / data["NAV"].iloc[0]) ** (365.0 / days) - 1) if days > 0 else np.nan
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan
    underwater = drawdown < 0
    max_recovery_days = 0
    peak_date = data["Date"].iloc[0]
    longest = 0
    for i, is_under in enumerate(underwater):
        if not is_under:
            peak_date = data["Date"].iloc[i]
        else:
            longest = max(longest, (data["Date"].iloc[i] - peak_date).days)
    max_recovery_days = int(longest)
    losses = -returns.to_numpy(dtype=float)
    var_95 = float(np.quantile(losses, 0.95, method="linear"))
    tail = losses[losses >= var_95]
    cvar_95 = float(tail.mean()) if len(tail) else float("nan")
    if not np.isfinite([var_95, cvar_95]).all():
        raise ValueError("Historical VaR / CVaR calculation produced non-finite values.")
    table = pd.DataFrame({"Date": data["Date"], "NAV": data["NAV"], "Return": data["NAV"].pct_change(),
                          "Drawdown": drawdown})
    result = {"history": data, "series": table, "total_return": total_return, "cagr": cagr,
              "annualized_volatility": vol, "sharpe": float(sharpe), "sortino": float(sortino),
              "max_drawdown": max_dd, "calmar": float(calmar), "max_drawdown_duration_days": max_recovery_days,
              "best_period": float(returns.max()), "worst_period": float(returns.min()),
              "observations": int(len(returns)), "periods_per_year": periods_per_year,
              "historical_var_95": var_95, "historical_cvar_95": cvar_95,
              "cvar_tail_observations": int(len(tail))}
    if "Benchmark NAV" in data and data["Benchmark NAV"].notna().sum() >= 3:
        paired = data[["NAV", "Benchmark NAV"]].dropna().copy()
        pr = paired["NAV"].pct_change().dropna()
        br = paired["Benchmark NAV"].pct_change().dropna()
        aligned = pd.concat([pr.rename("portfolio"), br.rename("benchmark")], axis=1).dropna()
        if len(aligned) >= 2:
            cov = float(aligned["portfolio"].cov(aligned["benchmark"]))
            var = float(aligned["benchmark"].var(ddof=1))
            beta = cov / var if var > 0 else np.nan
            active = aligned["portfolio"] - aligned["benchmark"]
            tracking = float(active.std(ddof=1) * np.sqrt(periods_per_year))
            ir = float(active.mean() * periods_per_year / tracking) if tracking > 0 else np.nan
            result.update({"benchmark_total_return": float(paired["Benchmark NAV"].iloc[-1] / paired["Benchmark NAV"].iloc[0] - 1),
                           "benchmark_beta": float(beta), "tracking_error": tracking,
                           "information_ratio": ir, "active_return": float(aligned["portfolio"].mean() * periods_per_year - aligned["benchmark"].mean() * periods_per_year)})
    return result



def rolling_tail_risk_analytics(frame: pd.DataFrame, window: int = 63,
                               periods_per_year: int = 252, confidence: float = 0.95) -> pd.DataFrame:
    """Trailing realized volatility, downside risk and empirical VaR/ES from NAV returns."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("Rolling window harus integer minimal 2.")
    if periods_per_year not in (12, 52, 252, 365):
        raise ValueError("Periods per year harus 12, 52, 252, atau 365.")
    if not np.isfinite(confidence) or not 0.5 < confidence < 1:
        raise ValueError("Confidence harus di antara 0.5 dan 1.")
    data = normalize_performance_history(frame)
    returns = data.set_index("Date")["NAV"].pct_change().dropna()
    if len(returns) < window:
        raise ValueError(f"Minimal {window} observasi return diperlukan.")
    if (returns <= -1).any():
        raise ValueError("NAV return harus lebih besar dari -100%.")
    loss = -returns
    roll = returns.rolling(window, min_periods=window)
    loss_roll = loss.rolling(window, min_periods=window)
    out = pd.DataFrame(index=returns.index)
    out["Rolling Annualized Volatility"] = roll.std(ddof=1) * np.sqrt(periods_per_year)
    out["Rolling Downside Deviation"] = roll.apply(
        lambda x: float(np.sqrt(np.mean(np.square(np.minimum(x, 0.0)))) * np.sqrt(periods_per_year)),
        raw=True,
    )
    out["Rolling Historical VaR"] = loss_roll.quantile(confidence)
    out["Rolling Historical Expected Shortfall"] = loss_roll.apply(
        lambda x: float(np.mean(x[x >= np.quantile(x, confidence)])), raw=True
    )
    out["Rolling Worst-Window Return"] = roll.apply(
        lambda x: float(np.prod(1.0 + x) - 1.0), raw=True
    )
    out["Rolling Worst Drawdown"] = roll.apply(
        lambda x: float((np.cumprod(1.0 + x) / np.maximum.accumulate(np.cumprod(1.0 + x)) - 1.0).min()),
        raw=True,
    )
    def drawdown_tail_metrics(window_returns: np.ndarray) -> tuple[float, float]:
        wealth = np.cumprod(1.0 + window_returns)
        drawdowns = wealth / np.maximum.accumulate(wealth) - 1.0
        drawdown_losses = -drawdowns
        threshold = float(np.quantile(drawdown_losses, confidence, method="linear"))
        tail = drawdown_losses[drawdown_losses >= threshold]
        expected_shortfall = float(tail.mean()) if len(tail) else threshold
        return threshold, expected_shortfall

    out["Rolling Drawdown-at-Risk"] = roll.apply(lambda x: drawdown_tail_metrics(x)[0], raw=True)
    out["Rolling Conditional Drawdown-at-Risk"] = roll.apply(lambda x: drawdown_tail_metrics(x)[1], raw=True)
    return out.replace([np.inf, -np.inf], np.nan)


def historical_horizon_stress(frame: pd.DataFrame, horizons=(5, 10, 20)) -> pd.DataFrame:
    """Rank observed compounded rolling loss windows; no synthetic shock or interpolation."""
    data = normalize_performance_history(frame)
    returns = data.set_index("Date")["NAV"].pct_change().dropna()
    rows = []
    for horizon in horizons:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("Stress horizons must be positive integers.")
        if len(returns) < horizon:
            rows.append({"Horizon": horizon, "Worst Return": np.nan, "Start Date": None,
                         "End Date": None, "Observations": len(returns), "Status": "INSUFFICIENT HISTORY"})
            continue
        wealth = (1.0 + returns).rolling(horizon, min_periods=horizon).apply(
            lambda x: float(np.prod(x)), raw=True
        )
        worst_end = wealth.idxmin()
        end_position = returns.index.get_loc(worst_end)
        start_position = end_position - horizon + 1
        rows.append({
            "Horizon": horizon, "Worst Return": float(wealth.loc[worst_end] - 1.0),
            "Start Date": returns.index[start_position], "End Date": worst_end,
            "Observations": horizon, "Status": "OBSERVED",
        })
    return pd.DataFrame(rows)


def build_integrated_risk_snapshot(performance, holdings=None, trades=None, exposure_profile=None):
    """Combine NAV risk with optional holdings concentration and counterparty/XVA layers."""
    if not isinstance(performance, dict):
        raise ValueError("A validated performance-risk result is required.")
    required = {"historical_var_95", "historical_cvar_95", "annualized_volatility", "max_drawdown"}
    if not required.issubset(performance):
        raise ValueError("Performance result is missing risk metrics.")
    result = {"performance": {key: performance[key] for key in sorted(required)}}
    if holdings is not None:
        from portfolio_concentration import calculate_concentration
        result["concentration"] = calculate_concentration(holdings)
    if trades is not None:
        from counterparty_risk_intelligence import calculate_netting_exposure, summarize_counterparty_exposure
        netting = calculate_netting_exposure(trades)
        result["netting_exposure"] = netting
        result["counterparty_summary"] = summarize_counterparty_exposure(netting)
    if exposure_profile is not None:
        from counterparty_risk_intelligence import calculate_xva, build_xva_stress_scenarios
        profile, summary = calculate_xva(exposure_profile)
        result["xva_profile"] = profile
        result["xva_summary"] = summary
        result["xva_stress"] = build_xva_stress_scenarios(exposure_profile)
    return result

def institutional_portfolio_risk_cockpit_page() -> None:
    st.title("INSTITUTIONAL PORTFOLIO PERFORMANCE & RISK COCKPIT")
    st.caption("NAV-based performance, volatility and drawdown analytics. Upload verified snapshots; no synthetic prices or returns.")
    st.download_button("DOWNLOAD NAV HISTORY TEMPLATE",
        pd.DataFrame(columns=["Date", "NAV", "Benchmark NAV", "Risk Free Rate"]).to_csv(index=False).encode(),
        "ulil_nav_risk_history_template.csv", "text/csv")
    upload = st.file_uploader("Upload NAV history CSV", type=["csv"], key="ulil_risk_cockpit_history")
    optimizer_returns = st.session_state.get("ulil_optimizer_source_returns")
    optimizer_weights = st.session_state.get("ulil_optimizer_handoff_weights")
    optimizer_strategy = st.session_state.get("ulil_optimizer_handoff_strategy", "Optimizer allocation")
    source_options = ["NAV CSV"]
    if optimizer_returns is not None and optimizer_weights is not None:
        source_options.append("Optimizer handoff")
    source_options.append("Warehouse OHLCV")
    risk_source = st.radio("Performance history source", source_options, horizontal=True, key="ulil_risk_cockpit_source")
    warehouse_nav = None
    if risk_source == "Warehouse OHLCV":
        try:
            try:
                from .market_data_warehouse import store_inventory
            except ImportError:
                from market_data_warehouse import store_inventory
            inventory, _ = store_inventory()
            if inventory.empty:
                st.info("Warehouse masih kosong. Simpan OHLCV melalui Historical Market Data Warehouse terlebih dahulu.")
                return
            selected = st.multiselect("Warehouse portfolio instruments (equal weight)", sorted(inventory["symbol"].unique().tolist()), default=sorted(inventory["symbol"].unique().tolist())[:min(5, inventory["symbol"].nunique())], key="ulil_risk_warehouse_symbols")
            intervals = sorted(inventory[inventory["symbol"].isin(selected)]["interval"].unique().tolist()) if selected else []
            interval = st.selectbox("Warehouse interval", [x for x in ["1d", "1wk", "1mo"] if x in intervals], key="ulil_risk_warehouse_interval") if intervals else "1d"
            wc1, wc2 = st.columns(2)
            with wc1:
                warehouse_start = st.date_input("Warehouse start date", value=date(2019, 1, 1), key="ulil_risk_warehouse_start")
            with wc2:
                warehouse_end = st.date_input("Warehouse end date", value=date.today(), key="ulil_risk_warehouse_end")
            min_obs = st.number_input("Minimum synchronized return observations", min_value=2, max_value=100000, value=60, step=1, key="ulil_risk_warehouse_min_obs")
            if selected and st.button("LOAD WAREHOUSE HISTORY INTO RISK COCKPIT", type="primary", key="ulil_risk_warehouse_load"):
                warehouse_nav = build_warehouse_risk_history(selected, interval, warehouse_start.isoformat(), warehouse_end.isoformat(), min_observations=int(min_obs))
                st.session_state["ulil_risk_cockpit_warehouse_nav"] = warehouse_nav
                st.session_state["ulil_risk_cockpit_warehouse_meta"] = {"symbols": selected, "interval": interval, "start": warehouse_start.isoformat(), "end": warehouse_end.isoformat()}
            warehouse_nav = st.session_state.get("ulil_risk_cockpit_warehouse_nav")
            if warehouse_nav is not None:
                st.caption("Equal-weight portfolio NAV built from complete-case synchronized close-to-close returns; no forward-fill.")
        except (ValueError, KeyError, RuntimeError) as exc:
            st.error(f"Warehouse source: {exc}")
            return
    generated_from_optimizer = risk_source == "Optimizer handoff" and optimizer_returns is not None and optimizer_weights is not None
    if risk_source == "NAV CSV" and upload is None:
        st.info("Upload Date,NAV CSV atau pilih Optimizer handoff / Warehouse OHLCV sebagai sumber.")
        return
    if risk_source == "Warehouse OHLCV" and warehouse_nav is None:
        st.info("Pilih instrumen dan muat data warehouse untuk melanjutkan analisis.")
        return
    periods = st.selectbox("Return frequency / annualization", [("Daily", 252), ("Weekly", 52), ("Monthly", 12), ("Calendar daily", 365)], format_func=lambda x: x[0])
    try:
        if generated_from_optimizer:
            from portfolio_optimizer_bridge import build_weighted_portfolio_history
            nav_history = build_weighted_portfolio_history(optimizer_returns, optimizer_weights)
            result = calculate_performance_risk(nav_history, periods[1])
            st.success(f"Risk Cockpit menerima {optimizer_strategy} dari optimizer ({len(optimizer_weights)} aset).")
        elif risk_source == "Warehouse OHLCV":
            result = calculate_performance_risk(warehouse_nav, periods[1])
            meta = st.session_state.get("ulil_risk_cockpit_warehouse_meta", {})
            st.success(f"Risk Cockpit menerima {len(meta.get('symbols', []))} instrumen dari Warehouse ({meta.get('interval', 'n/a')}); bobot sama rata.")
        else:
            result = calculate_performance_risk(pd.read_csv(upload), periods[1])
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return
    c = st.columns(4)
    c[0].metric("TOTAL RETURN", f'{result["total_return"]:.2%}')
    c[1].metric("CAGR", f'{result["cagr"]:.2%}')
    c[2].metric("ANNUALIZED VOL", f'{result["annualized_volatility"]:.2%}')
    c[3].metric("MAX DRAWDOWN", f'{result["max_drawdown"]:.2%}')
    tail_metrics = st.columns(3)
    tail_metrics[0].metric('HISTORICAL VaR 95%', f'{result["historical_var_95"]:.2%}')
    tail_metrics[1].metric('HISTORICAL CVaR 95%', f'{result["historical_cvar_95"]:.2%}')
    tail_metrics[2].metric('TAIL OBSERVATIONS', str(result["cvar_tail_observations"]))
    d = st.columns(4)
    d[0].metric("SHARPE", f'{result["sharpe"]:.2f}' if np.isfinite(result["sharpe"]) else "N/A")
    d[1].metric("SORTINO", f'{result["sortino"]:.2f}' if np.isfinite(result["sortino"]) else "N/A")
    d[2].metric("CALMAR", f'{result["calmar"]:.2f}' if np.isfinite(result["calmar"]) else "N/A")
    d[3].metric("LONGEST UNDERWATER", f'{result["max_drawdown_duration_days"]} days')
    st.subheader("NAV history")
    st.line_chart(result["series"].set_index("Date")["NAV"])
    st.subheader("Drawdown")
    st.area_chart(result["series"].set_index("Date")["Drawdown"])
    st.caption(f'{result["observations"]} return observations · best period {result["best_period"]:.2%} · worst period {result["worst_period"]:.2%}')
    st.divider()
    st.subheader("Rolling tail-risk & historical crisis replay")
    risk_cols = st.columns(2)
    with risk_cols[0]:
        tail_window = st.selectbox("Rolling tail-risk window", [21, 63, 126, 252], index=1,
                                   key="ulil_risk_cockpit_tail_window")
    with risk_cols[1]:
        tail_confidence = st.selectbox("Tail confidence", [0.90, 0.95, 0.99], index=1,
                                       format_func=lambda x: f"{x:.0%}", key="ulil_risk_cockpit_tail_confidence")
    try:
        tail_frame = rolling_tail_risk_analytics(result["history"], int(tail_window),
                                                  int(periods[1]), float(tail_confidence))
        st.line_chart(tail_frame[["Rolling Annualized Volatility", "Rolling Downside Deviation"]].dropna(how="all"))
        st.line_chart(tail_frame[["Rolling Historical VaR", "Rolling Historical Expected Shortfall"]].dropna(how="all"))
        st.subheader("Rolling drawdown tail severity (DaR / CDaR)")
        st.line_chart(tail_frame[["Rolling Drawdown-at-Risk", "Rolling Conditional Drawdown-at-Risk"]].dropna(how="all"))
        horizons = st.multiselect("Historical compounded stress horizons (observations)",
                                  [1, 5, 10, 20, 42, 63], default=[5, 10, 20],
                                  key="ulil_risk_cockpit_stress_horizons")
        stress = historical_horizon_stress(result["history"], tuple(horizons)) if horizons else pd.DataFrame()
        if not stress.empty:
            st.dataframe(stress, use_container_width=True, hide_index=True)
            st.download_button("EXPORT HISTORICAL STRESS REPLAY CSV", stress.to_csv(index=False).encode(),
                               "ulil_historical_horizon_stress.csv", "text/csv")
        st.download_button("EXPORT ROLLING TAIL-RISK CSV", tail_frame.to_csv().encode(),
                           "ulil_rolling_tail_risk.csv", "text/csv")
    except (ValueError, KeyError, TypeError) as exc:
        st.warning(f"Rolling tail-risk analytics: {exc}")
    if "benchmark_beta" in result:
        st.subheader("Benchmark-relative risk")
        x = st.columns(4)
        x[0].metric("ACTIVE RETURN (ANN.)", f'{result["active_return"]:.2%}')
        x[1].metric("BETA", f'{result["benchmark_beta"]:.2f}' if np.isfinite(result["benchmark_beta"]) else "N/A")
        x[2].metric("TRACKING ERROR", f'{result["tracking_error"]:.2%}')
        x[3].metric("INFORMATION RATIO", f'{result["information_ratio"]:.2f}' if np.isfinite(result["information_ratio"]) else "N/A")
    st.dataframe(result["series"], use_container_width=True, hide_index=True)
    st.download_button("EXPORT PERFORMANCE & RISK SERIES",
        result["series"].to_csv(index=False).encode(), "ulil_institutional_performance_risk.csv", "text/csv")
    st.divider()
    st.subheader("Integrated portfolio risk layers")
    st.caption("Optional CSV inputs add holdings concentration and counterparty exposure/XVA. Each layer is independently validated; no currency conversion or legal netting eligibility is inferred.")
    holdings_file = st.file_uploader("Holdings concentration CSV", type=["csv"], key="ulil_risk_cockpit_holdings")
    trades_file = st.file_uploader("Counterparty trades / collateral CSV", type=["csv"], key="ulil_risk_cockpit_trades")
    profile_file = st.file_uploader("Counterparty EE/ENE profile CSV", type=["csv"], key="ulil_risk_cockpit_xva")
    try:
        holdings_data = pd.read_csv(holdings_file) if holdings_file is not None else None
        trades_data = pd.read_csv(trades_file) if trades_file is not None else None
        profile_data = pd.read_csv(profile_file) if profile_file is not None else None
        integrated = build_integrated_risk_snapshot(result, holdings_data, trades_data, profile_data)
        if "concentration" in integrated:
            concentration = integrated["concentration"]
            st.markdown("**Holdings concentration**")
            a, b, c, d = st.columns(4)
            a.metric("HHI", f'{concentration["hhi"]:.0f}')
            b.metric("Effective holdings", f'{concentration["effective_holdings"]:.2f}')
            c.metric("Top 5 weight", f'{concentration["top5_weight"]:.1%}')
            d.metric("Sector HHI", f'{concentration["sector_hhi"]:.0f}')
            st.dataframe(concentration["holdings"].head(20), use_container_width=True, hide_index=True)
        if "counterparty_summary" in integrated:
            st.markdown("**Counterparty exposure**")
            st.dataframe(integrated["counterparty_summary"], use_container_width=True, hide_index=True)
            st.metric("Aggregate current exposure", f'{integrated["counterparty_summary"]["current_exposure"].sum():,.2f}')
            st.metric("Aggregate PFE proxy", f'{integrated["counterparty_summary"]["pfe_proxy"].sum():,.2f}')
        if "xva_summary" in integrated:
            st.markdown("**XVA / wrong-way stress**")
            st.json(integrated["xva_summary"])
            st.dataframe(integrated["xva_stress"], use_container_width=True, hide_index=True)
        export = {
            "performance_risk": integrated["performance"],
            "concentration": ({key: value for key, value in integrated["concentration"].items() if key not in {"holdings", "sector", "industry", "issuer", "account"}} if "concentration" in integrated else None),
            "counterparty_summary": (integrated["counterparty_summary"].to_dict("records") if "counterparty_summary" in integrated else None),
            "xva_summary": integrated.get("xva_summary"),
            "xva_stress": (integrated["xva_stress"].to_dict("records") if "xva_stress" in integrated else None),
        }
        st.download_button("EXPORT INTEGRATED RISK COCKPIT JSON", json.dumps(export, indent=2, ensure_ascii=False, default=str).encode("utf-8"), "ulil_integrated_portfolio_risk_cockpit.json", "application/json")
    except (ValueError, KeyError, TypeError, pd.errors.ParserError) as exc:
        st.error(f"Integrated risk layer: {exc}")
    st.caption("Historical VaR/CVaR are empirical one-observation loss estimates on NAV returns, not forecasts. CAGR uses actual elapsed calendar days. Concentration requires a single base currency; counterparty netting and XVA outputs depend on supplied legal netting and calibrated exposure assumptions.")

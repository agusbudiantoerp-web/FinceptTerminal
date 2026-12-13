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
    generated_from_optimizer = upload is None and optimizer_returns is not None and optimizer_weights is not None
    if upload is None and not generated_from_optimizer:
        st.info("Upload Date,NAV CSV atau jalankan Institutional Portfolio Optimization terlebih dahulu untuk mengirim bobot dan return historis secara langsung.")
        return
    periods = st.selectbox("Return frequency / annualization", [("Daily", 252), ("Weekly", 52), ("Monthly", 12), ("Calendar daily", 365)], format_func=lambda x: x[0])
    try:
        if generated_from_optimizer:
            from portfolio_optimizer_bridge import build_weighted_portfolio_history
            nav_history = build_weighted_portfolio_history(optimizer_returns, optimizer_weights)
            result = calculate_performance_risk(nav_history, periods[1])
            st.success(f"Risk Cockpit menerima {optimizer_strategy} dari optimizer ({len(optimizer_weights)} aset).")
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

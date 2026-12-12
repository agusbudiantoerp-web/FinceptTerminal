from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def prepare_nav_series(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"Date", "Portfolio NAV"}
    if frame is None or not required.issubset(frame.columns):
        raise ValueError("NAV CSV wajib memuat Date dan Portfolio NAV.")
    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    data["Portfolio NAV"] = pd.to_numeric(data["Portfolio NAV"], errors="coerce")
    if "Benchmark NAV" in data:
        data["Benchmark NAV"] = pd.to_numeric(data["Benchmark NAV"], errors="coerce")
    data = data.dropna(subset=["Date", "Portfolio NAV"]).sort_values("Date")
    if data["Date"].duplicated().any():
        raise ValueError("Date harus unik; gabungkan observasi duplikat terlebih dahulu.")
    if (data["Portfolio NAV"] <= 0).any():
        raise ValueError("Portfolio NAV harus selalu positif.")
    if "Benchmark NAV" in data and data["Benchmark NAV"].notna().any():
        if data["Benchmark NAV"].dropna().le(0).any():
            raise ValueError("Benchmark NAV harus positif.")
    if len(data) < 3:
        raise ValueError("Minimal 3 observasi NAV diperlukan untuk menghitung return.")
    data = data.set_index("Date")
    data["Portfolio Return"] = data["Portfolio NAV"].pct_change()
    if "Benchmark NAV" in data and data["Benchmark NAV"].notna().sum() >= 3:
        data["Benchmark Return"] = data["Benchmark NAV"].pct_change()
    return data.dropna(subset=["Portfolio Return"])


def performance_metrics(nav: pd.DataFrame, periods_per_year: int = 252,
                        risk_free_rate: float = 0.0) -> dict[str, float | int | None]:
    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive.")
    if not -1 < risk_free_rate < 1:
        raise ValueError("Risk-free rate must be between -100% and 100%.")
    r = nav["Portfolio Return"].astype(float).dropna()
    if len(r) < 2:
        raise ValueError("Minimal 2 return observations required.")
    wealth = (1 + r).cumprod()
    years = len(r) / periods_per_year
    cagr = float(wealth.iloc[-1] ** (1 / years) - 1) if wealth.iloc[-1] > 0 else -1.0
    annual_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    rf_period = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess = r - rf_period
    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(periods_per_year))
    peak = wealth.cummax()
    drawdown = wealth / peak - 1
    max_dd = float(drawdown.min())
    result = {
        "Observations": int(len(r)), "Cumulative Return": float(wealth.iloc[-1] - 1),
        "CAGR": cagr, "Annualized Volatility": annual_vol,
        "Sharpe Ratio": float(excess.mean() / r.std(ddof=1) * np.sqrt(periods_per_year)) if r.std(ddof=1) > 0 else np.nan,
        "Sortino Ratio": float(excess.mean() * periods_per_year / downside_dev) if downside_dev > 0 else np.nan,
        "Maximum Drawdown": max_dd,
        "Calmar Ratio": float(cagr / abs(max_dd)) if max_dd < 0 else np.nan,
        "Positive Periods %": float((r > 0).mean()),
    }
    if "Benchmark Return" in nav:
        paired = nav[["Portfolio Return", "Benchmark Return"]].dropna()
        if len(paired) >= 2:
            p = paired["Portfolio Return"].astype(float)
            b = paired["Benchmark Return"].astype(float)
            active = p - b
            variance = float(b.var(ddof=1))
            beta = float(p.cov(b) / variance) if variance > 0 else np.nan
            tracking = float(active.std(ddof=1) * np.sqrt(periods_per_year))
            result.update({
                "Benchmark Cumulative Return": float((1 + b).prod() - 1),
                "Active Return": float((1 + p).prod() / (1 + b).prod() - 1),
                "Beta": beta,
                "Annualized Alpha (arithmetic)": float((p.mean() - rf_period - beta * (b.mean() - rf_period)) * periods_per_year) if np.isfinite(beta) else np.nan,
                "Tracking Error": tracking,
                "Information Ratio": float(active.mean() * periods_per_year / tracking) if tracking > 0 else np.nan,
                "Correlation": float(p.corr(b)),
            })
    return result


def build_drawdown_series(nav: pd.DataFrame) -> pd.DataFrame:
    r = nav["Portfolio Return"].astype(float).dropna()
    wealth = (1 + r).cumprod()
    return pd.DataFrame({"Portfolio Wealth Index": wealth, "Drawdown": wealth / wealth.cummax() - 1})


def prepare_holdings_attribution(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"Date", "Symbol", "Weight", "Return"}
    if frame is None or not required.issubset(frame.columns):
        raise ValueError("Attribution CSV wajib memuat Date, Symbol, Weight, Return.")
    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    data["Symbol"] = data["Symbol"].astype(str).str.strip().str.upper()
    for col in ["Weight", "Return"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Date", "Weight", "Return"])
    if data.empty or data["Symbol"].eq("").any():
        raise ValueError("Attribution dataset kosong atau memiliki Symbol kosong.")
    if (data["Weight"] < 0).any() or (data["Weight"] > 1).any():
        raise ValueError("Weight harus berupa pecahan antara 0 dan 1.")
    if (data["Return"] <= -1).any():
        raise ValueError("Asset Return harus lebih besar dari -100%.")
    sums = data.groupby("Date")["Weight"].sum()
    if not np.allclose(sums.to_numpy(), 1.0, atol=0.02):
        raise ValueError("Bobot aset setiap tanggal harus berjumlah 1 (toleransi 2%).")
    data["Contribution"] = data["Weight"] * data["Return"]
    summary = data.groupby("Symbol", as_index=False).agg(
        Average_Weight=("Weight", "mean"),
        Total_Contribution=("Contribution", "sum"),
        Observations=("Return", "count"),
    ).sort_values("Total_Contribution", ascending=False)
    summary["Contribution %"] = summary["Total_Contribution"] * 100
    return data.sort_values(["Date", "Symbol"]), summary


def calculate_brinson_fachler(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Single-period Brinson-Fachler attribution by sector.

    Required columns: Sector, Portfolio Weight, Portfolio Return,
    Benchmark Weight, Benchmark Return. Weights are decimal fractions.
    """
    required = {"Sector", "Portfolio Weight", "Portfolio Return", "Benchmark Weight", "Benchmark Return"}
    if frame is None or not required.issubset(frame.columns):
        raise ValueError("Brinson CSV wajib memuat Sector, Portfolio Weight, Portfolio Return, Benchmark Weight, Benchmark Return.")
    data = frame[list(required)].copy()
    data["Sector"] = data["Sector"].astype(str).str.strip()
    if data.empty or data["Sector"].eq("").any():
        raise ValueError("Sector tidak boleh kosong.")
    numeric = ["Portfolio Weight", "Portfolio Return", "Benchmark Weight", "Benchmark Return"]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    values = data[numeric].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Semua bobot dan return Brinson harus finite dan numerik.")
    if (data[["Portfolio Weight", "Benchmark Weight"]] < 0).any().any():
        raise ValueError("Bobot portfolio dan benchmark tidak boleh negatif.")
    if (data[["Portfolio Weight", "Benchmark Weight"]] > 1).any().any():
        raise ValueError("Bobot portfolio dan benchmark harus berada antara 0 dan 1.")
    if (data[["Portfolio Return", "Benchmark Return"]] <= -1).any().any():
        raise ValueError("Return sektor harus lebih besar dari -100%.")
    if data["Sector"].duplicated().any():
        raise ValueError("Setiap sektor harus muncul tepat satu kali dalam periode atribusi.")
    if not np.isclose(data["Portfolio Weight"].sum(), 1.0, atol=0.01):
        raise ValueError("Total bobot portfolio harus berjumlah 100% (toleransi 1%).")
    if not np.isclose(data["Benchmark Weight"].sum(), 1.0, atol=0.01):
        raise ValueError("Total bobot benchmark harus berjumlah 100% (toleransi 1%).")
    benchmark_return = float((data["Benchmark Weight"] * data["Benchmark Return"]).sum())
    data["Allocation Effect"] = (data["Portfolio Weight"] - data["Benchmark Weight"]) * (data["Benchmark Return"] - benchmark_return)
    data["Selection Effect"] = data["Benchmark Weight"] * (data["Portfolio Return"] - data["Benchmark Return"])
    data["Interaction Effect"] = (data["Portfolio Weight"] - data["Benchmark Weight"]) * (data["Portfolio Return"] - data["Benchmark Return"])
    data["Total Active Effect"] = data["Allocation Effect"] + data["Selection Effect"] + data["Interaction Effect"]
    portfolio_return = float((data["Portfolio Weight"] * data["Portfolio Return"]).sum())
    active_return = portfolio_return - benchmark_return
    effects = {
        "portfolio_return": portfolio_return,
        "benchmark_return": benchmark_return,
        "active_return": active_return,
        "allocation_effect": float(data["Allocation Effect"].sum()),
        "selection_effect": float(data["Selection Effect"].sum()),
        "interaction_effect": float(data["Interaction Effect"].sum()),
    }
    effects["total_attribution"] = effects["allocation_effect"] + effects["selection_effect"] + effects["interaction_effect"]
    if not np.isclose(effects["total_attribution"], active_return, rtol=1e-8, atol=1e-10):
        raise RuntimeError("Brinson-Fachler effects do not reconcile to portfolio active return.")
    return data.sort_values("Total Active Effect", ascending=False), effects


def performance_attribution_page() -> None:
    st.title("PORTFOLIO PERFORMANCE ATTRIBUTION")
    st.caption("NAV performance · benchmark-relative analytics · drawdown · rolling risk · holdings contribution.")
    st.info("Analisis menggunakan file historis yang Anda unggah. Tidak ada NAV, benchmark, return, atau kontribusi aset yang dibuat otomatis.")
    nav_template = pd.DataFrame(columns=["Date", "Portfolio NAV", "Benchmark NAV"])
    st.download_button("DOWNLOAD NAV TEMPLATE", nav_template.to_csv(index=False).encode(),
                       "ulil_portfolio_nav_template.csv", "text/csv")
    nav_upload = st.file_uploader("Upload daily NAV & optional benchmark CSV", type=["csv"], key="performance_nav")
    periods = st.selectbox("Observations per year", [252, 250, 365, 52, 12], index=0)
    risk_free = st.number_input("Annual risk-free rate (%)", min_value=-99.0, max_value=99.0,
                                value=0.0, step=0.25) / 100
    if nav_upload is not None:
        try:
            nav = prepare_nav_series(pd.read_csv(nav_upload))
            metrics = performance_metrics(nav, int(periods), risk_free)
            st.subheader("Performance scorecard")
            cols = st.columns(4)
            selected = ["Cumulative Return", "CAGR", "Annualized Volatility", "Maximum Drawdown"]
            for col, key in zip(cols, selected):
                value = metrics.get(key, np.nan)
                with col:
                    st.metric(key, f"{value:.2%}" if np.isfinite(value) else "—")
            st.dataframe(pd.DataFrame([metrics]), use_container_width=True, hide_index=True)
            drawdown = build_drawdown_series(nav)
            st.subheader("NAV wealth & drawdown")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown["Portfolio Wealth Index"],
                                     name="Wealth Index", yaxis="y"))
            fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown["Drawdown"],
                                     name="Drawdown", yaxis="y2", fill="tozeroy"))
            fig.update_layout(height=420, yaxis={"title": "Growth of 1"},
                              yaxis2={"title": "Drawdown", "overlaying": "y", "side": "right"},
                              legend={"orientation": "h"})
            st.plotly_chart(fig, use_container_width=True)
            returns = nav["Portfolio Return"]
            rolling = returns.rolling(21).std() * np.sqrt(int(periods))
            st.subheader("Rolling 21-observation annualized volatility")
            st.line_chart(rolling.rename("Rolling Volatility"))
            st.download_button("EXPORT PERFORMANCE SERIES CSV",
                               nav.join(drawdown).to_csv().encode(),
                               "ulil_portfolio_performance_series.csv", "text/csv")
            st.download_button("EXPORT PERFORMANCE METRICS CSV",
                               pd.DataFrame([metrics]).to_csv(index=False).encode(),
                               "ulil_portfolio_performance_metrics.csv", "text/csv")
        except Exception as exc:
            st.error(f"Performance analysis failed: {exc}")
    st.divider()
    st.subheader("Holdings-based contribution attribution")
    st.caption("Upload daily beginning-of-period weights and asset returns. Contribution = beginning weight × asset return. This is contribution analysis, not full Brinson allocation/selection attribution.")
    attr_template = pd.DataFrame(columns=["Date", "Symbol", "Weight", "Return"])
    st.download_button("DOWNLOAD ATTRIBUTION TEMPLATE", attr_template.to_csv(index=False).encode(),
                       "ulil_holdings_attribution_template.csv", "text/csv")
    attr_upload = st.file_uploader("Upload daily holdings weights & returns CSV", type=["csv"],
                                   key="performance_attribution")
    if attr_upload is not None:
        try:
            detail, summary = prepare_holdings_attribution(pd.read_csv(attr_upload))
            st.dataframe(summary, use_container_width=True, hide_index=True)
            st.bar_chart(summary.set_index("Symbol")["Contribution %"])
            st.download_button("EXPORT ATTRIBUTION DETAIL CSV", detail.to_csv(index=False).encode(),
                               "ulil_holdings_attribution_detail.csv", "text/csv")
            st.download_button("EXPORT ATTRIBUTION SUMMARY CSV", summary.to_csv(index=False).encode(),
                               "ulil_holdings_attribution_summary.csv", "text/csv")
        except Exception as exc:
            st.error(f"Attribution analysis failed: {exc}")
    st.divider()
    st.subheader("Brinson-Fachler sector attribution")
    st.caption("Single-period allocation, selection and interaction effects. Upload one row per sector with portfolio and benchmark weights/returns.")
    brinson_template = pd.DataFrame(columns=["Sector", "Portfolio Weight", "Portfolio Return", "Benchmark Weight", "Benchmark Return"])
    st.download_button("DOWNLOAD BRINSON TEMPLATE", brinson_template.to_csv(index=False).encode(), "ulil_brinson_fachler_template.csv", "text/csv")
    brinson_upload = st.file_uploader("Upload sector attribution CSV", type=["csv"], key="ulil_brinson_sector_attribution")
    if brinson_upload is not None:
        try:
            brinson_detail, brinson = calculate_brinson_fachler(pd.read_csv(brinson_upload))
            m = st.columns(4)
            m[0].metric("PORTFOLIO RETURN", f'{brinson["portfolio_return"]:.2%}')
            m[1].metric("BENCHMARK RETURN", f'{brinson["benchmark_return"]:.2%}')
            m[2].metric("ACTIVE RETURN", f'{brinson["active_return"]:.2%}')
            m[3].metric("ATTRIBUTION RECONCILIATION", f'{brinson["total_attribution"]:.2%}')
            st.dataframe(brinson_detail, use_container_width=True, hide_index=True)
            st.bar_chart(brinson_detail.set_index("Sector")[["Allocation Effect", "Selection Effect", "Interaction Effect"]])
            st.download_button("EXPORT BRINSON DETAIL CSV", brinson_detail.to_csv(index=False).encode(), "ulil_brinson_fachler_detail.csv", "text/csv")
        except (ValueError, KeyError, TypeError, pd.errors.ParserError) as exc:
            st.error(f"Brinson attribution failed: {exc}")
    st.caption("Brinson-Fachler output is single-period arithmetic attribution. Multi-period geometric linking, cash flows, fees and FX effects are not inferred.")
    st.caption("CAGR and annualized ratios assume the selected observation frequency. Sharpe/Sortino depend on the chosen risk-free rate. Benchmark metrics require aligned benchmark NAV observations. No tax, external flows, FX translation, or Brinson sector attribution is inferred.")

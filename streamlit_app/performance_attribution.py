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



def build_warehouse_performance_attribution(
    symbols: list[str],
    benchmark_symbol: str,
    interval: str = "1d",
    start: str | None = None,
    end: str | None = None,
    weights: dict[str, float] | None = None,
    path: str | None = None,
    min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a strict, warehouse-backed portfolio/benchmark NAV and holdings attribution."""
    from market_data_warehouse import read_bars

    if not isinstance(symbols, (list, tuple)) or not symbols:
        raise ValueError("Select at least one portfolio instrument.")
    assets = [str(symbol).strip().upper() for symbol in symbols]
    benchmark = str(benchmark_symbol).strip().upper()
    if any(not symbol for symbol in assets) or len(set(assets)) != len(assets):
        raise ValueError("Portfolio symbols must be non-empty and unique.")
    if not benchmark or benchmark in assets:
        raise ValueError("Benchmark must be non-empty and separate from portfolio holdings.")
    if len(assets) > 40:
        raise ValueError("At most 40 portfolio instruments can be analyzed.")
    if isinstance(min_observations, bool) or not isinstance(min_observations, int) or min_observations < 2:
        raise ValueError("Minimum observations must be an integer of at least 2.")

    if weights is None:
        allocation = {symbol: 1.0 / len(assets) for symbol in assets}
    else:
        if not isinstance(weights, dict) or set(weights) != set(assets):
            raise ValueError("Weights must contain exactly one entry for every selected portfolio symbol.")
        if any(isinstance(value, (bool, np.bool_)) for value in weights.values()):
            raise ValueError("Portfolio weights must be numeric, not boolean.")
        try:
            allocation = {symbol: float(weights[symbol]) for symbol in assets}
        except (TypeError, ValueError) as exc:
            raise ValueError("Portfolio weights must be numeric.") from exc
        values = np.asarray(list(allocation.values()), dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Portfolio weights must be finite and nonnegative.")
        if not np.isclose(values.sum(), 1.0, atol=1e-8):
            raise ValueError("Portfolio weights must sum to 1.0.")

    bars = read_bars(symbols=assets + [benchmark], interval=interval, path=path, start=start, end=end)
    if bars.empty:
        raise ValueError("No matching OHLCV bars found in the Historical Market Data Warehouse.")
    bars = bars.copy()
    bars["symbol"] = bars["symbol"].astype(str).str.strip().str.upper()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
    bars["close"] = pd.to_numeric(bars["close"], errors="coerce")
    bars = bars.dropna(subset=["timestamp", "close"])
    if (bars["close"] <= 0).any() or not np.isfinite(bars["close"]).all():
        raise ValueError("Warehouse close prices must be finite and positive.")
    close = bars.pivot(index="timestamp", columns="symbol", values="close").sort_index()
    missing = sorted(set(assets + [benchmark]) - set(close.columns))
    if missing:
        raise ValueError("Warehouse data is missing selected instruments: " + ", ".join(missing))
    # Strict common timestamps: no forward-fill or synthetic prices.
    close = close[assets + [benchmark]].dropna(how="any")
    returns = close.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < min_observations:
        raise ValueError(
            f"Only {len(returns)} synchronized return observations are available; "
            f"at least {min_observations} are required."
        )
    weight_series = pd.Series(allocation, dtype=float)
    portfolio_returns = returns[assets].mul(weight_series, axis="columns").sum(axis=1)
    benchmark_returns = returns[benchmark]
    nav = pd.DataFrame({
        "Portfolio NAV": 100.0 * (1.0 + portfolio_returns).cumprod(),
        "Benchmark NAV": 100.0 * (1.0 + benchmark_returns).cumprod(),
    }, index=returns.index)
    nav.index.name = "Date"
    nav = nav.reset_index()
    attribution = returns[assets].rename_axis("Date").stack().rename("Return").reset_index()
    attribution.columns = ["Date", "Symbol", "Return"]
    attribution["Weight"] = attribution["Symbol"].map(allocation).astype(float)
    detail, summary = prepare_holdings_attribution(attribution[["Date", "Symbol", "Weight", "Return"]])
    return nav, detail, summary


def rolling_performance_analytics(nav: pd.DataFrame, window: int = 63,
                                  periods_per_year: int = 252,
                                  risk_free_rate: float = 0.0) -> pd.DataFrame:
    """Strict trailing-window portfolio and benchmark risk/return diagnostics."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("Rolling window must be an integer of at least 2.")
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int) or periods_per_year <= 0:
        raise ValueError("Periods per year must be a positive integer.")
    if not np.isfinite(risk_free_rate) or not -1 < risk_free_rate < 1:
        raise ValueError("Risk-free rate must be finite and between -100% and 100%.")
    if nav is None or "Portfolio Return" not in nav:
        raise ValueError("NAV data must contain Portfolio Return.")
    cols = ["Portfolio Return"] + (["Benchmark Return"] if "Benchmark Return" in nav else [])
    data = nav[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["Portfolio Return"])
    if len(data) < window:
        raise ValueError(f"At least {window} portfolio return observations are required.")
    p = data["Portfolio Return"].astype(float)
    if (p <= -1).any():
        raise ValueError("Portfolio returns must be greater than -100%.")
    rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    roll = p.rolling(window, min_periods=window)
    mean, std = roll.mean(), roll.std(ddof=1)
    out = pd.DataFrame(index=data.index)
    out["Rolling Cumulative Return"] = roll.apply(lambda x: float(np.prod(1 + x) - 1), raw=True)
    out["Rolling Annualized Volatility"] = std * np.sqrt(periods_per_year)
    out["Rolling Sharpe"] = (mean - rf) / std.replace(0, np.nan) * np.sqrt(periods_per_year)
    out["Rolling Maximum Drawdown"] = roll.apply(
        lambda x: float((np.cumprod(1 + x) / np.maximum.accumulate(np.cumprod(1 + x)) - 1).min()), raw=True)
    def ulcer_index(window_returns: np.ndarray) -> float:
        wealth_path = np.cumprod(1.0 + window_returns)
        drawdowns = wealth_path / np.maximum.accumulate(wealth_path) - 1.0
        return float(np.sqrt(np.mean(np.square(drawdowns))))
    out["Rolling Ulcer Index"] = roll.apply(ulcer_index, raw=True)
    downside = np.minimum((p - rf).to_numpy(dtype=float), 0.0)
    downside_series = pd.Series(downside, index=p.index)
    downside_deviation = downside_series.pow(2).rolling(window, min_periods=window).mean().pow(0.5) * np.sqrt(periods_per_year)
    out["Rolling Annualized Downside Deviation"] = downside_deviation
    out["Rolling Sortino"] = ((mean - rf) * periods_per_year) / downside_deviation.replace(0, np.nan)
    rolling_years = window / periods_per_year
    rolling_cagr = (1 + out["Rolling Cumulative Return"]).clip(lower=0).pow(1 / rolling_years) - 1
    out["Rolling Calmar"] = rolling_cagr / out["Rolling Maximum Drawdown"].abs().replace(0, np.nan)
    if "Benchmark Return" in data:
        paired = data[["Portfolio Return", "Benchmark Return"]].dropna()
        p, b = paired["Portfolio Return"].astype(float), paired["Benchmark Return"].astype(float)
        active = p - b
        te = active.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods_per_year)
        out["Rolling Beta"] = p.rolling(window, min_periods=window).cov(b) / b.rolling(window, min_periods=window).var(ddof=1).replace(0, np.nan)
        rolling_covariance = p.rolling(window, min_periods=window).cov(b)
        benchmark_variance = b.rolling(window, min_periods=window).var(ddof=1)
        portfolio_variance = p.rolling(window, min_periods=window).var(ddof=1)
        rolling_beta = rolling_covariance / benchmark_variance.replace(0, np.nan)
        portfolio_excess = p.rolling(window, min_periods=window).mean() - rf
        benchmark_excess = b.rolling(window, min_periods=window).mean() - rf
        rolling_alpha_period = portfolio_excess - rolling_beta * benchmark_excess
        out["Rolling Jensen Alpha"] = rolling_alpha_period * periods_per_year
        residual_variance = (portfolio_variance - rolling_covariance.pow(2) / benchmark_variance.replace(0, np.nan)).clip(lower=0)
        residual_volatility = np.sqrt(residual_variance) * np.sqrt(periods_per_year)
        out["Rolling Appraisal Ratio"] = out["Rolling Jensen Alpha"] / residual_volatility.replace(0, np.nan)

        out["Rolling Treynor Ratio"] = (portfolio_excess * periods_per_year) / rolling_beta.replace(0, np.nan)
        benchmark_volatility = b.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods_per_year)
        rolling_sharpe = (portfolio_excess / p.rolling(window, min_periods=window).std(ddof=1).replace(0, np.nan)) * np.sqrt(periods_per_year)
        out["Rolling Modigliani M2"] = risk_free_rate + rolling_sharpe * benchmark_volatility
        out["Rolling Tracking Error"] = te
        out["Rolling Information Ratio"] = active.rolling(window, min_periods=window).mean() * periods_per_year / te.replace(0, np.nan)
        pg = (1 + p).rolling(window, min_periods=window).apply(lambda x: float(np.prod(x)), raw=True)
        bg = (1 + b).rolling(window, min_periods=window).apply(lambda x: float(np.prod(x)), raw=True)
        out["Rolling Active Return"] = pg / bg - 1
        if (b <= -1).any():
            raise ValueError("Benchmark returns must be greater than -100%.")
        def capture_ratio(upside: bool) -> pd.Series:
            portfolio_values = p.to_numpy(dtype=float)
            benchmark_values = b.to_numpy(dtype=float)
            ratios = np.full(len(p), np.nan, dtype=float)
            for end in range(window - 1, len(p)):
                start = end - window + 1
                p_window = portfolio_values[start:end + 1]
                b_window = benchmark_values[start:end + 1]
                mask = b_window > 0 if upside else b_window < 0
                if not mask.any():
                    continue
                benchmark_growth = float(np.prod(1 + b_window[mask]) - 1)
                if np.isclose(benchmark_growth, 0.0):
                    continue
                portfolio_growth = float(np.prod(1 + p_window[mask]) - 1)
                ratios[end] = portfolio_growth / benchmark_growth
            return pd.Series(ratios, index=p.index)
        out["Rolling Upside Capture"] = capture_ratio(True)
        out["Rolling Downside Capture"] = capture_ratio(False)
    return out.replace([np.inf, -np.inf], np.nan)


def performance_attribution_page() -> None:
    st.title("PORTFOLIO PERFORMANCE ATTRIBUTION")
    st.caption("NAV performance · benchmark-relative analytics · drawdown · rolling risk · holdings contribution.")
    st.info("Analisis menggunakan file historis yang Anda unggah. Tidak ada NAV, benchmark, return, atau kontribusi aset yang dibuat otomatis.")

    with st.expander("WAREHOUSE-BACKED PORTFOLIO & BENCHMARK ATTRIBUTION", expanded=False):
        st.caption("Build portfolio and benchmark NAV directly from archived OHLCV. Uses strict common timestamps, static beginning-of-period weights and no forward-fill.")
        try:
            from market_data_warehouse import store_inventory
            inventory, _ = store_inventory()
            interval_options = sorted(inventory["interval"].dropna().astype(str).unique().tolist()) if not inventory.empty else []
            selected_interval = st.selectbox("Warehouse bar interval", interval_options or ["1d"], key="perf_wh_interval")
            interval_inventory = inventory[inventory["interval"].astype(str) == selected_interval] if not inventory.empty else inventory
            available_symbols = sorted(interval_inventory["symbol"].dropna().astype(str).str.upper().unique().tolist()) if not interval_inventory.empty else []
            if len(available_symbols) < 2:
                st.warning("Archive at least two instruments in the Warehouse: one portfolio holding and one separate benchmark.")
            else:
                selected_assets = st.multiselect("Portfolio holdings (equal-weight baseline)", available_symbols,
                                                 default=available_symbols[:min(3, max(1, len(available_symbols)-1))],
                                                 key="perf_wh_assets")
                benchmark_options = [symbol for symbol in available_symbols if symbol not in selected_assets]
                selected_benchmark = st.selectbox("Separate benchmark instrument", benchmark_options or available_symbols,
                                                  key="perf_wh_benchmark")
                bounds = interval_inventory[interval_inventory["symbol"].isin(selected_assets + [selected_benchmark])]
                min_date = pd.to_datetime(bounds["first_seen"], utc=True).min().date() if not bounds.empty else None
                max_date = pd.to_datetime(bounds["last_seen"], utc=True).max().date() if not bounds.empty else None
                date_cols = st.columns(2)
                with date_cols[0]:
                    warehouse_start = st.date_input("Start date", value=min_date, key="perf_wh_start") if min_date else None
                with date_cols[1]:
                    warehouse_end = st.date_input("End date", value=max_date, key="perf_wh_end") if max_date else None
                if st.button("BUILD WAREHOUSE PERFORMANCE ATTRIBUTION", key="perf_wh_build", disabled=not selected_assets):
                    try:
                        nav_wh, detail_wh, summary_wh = build_warehouse_performance_attribution(
                            selected_assets, selected_benchmark, interval=selected_interval,
                            start=str(warehouse_start) if warehouse_start else None,
                            end=str(warehouse_end) if warehouse_end else None,
                        )
                        prepared_wh = prepare_nav_series(nav_wh)
                        metrics_wh = performance_metrics(prepared_wh, 252, risk_free)
                        st.success(f"Built from {len(prepared_wh)} aligned return observations. Portfolio weights: equal-weight.")
                        st.dataframe(pd.DataFrame([metrics_wh]), use_container_width=True, hide_index=True)
                        st.subheader("Warehouse holdings contribution")
                        st.dataframe(summary_wh, use_container_width=True, hide_index=True)
                        st.bar_chart(summary_wh.set_index("Symbol")["Contribution %"])
                        st.download_button("EXPORT WAREHOUSE NAV CSV", nav_wh.to_csv(index=False).encode(),
                                           "ulil_warehouse_portfolio_nav.csv", "text/csv")
                        st.download_button("EXPORT WAREHOUSE ATTRIBUTION CSV", detail_wh.to_csv(index=False).encode(),
                                           "ulil_warehouse_holdings_attribution.csv", "text/csv")
                        st.download_button("EXPORT WAREHOUSE ATTRIBUTION SUMMARY CSV", summary_wh.to_csv(index=False).encode(),
                                           "ulil_warehouse_attribution_summary.csv", "text/csv")
                    except Exception as exc:
                        st.error(f"Warehouse attribution failed: {exc}")
        except Exception as exc:
            st.error(f"Warehouse inventory unavailable: {exc}")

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
            st.subheader("Institutional rolling risk & return monitor")
            rolling_window = st.selectbox("Rolling window (observations)", [21, 63, 126, 252], index=1, key="perf_rolling_window")
            rolling_metrics = rolling_performance_analytics(nav, int(rolling_window), int(periods), risk_free)
            st.line_chart(rolling_metrics[["Rolling Cumulative Return", "Rolling Maximum Drawdown"]].dropna())
            risk_columns = [c for c in [
                "Rolling Annualized Volatility", "Rolling Annualized Downside Deviation",
                "Rolling Ulcer Index",
                "Rolling Sharpe", "Rolling Sortino", "Rolling Calmar", "Rolling Beta",
                "Rolling Tracking Error", "Rolling Information Ratio", "Rolling Active Return",
                "Rolling Jensen Alpha", "Rolling Appraisal Ratio", "Rolling Treynor Ratio", "Rolling Modigliani M2",
                "Rolling Upside Capture", "Rolling Downside Capture",
            ] if c in rolling_metrics.columns]
            st.subheader("Rolling institutional risk, efficiency & benchmark capture")
            st.line_chart(rolling_metrics[risk_columns].dropna(how="all"))
            st.download_button("EXPORT ROLLING RISK & RETURN CSV", rolling_metrics.to_csv().encode(),
                               "ulil_rolling_risk_return_analytics.csv", "text/csv")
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

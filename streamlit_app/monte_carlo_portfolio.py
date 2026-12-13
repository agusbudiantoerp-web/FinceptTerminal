from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def simulate_portfolio_paths(returns: pd.DataFrame, weights, initial_value: float = 100_000_000,
                            horizon_days: int = 252, paths: int = 10_000,
                            method: str = "Historical Bootstrap", seed: int = 2026) -> dict:
    """Simulate correlated daily portfolio paths from aligned historical asset returns."""
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] < 1:
        raise ValueError("Provide a daily return DataFrame with at least one asset.")
    if returns.columns.has_duplicates or any(not str(c).strip() for c in returns.columns):
        raise ValueError("Asset columns must be unique and non-empty.")
    if returns.index.has_duplicates or returns.index.hasnans:
        raise ValueError("Return observations must have unique, non-missing dates or index values.")
    if returns.apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Boolean values are not valid asset returns.")
    frame = returns.apply(pd.to_numeric, errors="coerce")
    values = frame.to_numpy(dtype=float)
    if len(frame) < 60:
        raise ValueError("At least 60 complete daily observations and unique asset columns are required.")
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Daily simple returns must be finite, complete, and greater than -100%.")
    try:
        raw_weights = np.asarray(weights, dtype=object)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Weights must be finite numeric values matching the assets.") from exc
    if any(isinstance(x, (bool, np.bool_)) for x in raw_weights.reshape(-1)):
        raise ValueError("Weights must be numeric, not boolean.")
    try:
        w = np.asarray(weights, dtype=float).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Weights must be finite numeric values matching the assets.") from exc
    if w.shape != (frame.shape[1],) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Weights must be finite, nonnegative, and match the assets.")
    weight_scale = float(np.max(w)) if len(w) else 0.0
    if weight_scale <= 0:
        raise ValueError("Weights must have a positive total.")
    scaled_weights = w / weight_scale
    weight_total = float(scaled_weights.sum())
    if not np.isfinite(weight_total) or weight_total <= 0:
        raise ValueError("Weights must have a finite positive total.")
    w = scaled_weights / weight_total
    if isinstance(initial_value, (bool, np.bool_)):
        raise ValueError("Initial investment must be numeric, not boolean.")
    try:
        initial_value = float(initial_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Initial investment must be positive and finite.") from exc
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Initial investment must be positive and finite.")
    if (not isinstance(horizon_days, (int, np.integer)) or isinstance(horizon_days, (bool, np.bool_))
            or not 5 <= horizon_days <= 365):
        raise ValueError("Horizon must be an integer between 5 and 365 trading days.")
    if (not isinstance(paths, (int, np.integer)) or isinstance(paths, (bool, np.bool_))
            or not 1_000 <= paths <= 20_000):
        raise ValueError("Number of paths must be an integer between 1,000 and 20,000.")
    if (not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_))
            or not 0 <= seed <= 2_147_483_647):
        raise ValueError("Seed must be an integer between 0 and 2,147,483,647.")
    rng = np.random.default_rng(int(seed))
    if method == "Historical Bootstrap":
        sampled_indices = rng.integers(0, len(values), size=(paths, horizon_days))
        sampled = values[sampled_indices]
    elif method == "Multivariate Normal":
        mean = values.mean(axis=0)
        cov = np.cov(values, rowvar=False) if values.shape[1] > 1 else np.array([[np.var(values[:, 0], ddof=1)]])
        cov = np.atleast_2d(cov)
        cov = (cov + cov.T) / 2 + np.eye(len(w)) * 1e-12
        eigval, eigvec = np.linalg.eigh(cov)
        cov = (eigvec * np.maximum(eigval, 1e-12)) @ eigvec.T
        sampled = rng.multivariate_normal(mean, cov, size=(paths, horizon_days), check_valid="raise")
        sampled = np.maximum(sampled, -0.999999)
    else:
        raise ValueError("Method must be Historical Bootstrap or Multivariate Normal.")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        portfolio_returns = np.einsum("phn,n->ph", sampled, w)
        growth = np.maximum(1.0 + portfolio_returns, 1e-12)
        wealth = np.empty((paths, horizon_days + 1), dtype=float)
        wealth[:, 0] = initial_value
        wealth[:, 1:] = initial_value * np.cumprod(growth, axis=1)
    if not np.isfinite(portfolio_returns).all() or not np.isfinite(wealth).all():
        raise ValueError("Simulated portfolio wealth overflowed; reduce the investment, horizon, or return scale.")
    terminal = wealth[:, -1]
    total_returns = terminal / initial_value - 1.0
    running_peak = np.maximum.accumulate(wealth, axis=1)
    drawdowns = wealth / running_peak - 1.0
    max_drawdowns = drawdowns.min(axis=1)
    loss_distribution = initial_value - terminal
    var95 = float(np.quantile(loss_distribution, 0.95))
    tail = loss_distribution[loss_distribution >= var95]
    loss_count = int(np.sum(terminal < initial_value))
    probability_loss = loss_count / paths
    z = 1.959963984540054
    denom = 1.0 + z*z/paths
    center = (probability_loss + z*z/(2*paths)) / denom
    margin = z * np.sqrt(probability_loss*(1-probability_loss)/paths + z*z/(4*paths*paths)) / denom
    return {
        "wealth_paths": wealth, "terminal_values": terminal, "total_returns": total_returns,
        "max_drawdowns": max_drawdowns, "losses": loss_distribution,
        "mean_terminal": float(np.mean(terminal)), "median_terminal": float(np.median(terminal)),
        "probability_loss": float(probability_loss),
        "probability_loss_ci95": (float(max(0.0, center-margin)), float(min(1.0, center+margin))),
        "var95": var95, "cvar95": float(np.mean(tail)) if len(tail) else var95,
        "p01": float(np.quantile(terminal, 0.01)), "p05": float(np.quantile(terminal, 0.05)),
        "p10": float(np.quantile(terminal, 0.10)), "p25": float(np.quantile(terminal, 0.25)),
        "p75": float(np.quantile(terminal, 0.75)), "p90": float(np.quantile(terminal, 0.90)),
        "p95": float(np.quantile(terminal, 0.95)), "p99": float(np.quantile(terminal, 0.99)),
        "median_max_drawdown": float(np.median(max_drawdowns)),
        "worst_max_drawdown_5pct": float(np.quantile(max_drawdowns, 0.05)),
        "weights": w, "assets": list(frame.columns), "observations": len(frame),
        "horizon_days": horizon_days, "paths": paths, "method": method, "seed": seed,
    }


def build_monte_carlo_returns_from_warehouse(
    symbols, interval: str = "1d", start: str | None = None,
    end: str | None = None, path: str | None = None,
    min_observations: int = 60,
) -> pd.DataFrame:
    """Build strict synchronized simple returns from shared warehouse OHLCV."""
    from market_data_warehouse import read_bars

    if not isinstance(symbols, (list, tuple)) or not 1 <= len(symbols) <= 40:
        raise ValueError("Select between 1 and 40 warehouse instruments.")
    normalized = [str(symbol).strip().upper() for symbol in symbols]
    if any(not symbol or any(ch.isspace() for ch in symbol) for symbol in normalized):
        raise ValueError("Warehouse symbols must be non-empty and contain no spaces.")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Warehouse symbols must be unique.")
    if interval not in {"1d", "1wk", "1mo"}:
        raise ValueError("Monte Carlo warehouse interval must be 1d, 1wk or 1mo.")
    if isinstance(min_observations, bool) or not isinstance(min_observations, int) or min_observations < 2:
        raise ValueError("Minimum observations must be an integer of at least 2.")
    bars = read_bars(normalized, interval=interval, path=path, start=start, end=end)
    if bars.empty:
        raise ValueError("No matching OHLCV bars found in the Historical Market Data Warehouse.")
    missing = sorted(set(normalized) - set(bars["symbol"].astype(str).str.upper()))
    if missing:
        raise ValueError("Warehouse is missing selected instruments: " + ", ".join(missing))
    bars = bars[bars["symbol"].astype(str).str.upper().isin(normalized)].copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
    bars["close"] = pd.to_numeric(bars["close"], errors="coerce")
    if bars["timestamp"].isna().any() or not np.isfinite(bars["close"].to_numpy(dtype=float)).all() or bars["close"].le(0).any():
        raise ValueError("Warehouse closes must have valid timestamps and finite positive prices.")
    if bars.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate warehouse symbol/timestamp bars cannot be synchronized.")
    closes = bars.pivot(index="timestamp", columns="symbol", values="close").sort_index()
    closes = closes.reindex(columns=normalized).dropna(how="any")
    returns = closes.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < min_observations:
        raise ValueError(
            f"Only {len(returns)} synchronized return observations; at least {min_observations} are required."
        )
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Warehouse produced invalid simple returns; inspect source prices.")
    returns.columns = [str(column).upper() for column in returns.columns]
    returns.index.name = "Date"
    return returns


def monte_carlo_portfolio_page():
    st.title("MONTE CARLO PORTFOLIO SIMULATION")
    st.caption("Correlated multi-asset scenario simulation, terminal wealth distribution, loss probability, VaR/CVaR and drawdown analysis.")
    source_mode = st.radio("Historical return source", ["Warehouse OHLCV", "CSV returns"], horizontal=True, key="ulil_mc_source")
    returns = None
    if source_mode == "Warehouse OHLCV":
        try:
            from market_data_warehouse import store_inventory
            inventory, _ = store_inventory()
            available = sorted(inventory.loc[inventory["interval"].isin(["1d", "1wk", "1mo"]), "symbol"].astype(str).str.upper().unique())
            if not available:
                st.info("Warehouse belum memiliki OHLCV daily/weekly/monthly. Arsipkan data melalui Market Data Hub terlebih dahulu, atau pilih CSV returns.")
                return
            w1, w2 = st.columns([2, 1])
            with w1:
                selected_symbols = st.multiselect("Warehouse instruments", available, default=available[:min(3, len(available))], max_selections=40, key="ulil_mc_wh_symbols")
            with w2:
                interval = st.selectbox("Bar interval", ["1d", "1wk", "1mo"], key="ulil_mc_wh_interval")
            d1, d2 = st.columns(2)
            with d1:
                start_date = st.date_input("Start date", value=None, key="ulil_mc_wh_start")
            with d2:
                end_date = st.date_input("End date", value=None, key="ulil_mc_wh_end")
            if st.button("LOAD SYNCHRONIZED WAREHOUSE RETURNS", type="primary", key="ulil_mc_wh_load"):
                returns = build_monte_carlo_returns_from_warehouse(
                    selected_symbols, interval=interval,
                    start=start_date.isoformat() if start_date else None,
                    end=end_date.isoformat() if end_date else None,
                )
                st.session_state["ulil_mc_warehouse_returns"] = returns
                st.session_state["ulil_mc_warehouse_config"] = (tuple(selected_symbols), interval, start_date, end_date)
            config = (tuple(selected_symbols), interval, start_date, end_date)
            if st.session_state.get("ulil_mc_warehouse_config") == config:
                returns = st.session_state.get("ulil_mc_warehouse_returns")
            if returns is None:
                st.info("Pilih instrumen lalu muat data. Hanya tanggal yang tersedia lengkap untuk semua aset yang digunakan; tidak ada forward-fill.")
                return
            st.caption(f"Warehouse source · {len(returns)} synchronized returns · {interval} · no forward-fill")
        except Exception as exc:
            st.error(f"Warehouse data could not be loaded: {exc}")
            return
    else:
        upload = st.file_uploader("Daily asset returns CSV (Date + ticker columns)", type=["csv"], key="ulil_mc_returns")
        if upload is None:
            st.info("Upload at least 60 aligned daily return observations. Use decimal returns unless the percentage option is selected.")
            return
        try:
            raw = pd.read_csv(upload)
            if "Date" not in raw:
                raise ValueError("CSV must contain a Date column.")
            raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
            if raw["Date"].isna().any() or raw["Date"].duplicated().any():
                raise ValueError("Date values must be valid and unique.")
            returns = raw.set_index("Date").sort_index()
            returns.columns = [str(c).strip().upper() for c in returns.columns]
            if returns.columns.has_duplicates or not len(returns.columns):
                raise ValueError("Ticker columns must be unique and non-empty.")
            if st.checkbox("Returns are entered as percentages", key="ulil_mc_pct"):
                returns = returns / 100
        except (ValueError, TypeError, pd.errors.ParserError) as exc:
            st.error(str(exc))
            return
        assets = list(returns.columns)
        st.subheader("Portfolio assumptions")
        default_weights = np.repeat(100.0 / len(assets), len(assets))
        weights = []
        cols = st.columns(min(4, len(assets)))
        for i, ticker in enumerate(assets):
            with cols[i % len(cols)]:
                weights.append(st.number_input(f"{ticker} weight %", min_value=0.0, max_value=100.0,
                                               value=float(default_weights[i]), step=1.0,
                                               key=f"ulil_mc_weight_{ticker}") / 100)
        c1,c2,c3 = st.columns(3)
        with c1: initial = st.number_input("Initial investment", min_value=1_000.0, value=100_000_000.0, step=1_000_000.0, key="ulil_mc_initial")
        with c2: horizon = st.slider("Horizon (trading days)", 5, 365, 252, key="ulil_mc_horizon")
        with c3: npaths = st.select_slider("Simulation paths", options=[1000,2500,5000,10000,15000,20000], value=10000, key="ulil_mc_paths")
        method = st.radio("Simulation model", ["Historical Bootstrap","Multivariate Normal"], horizontal=True, key="ulil_mc_method")
        seed = st.number_input("Random seed (reproducibility)", min_value=0, max_value=2_147_483_647, value=2026, step=1, key="ulil_mc_seed")
        st.caption(f"Portfolio weights total {sum(weights)*100:.2f}%; the model normalizes entered weights.")
        if st.button("RUN MONTE CARLO SIMULATION", type="primary", use_container_width=True):
            try:
                result = simulate_portfolio_paths(returns, weights, initial, horizon, npaths, method, int(seed))
                st.session_state["ulil_mc_result"] = result
                st.session_state["ulil_mc_assets"] = assets
            except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
                st.error(str(exc))
        result = st.session_state.get("ulil_mc_result")
        if result and st.session_state.get("ulil_mc_assets") == assets:
            st.subheader("Simulation results")
            metrics = [
                ("Mean terminal value", f"{result['mean_terminal']:,.2f}"),
                ("Median terminal value", f"{result['median_terminal']:,.2f}"),
                ("Probability of loss", f"{result['probability_loss']:.1%}"),
                ("95% VaR (loss)", f"{result['var95']:,.2f}"),
                ("95% CVaR (loss)", f"{result['cvar95']:,.2f}"),
                ("Median max drawdown", f"{result['median_max_drawdown']:.1%}"),
            ]
            cols = st.columns(3)
            for i,(label,value) in enumerate(metrics):
                cols[i%3].metric(label,value)
            wealth = result["wealth_paths"]
            fan = pd.DataFrame({
                "Trading day": np.arange(wealth.shape[1]),
                "5th percentile": np.quantile(wealth,0.05,axis=0),
                "25th percentile": np.quantile(wealth,0.25,axis=0),
                "Median": np.quantile(wealth,0.50,axis=0),
                "75th percentile": np.quantile(wealth,0.75,axis=0),
                "95th percentile": np.quantile(wealth,0.95,axis=0),
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fan["Trading day"],y=fan["95th percentile"],mode="lines",line={"width":0},showlegend=False))
            fig.add_trace(go.Scatter(x=fan["Trading day"],y=fan["5th percentile"],mode="lines",line={"width":0},fill="tonexty",name="5–95% range"))
            fig.add_trace(go.Scatter(x=fan["Trading day"],y=fan["75th percentile"],mode="lines",line={"width":0},showlegend=False))
            fig.add_trace(go.Scatter(x=fan["Trading day"],y=fan["25th percentile"],mode="lines",line={"width":0},fill="tonexty",name="25–75% range"))
            fig.add_trace(go.Scatter(x=fan["Trading day"],y=fan["Median"],mode="lines",name="Median"))
            fig.update_layout(title="Portfolio wealth simulation fan chart",xaxis_title="Trading days",yaxis_title="Portfolio value")
            st.plotly_chart(fig,use_container_width=True)
            hist = pd.DataFrame({"Terminal portfolio value":result["terminal_values"]})
            st.plotly_chart(px.histogram(hist,x="Terminal portfolio value",nbins=60,title="Terminal wealth distribution"),use_container_width=True)
            st.subheader("Terminal wealth percentiles and simulation uncertainty")
            ci_low, ci_high = result["probability_loss_ci95"]
            st.caption(f"95% Wilson interval for simulated probability of loss: {ci_low:.2%}–{ci_high:.2%}. This quantifies Monte Carlo sampling uncertainty, not forecast confidence.")
            st.dataframe(pd.DataFrame([{"Percentile":"1st","Value":result["p01"]},{"Percentile":"5th","Value":result["p05"]},
                                       {"Percentile":"10th","Value":result["p10"]},{"Percentile":"25th","Value":result["p25"]},
                                       {"Percentile":"Median","Value":result["median_terminal"]},{"Percentile":"75th","Value":result["p75"]},
                                       {"Percentile":"90th","Value":result["p90"]},{"Percentile":"95th","Value":result["p95"]},
                                       {"Percentile":"99th","Value":result["p99"]}]),use_container_width=True,hide_index=True)
            st.download_button("EXPORT TERMINAL SCENARIOS CSV",hist.to_csv(index=False).encode(),"ulil_monte_carlo_terminal_scenarios.csv","text/csv")
            st.download_button("EXPORT WEALTH FAN CHART CSV",fan.to_csv(index=False).encode(),"ulil_monte_carlo_fan_chart.csv","text/csv")
            st.caption(f"{result['paths']:,} paths · {result['horizon_days']} trading days · {result['observations']} historical observations · {result['method']} · seed {result['seed']}. Model is scenario analysis, not a forecast. Historical bootstrap preserves observed cross-asset daily co-movement but assumes sampled days are representative; multivariate normal assumes a Gaussian return distribution. Results exclude fees, taxes, liquidity, market impact, regime shifts and rebalancing unless implicit in the fixed-weight daily portfolio calculation.")

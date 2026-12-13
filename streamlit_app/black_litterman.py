from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.optimize import minimize


def black_litterman_posterior(returns: pd.DataFrame, market_weights,
                              views: pd.DataFrame, risk_aversion: float = 2.5,
                              tau: float = 0.05) -> dict:
    """Black-Litterman posterior with confidence-scaled diagonal view uncertainty."""
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] < 2 or len(returns) < 60:
        raise ValueError("Provide at least 60 daily observations for at least two assets.")
    r = returns.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if r.shape[1] < 2 or r.columns.has_duplicates or (r <= -1).any().any():
        raise ValueError("Returns must be complete, unique, and greater than -100%.")
    if len(r) < 60:
        raise ValueError("At least 60 complete aligned daily observations are required after cleaning.")
    assets = list(r.columns)
    n = len(assets)
    w = np.asarray(market_weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Market weights must be finite, nonnegative and match the assets.")
    w = w / w.sum()
    if not np.isfinite(risk_aversion) or not 0.1 <= risk_aversion <= 10:
        raise ValueError("Risk aversion must be between 0.1 and 10.")
    if not np.isfinite(tau) or not 0.001 <= tau <= 1:
        raise ValueError("Tau must be between 0.001 and 1.")
    if not isinstance(views, pd.DataFrame) or not {"View", "Ticker", "Exposure", "Expected Return %", "Confidence %"}.issubset(views.columns):
        raise ValueError("Views need View, Ticker, Exposure, Expected Return %, Confidence % columns.")
    if views.empty:
        raise ValueError("Add at least one investor view.")
    cov = r.cov().to_numpy(dtype=float) * 252
    cov = (cov + cov.T) / 2 + np.eye(n) * 1e-8
    pi = risk_aversion * cov @ w
    names = list(dict.fromkeys(views["View"].astype(str).str.strip()))
    if any(not x for x in names):
        raise ValueError("View names cannot be empty.")
    p = np.zeros((len(names), n), dtype=float)
    q = np.zeros(len(names), dtype=float)
    conf = np.zeros(len(names), dtype=float)
    name_to_row = {name: i for i, name in enumerate(names)}
    for _, row in views.iterrows():
        view = str(row["View"]).strip()
        ticker = str(row["Ticker"]).strip()
        if ticker not in assets:
            raise ValueError(f"View ticker {ticker} is not in the return dataset.")
        exposure = float(row["Exposure"])
        expected = float(row["Expected Return %"])
        confidence = float(row["Confidence %"]) / 100
        if not np.isfinite([exposure, expected, confidence]).all() or not 0 < confidence < 1:
            raise ValueError("View exposure/return must be finite and confidence must be between 0 and 100%.")
        idx = name_to_row[view]
        if p[idx, assets.index(ticker)] != 0:
            raise ValueError(f"Duplicate ticker exposure within view {view}.")
        p[idx, assets.index(ticker)] = exposure
        q[idx] = expected / 100
        conf[idx] = confidence
    if (np.linalg.norm(p, axis=1) == 0).any():
        raise ValueError("Every view must include at least one non-zero exposure.")
    tau_cov = tau * cov
    projected = p @ tau_cov @ p.T
    omega = np.diag(np.maximum(np.diag(projected) * (1 - conf) / conf, 1e-10))
    middle = p @ tau_cov @ p.T + omega
    posterior_mean = pi + tau_cov @ p.T @ np.linalg.solve(middle, q - p @ pi)
    posterior_cov = cov + tau_cov - tau_cov @ p.T @ np.linalg.solve(middle, p @ tau_cov)
    posterior_cov = (posterior_cov + posterior_cov.T) / 2 + np.eye(n) * 1e-10
    def solve_weights(mu, covariance_matrix):
        def objective(x):
            return float(0.5 * risk_aversion * x @ covariance_matrix @ x - mu @ x)
        result = minimize(objective, w.copy(), method="SLSQP",
                          bounds=[(0.0, 1.0)] * n,
                          constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                          options={"maxiter": 1000, "ftol": 1e-12})
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError(f"Long-only optimizer did not converge: {result.message}")
        x = np.maximum(result.x, 0)
        return x / x.sum()
    posterior_weights = solve_weights(posterior_mean, posterior_cov)
    equilibrium_weights = solve_weights(pi, cov)
    table = pd.DataFrame({"Ticker": assets, "Market Weight %": w*100,
                          "Prior Return %": pi*100, "Posterior Return %": posterior_mean*100,
                          "Equilibrium Weight %": equilibrium_weights*100,
                          "Black-Litterman Weight %": posterior_weights*100,
                          "Weight Change (pp)": (posterior_weights-w)*100})
    view_table = pd.DataFrame({"View": names, "Implied Prior %": (p @ pi)*100,
                               "Expected View %": q*100, "Confidence %": conf*100})
    return {"allocation": table, "views": view_table, "prior_returns": pi,
            "posterior_returns": posterior_mean, "posterior_covariance": posterior_cov,
            "market_weights": w, "weights": posterior_weights, "observations": len(r),
            "risk_aversion": risk_aversion, "tau": tau}



def build_black_litterman_returns_from_warehouse(
    symbols, interval: str = "1d", start: str | None = None,
    end: str | None = None, path: str | None = None,
    min_observations: int = 60,
) -> pd.DataFrame:
    """Build strict complete-case decimal returns from the shared OHLCV warehouse."""
    try:
        from .market_data_warehouse import read_bars
    except ImportError:
        from market_data_warehouse import read_bars
    if isinstance(symbols, (str, bytes)):
        raise ValueError("Warehouse symbols must be a list of at least two instruments.")
    normalized = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if not 2 <= len(normalized) <= 40:
        raise ValueError("Select at least two and at most 40 warehouse instruments.")
    if interval not in {"1d", "1wk", "1mo"}:
        raise ValueError("Black-Litterman warehouse interval must be 1d, 1wk or 1mo.")
    if isinstance(min_observations, bool) or not isinstance(min_observations, int) or min_observations < 2:
        raise ValueError("Minimum observations must be an integer of at least two.")
    bars = read_bars(normalized, interval=interval, path=path, start=start, end=end, limit=1_000_000)
    if bars.empty:
        raise ValueError("No matching OHLCV bars found in the warehouse. Ingest history first.")
    bars = bars.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
    bars["close"] = pd.to_numeric(bars["close"], errors="coerce")
    bars = bars.dropna(subset=["timestamp", "close"])
    if (bars["close"] <= 0).any():
        raise ValueError("Warehouse close prices must be positive.")
    prices = bars.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last")
    missing = sorted(set(normalized) - set(prices.columns))
    if missing:
        raise ValueError("No warehouse prices available for: " + ", ".join(missing))
    prices = prices.reindex(columns=normalized).sort_index()
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < min_observations:
        raise ValueError(f"Only {len(returns)} synchronized return observations; need at least {min_observations}.")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Warehouse returns contain invalid or non-finite values.")
    result = returns.reset_index().rename(columns={"timestamp": "Date"})
    if "Date" not in result.columns:
        result = result.rename(columns={result.columns[0]: "Date"})
    return result

def black_litterman_page():
    st.title("BLACK-LITTERMAN PORTFOLIO ALLOCATION")
    st.caption("Combines market-implied equilibrium returns with explicit investor views and confidence levels, then solves a long-only posterior allocation.")
    source_mode = st.radio("Historical return source", ["Warehouse OHLCV", "CSV returns"], horizontal=True, key="ulil_bl_source_mode")
    returns = None
    if source_mode == "Warehouse OHLCV":
        try:
            from .market_data_warehouse import store_inventory
        except ImportError:
            from market_data_warehouse import store_inventory
        inventory, _quotes = store_inventory()
        available = sorted(inventory.loc[inventory["interval"].isin(["1d", "1wk", "1mo"]), "symbol"].dropna().unique().tolist()) if not inventory.empty else []
        if not available:
            st.info("Warehouse masih kosong. Buka Historical Market Data Warehouse untuk ingest Yahoo Finance history atau CSV OHLCV.")
            return
        selected = st.multiselect("Warehouse instruments", available, default=available[:min(6, len(available))], key="ulil_bl_warehouse_symbols")
        interval = st.selectbox("Warehouse bar interval", ["1d", "1wk", "1mo"], key="ulil_bl_warehouse_interval")
        date1, date2 = st.columns(2)
        with date1:
            start_date = st.date_input("History start", value=pd.Timestamp("2018-01-01").date(), key="ulil_bl_warehouse_start")
        with date2:
            end_date = st.date_input("History end (inclusive)", value=pd.Timestamp.today().date(), key="ulil_bl_warehouse_end")
        if st.button("LOAD SYNCHRONIZED RETURNS FROM WAREHOUSE", type="primary", key="ulil_bl_load_warehouse"):
            try:
                loaded = build_black_litterman_returns_from_warehouse(selected, interval, start_date.isoformat(), end_date.isoformat())
                st.session_state["ulil_bl_warehouse_returns"] = loaded
                st.session_state["ulil_bl_warehouse_signature"] = (tuple(selected), interval, start_date.isoformat(), end_date.isoformat())
                st.success(f"Loaded {len(loaded)} synchronized return observations for {len(selected)} assets.")
            except Exception as exc:
                st.error(f"Warehouse data load failed: {exc}")
        signature = (tuple(selected), interval, start_date.isoformat(), end_date.isoformat())
        if st.session_state.get("ulil_bl_warehouse_signature") == signature:
            raw = st.session_state.get("ulil_bl_warehouse_returns")
            if raw is not None:
                returns = raw.set_index("Date").sort_index()
    else:
        returns_file = st.file_uploader("Daily asset returns CSV (Date + ticker columns)", type=["csv"], key="ulil_bl_returns")
        if returns_file is not None:
            raw = pd.read_csv(returns_file)
            if "Date" not in raw:
                raise ValueError("CSV must contain a Date column.")
            raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
            if raw["Date"].isna().any() or raw["Date"].duplicated().any():
                raise ValueError("Date values must be valid and unique.")
            raw = raw.set_index("Date").sort_index()
            raw.columns = [str(c).strip().upper() for c in raw.columns]
            if raw.columns.has_duplicates:
                raise ValueError("Ticker columns must be unique.")
            if st.checkbox("Returns are entered as percentages", key="ulil_bl_pct"):
                raw = raw / 100
            returns = raw
    if returns is None:
        st.info("Load at least 60 synchronized observations from the warehouse or upload daily decimal returns CSV (0.01 = +1%).")
        return
    try:
        assets = list(returns.columns)
        st.subheader("Market capitalization / equilibrium weights")
        default = np.repeat(1/len(assets), len(assets))
        weights = []
        cols = st.columns(min(4, len(assets)))
        for i, ticker in enumerate(assets):
            with cols[i % len(cols)]:
                weights.append(st.number_input(f"{ticker} weight %", min_value=0.0, max_value=100.0,
                                               value=float(default[i]*100), step=1.0, key=f"ulil_bl_w_{ticker}")/100)
        st.caption(f"Current input weights total: {sum(weights)*100:.2f}%. They are normalized by the model.")
        st.subheader("Investor views")
        view_template = pd.DataFrame([
            {"View":"View 1","Ticker":assets[0],"Exposure":1.0,"Expected Return %":10.0,"Confidence %":65.0},
            {"View":"View 1","Ticker":assets[1],"Exposure":-1.0,"Expected Return %":0.0,"Confidence %":65.0},
        ])
        view_csv = st.file_uploader("Optional views CSV (View, Ticker, Exposure, Expected Return %, Confidence %)", type=["csv"], key="ulil_bl_views")
        views = pd.read_csv(view_csv) if view_csv is not None else view_template
        edited = st.data_editor(views, num_rows="dynamic", use_container_width=True, key="ulil_bl_editor")
        a,b = st.columns(2)
        with a: risk = st.slider("Risk aversion", 0.1, 10.0, 2.5, 0.1, key="ulil_bl_risk")
        with b: tau = st.slider("Tau", 0.001, 1.0, 0.05, 0.001, key="ulil_bl_tau")
        if st.button("CALCULATE BLACK-LITTERMAN ALLOCATION", type="primary", use_container_width=True):
            try:
                result = black_litterman_posterior(returns, weights, edited, risk, tau)
                st.session_state["ulil_bl_result"] = result
                st.session_state["ulil_bl_asset_names"] = assets
            except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
                st.error(str(exc))
        result = st.session_state.get("ulil_bl_result")
        if result and st.session_state.get("ulil_bl_asset_names") == assets:
            st.subheader("Posterior allocation")
            st.dataframe(result["allocation"], use_container_width=True, hide_index=True)
            chart = result["allocation"].melt(id_vars="Ticker", value_vars=["Market Weight %","Black-Litterman Weight %"],
                                              var_name="Allocation", value_name="Weight")
            st.plotly_chart(px.bar(chart, x="Ticker", y="Weight", color="Allocation", barmode="group"), use_container_width=True)
            st.subheader("Investor view impact")
            st.dataframe(result["views"], use_container_width=True, hide_index=True)
            st.download_button("EXPORT POSTERIOR ALLOCATION CSV", result["allocation"].to_csv(index=False).encode(),
                               "ulil_black_litterman_allocation.csv", "text/csv")
            st.caption("Market weights are user-provided proxies; they are not independently verified market-cap weights. Views are user assumptions. The diagonal confidence model is a simplified Omega specification. Expected returns are annualized from daily sample covariance and user view inputs. Long-only, fully invested optimization; no taxes, costs, liquidity, constraints by sector, or live execution.")
    except (ValueError, TypeError, pd.errors.ParserError) as exc:
        st.error(str(exc))

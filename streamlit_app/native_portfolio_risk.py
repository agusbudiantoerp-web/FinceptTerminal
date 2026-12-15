from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO_DIR = ROOT / "fincept-qt" / "scripts" / "Analytics" / "portfolioManagement"
PORTFOLIO_ENGINE = PORTFOLIO_DIR / "portfolio_analytics.py"
RISK_ENGINE = PORTFOLIO_DIR / "risk_management.py"


def _run_engine(script: Path, command: str, payload: dict, timeout: int = 120) -> dict:
    if not script.is_file():
        return {"error": f"Original Fincept engine not found: {script.name}"}
    try:
        proc = subprocess.run(
            [sys.executable, str(script), command, json.dumps(payload, allow_nan=False)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
        )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            return {"error": (proc.stderr or "Native engine returned no output")[-3000:]}
        result = json.loads(lines[-1])
        if proc.returncode != 0 or (isinstance(result, dict) and result.get("error")):
            return {"error": result.get("error", proc.stderr[-3000:] if proc.stderr else "Native engine failed")}
        return result if isinstance(result, dict) else {"error": "Unexpected native engine response"}
    except subprocess.TimeoutExpired:
        return {"error": f"{script.name} timed out after {timeout} seconds."}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}



def build_common_close_matrix(price_series: dict[str, pd.Series]) -> pd.DataFrame:
    """Align valid closes on observed common timestamps without forward filling."""
    if not isinstance(price_series, dict) or not price_series:
        raise ValueError("At least one price series is required.")
    cleaned = {}
    for symbol, series in price_series.items():
        if not isinstance(symbol, str) or not symbol.strip() or not isinstance(series, pd.Series):
            raise ValueError("Price data must map non-empty symbols to pandas Series.")
        values = pd.to_numeric(series, errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        values = values[values > 0]
        values = values[~values.index.duplicated(keep="last")].sort_index()
        if not values.empty:
            cleaned[symbol.strip().upper()] = values.astype(float)
    if not cleaned:
        raise ValueError("No positive finite closing prices were available.")
    matrix = pd.concat(cleaned, axis=1, join="inner").sort_index()
    matrix = matrix.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if matrix.empty:
        raise ValueError("Selected assets have no common observed price timestamps.")
    if not np.isfinite(matrix.to_numpy(dtype=float)).all() or (matrix <= 0).any().any():
        raise ValueError("Aligned closing prices must be finite and positive.")
    return matrix


def calculate_aligned_returns(close_matrix: pd.DataFrame) -> pd.DataFrame:
    """Calculate close-to-close returns on common observed dates only."""
    if not isinstance(close_matrix, pd.DataFrame) or close_matrix.empty:
        raise ValueError("A non-empty aligned close matrix is required.")
    if close_matrix.shape[1] < 1:
        raise ValueError("At least one asset column is required.")
    prices = close_matrix.apply(pd.to_numeric, errors="coerce")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Closing prices must be finite and positive.")
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if not returns.empty and not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Calculated returns contain non-finite values.")
    return returns


def _prepare_returns(history_fn, symbols: list[str], period: str, benchmark: str):
    prices = {}
    for symbol in symbols:
        frame = history_fn(symbol, period)
        if frame is not None and not frame.empty and "Close" in frame:
            close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
            if len(close) >= 3:
                prices[symbol] = close
    if len(prices) < 1:
        return None, None, "No usable price history was returned for the selected holdings."
    try:
        close_frame = build_common_close_matrix(prices)
        returns = calculate_aligned_returns(close_frame)
    except ValueError as exc:
        return None, None, str(exc)
    if len(returns) < 30:
        return None, None, f"Only {len(returns)} common daily returns; at least 30 are required."
    market_returns = None
    if benchmark:
        market = history_fn(benchmark, period)
        if market is not None and not market.empty and "Close" in market:
            market_close = pd.to_numeric(market["Close"], errors="coerce").dropna()
            aligned = pd.concat([returns, market_close.pct_change(fill_method=None).rename("market")], axis=1).dropna()
            if len(aligned) >= 30:
                returns = aligned[returns.columns]
                market_returns = aligned["market"].astype(float).tolist()
    return returns, market_returns, None


def calculate_asset_contributions(returns: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Additive daily contribution attribution for a fixed-weight, daily-rebalanced portfolio."""
    if returns is None or returns.empty:
        return pd.DataFrame(columns=["Symbol", "Weight %", "Standalone return %", "Arithmetic contribution %", "Contribution share %"])
    columns = [c for c in returns.columns if c in weights]
    if not columns:
        raise ValueError("No return columns match the supplied portfolio weights.")
    w = pd.Series({c: float(weights[c]) for c in columns}, dtype=float)
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be finite, non-negative and have a positive total.")
    w = w / w.sum()
    clean = returns[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(how="any")
    if clean.empty:
        raise ValueError("No common valid return observations for attribution.")
    contributions = clean.mul(w, axis=1).sum(axis=0)
    portfolio_arithmetic = float(contributions.sum())
    rows = []
    for symbol in columns:
        series = clean[symbol]
        standalone = float((1 + series).prod() - 1)
        contribution = float(contributions[symbol])
        rows.append({
            "Symbol": symbol,
            "Weight %": float(w[symbol] * 100),
            "Standalone return %": standalone * 100,
            "Arithmetic contribution %": contribution * 100,
            "Contribution share %": contribution / portfolio_arithmetic * 100 if abs(portfolio_arithmetic) > 1e-12 else np.nan,
        })
    result = pd.DataFrame(rows).sort_values("Arithmetic contribution %", ascending=False).reset_index(drop=True)
    result.attrs["portfolio_arithmetic_return"] = portfolio_arithmetic
    return result



def calculate_component_risk_contributions(returns: pd.DataFrame, weights: dict[str, float],
                                           confidence: float = 0.95, annualization: int = 252) -> dict:
    """Euler volatility and historical expected-shortfall contributions."""
    if not isinstance(returns, pd.DataFrame) or returns.empty or returns.columns.has_duplicates:
        raise ValueError("Provide a non-empty return DataFrame with unique asset columns.")
    if returns.index.has_duplicates or returns.index.hasnans or len(returns) < 2:
        raise ValueError("At least two observations with unique, non-missing dates are required.")
    if not isinstance(weights, dict) or set(returns.columns) - set(weights):
        raise ValueError("A target weight is required for every return column.")
    if returns.apply(lambda col: col.map(lambda v: isinstance(v, (bool, np.bool_))).any()).any():
        raise ValueError("Returns cannot contain boolean values.")
    frame = returns.apply(pd.to_numeric, errors="coerce")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Returns must be complete, finite simple returns greater than -100%.")
    if isinstance(confidence, (bool, np.bool_)) or confidence not in (0.90, 0.95, 0.99):
        raise ValueError("Confidence must be 0.90, 0.95 or 0.99.")
    if isinstance(annualization, (bool, np.bool_)) or annualization not in (250, 252, 365):
        raise ValueError("Annualization must be 250, 252 or 365.")
    raw = [weights[column] for column in frame.columns]
    if any(isinstance(value, (bool, np.bool_)) for value in raw):
        raise ValueError("Weights must be numeric, not boolean.")
    try:
        w = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Weights must be finite non-negative numbers.") from exc
    total = float(w.sum()) if np.isfinite(w).all() else np.nan
    if not np.isfinite(total) or (w < 0).any() or total <= 0:
        raise ValueError("Weights must be finite, non-negative and have a positive total.")
    w = w / total
    covariance = frame.cov().to_numpy(dtype=float)
    variance = float(w @ covariance @ w)
    if not np.isfinite(covariance).all() or not np.isfinite(variance) or variance < -1e-12:
        raise ValueError("Covariance calculation produced invalid portfolio risk.")
    portfolio_vol = float(np.sqrt(max(variance, 0.0)) * np.sqrt(annualization))
    component_vol = (w * (covariance @ w) / np.sqrt(variance) * np.sqrt(annualization)
                     if variance > 1e-18 else np.zeros_like(w))
    portfolio_returns = values @ w
    cutoff = float(np.quantile(portfolio_returns, 1.0 - confidence))
    tail_mask = portfolio_returns <= cutoff
    tail = frame.loc[tail_mask]
    portfolio_es = float(-np.mean(portfolio_returns[tail_mask]))
    component_es = -tail.mean(axis=0).to_numpy(dtype=float) * w
    if not np.isfinite(np.concatenate([component_vol, component_es, [portfolio_vol, portfolio_es]])).all():
        raise ValueError("Risk contribution outputs are non-finite.")
    table = pd.DataFrame({
        "Symbol": frame.columns, "Weight %": w * 100,
        "Volatility Contribution %": component_vol * 100,
        "Volatility Risk Share %": component_vol / portfolio_vol * 100 if portfolio_vol > 1e-12 else np.nan,
        "Historical ES Contribution %": component_es * 100,
        "Historical ES Risk Share %": component_es / portfolio_es * 100 if abs(portfolio_es) > 1e-12 else np.nan,
        "Tail Observations": int(tail_mask.sum()),
    }).sort_values("Historical ES Contribution %", ascending=False).reset_index(drop=True)
    return {"attribution": table, "portfolio_annualized_volatility": portfolio_vol,
            "historical_expected_shortfall": portfolio_es, "historical_var_return_cutoff": cutoff,
            "confidence": confidence, "observations": len(frame), "tail_observations": int(tail_mask.sum()),
            "volatility_reconciliation_difference": float(component_vol.sum() - portfolio_vol),
            "expected_shortfall_reconciliation_difference": float(component_es.sum() - portfolio_es)}



def calculate_scenario_loss_attribution(
    scenario_returns: pd.DataFrame,
    weights: dict[str, float],
    portfolio_value: float,
) -> pd.DataFrame:
    """Translate user-supplied asset shock returns into additive portfolio loss attribution."""
    if not isinstance(scenario_returns, pd.DataFrame) or scenario_returns.empty:
        raise ValueError("Provide at least one scenario row.")
    if scenario_returns.columns.has_duplicates or "Scenario" not in scenario_returns.columns:
        raise ValueError("Scenario data must have a unique Scenario column.")
    assets = [column for column in scenario_returns.columns if column != "Scenario"]
    if not assets or not isinstance(weights, dict) or set(assets) != set(weights):
        raise ValueError("Scenario asset columns must exactly match the supplied portfolio weights.")
    if scenario_returns["Scenario"].isna().any() or scenario_returns["Scenario"].astype(str).str.strip().eq("").any():
        raise ValueError("Scenario names must be non-empty.")
    if scenario_returns["Scenario"].astype(str).duplicated().any():
        raise ValueError("Scenario names must be unique.")
    if scenario_returns[assets].apply(lambda col: col.map(lambda v: isinstance(v, (bool, np.bool_))).any()).any():
        raise ValueError("Scenario shocks must be numeric returns, not boolean values.")
    try:
        shocks = scenario_returns[assets].apply(pd.to_numeric, errors="raise").astype(float)
        value = float(portfolio_value)
        raw_weights = np.asarray([weights[name] for name in assets], dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Scenario shocks, weights and portfolio value must be numeric.") from None
    if not np.isfinite(shocks.to_numpy()).all() or (shocks.to_numpy() < -1).any():
        raise ValueError("Scenario shocks must be finite simple returns greater than or equal to -100%.")
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Portfolio value must be finite and positive.")
    if not np.isfinite(raw_weights).all() or (raw_weights < 0).any() or raw_weights.sum() <= 0:
        raise ValueError("Weights must be finite, non-negative and have a positive total.")
    normalized = raw_weights / raw_weights.sum()
    weighted = shocks.mul(normalized, axis=1)
    contribution = -weighted * value
    result = pd.DataFrame({"Scenario": scenario_returns["Scenario"].astype(str)})
    for asset in assets:
        result[f"{asset} loss contribution"] = contribution[asset].to_numpy(dtype=float)
    result["Portfolio loss"] = contribution.sum(axis=1).to_numpy(dtype=float)
    result["Portfolio loss %"] = (result["Portfolio loss"] / value) * 100
    result["Reconciliation difference"] = (
        result[[f"{asset} loss contribution" for asset in assets]].sum(axis=1)
        - result["Portfolio loss"]
    )
    return result


def native_portfolio_risk_page(history_fn):
    st.title("NATIVE FINCEPT PORTFOLIO & RISK WORKBENCH")
    st.caption("Runs Fincept's original portfolio_analytics.py and risk_management.py engines. Historical performance assumes daily rebalancing to target weights; benchmark comparison is shown when aligned benchmark returns are available. Market prices use Yahoo Finance and depend on provider coverage and timestamps.")
    with st.form("native_portfolio_risk_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            symbols_text = st.text_input("Holdings symbols (comma separated)", "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK")
            period = st.selectbox("Historical window", ["6mo", "1y", "2y", "5y"], index=1)
        with c2:
            weights_text = st.text_input("Weights in same order (%)", "35, 25, 20, 20")
            benchmark = st.text_input("Benchmark symbol", "^JKSE")
        with c3:
            risk_free = float(st.number_input("Annual risk-free rate (%)", min_value=-5.0, max_value=50.0, value=3.0, step=0.25)) / 100
            portfolio_value = float(st.number_input("Portfolio market value", min_value=1.0, value=1_000_000_000.0, step=100_000_000.0, format="%.0f"))
            frontier_points = int(st.number_input("Efficient frontier points", min_value=5, max_value=100, value=30))
        run = st.form_submit_button("RUN ORIGINAL FINCEPT PORTFOLIO + RISK ENGINES", type="primary", use_container_width=True)
    if not run:
        st.info("Masukkan ticker dan bobot portofolio. Gunakan ticker Yahoo Finance yang sesuai, misalnya BBCA.JK atau AAPL.")
        return

    symbols = list(dict.fromkeys(x.strip().upper() for x in symbols_text.split(",") if x.strip()))
    try:
        weights = [float(x.strip()) for x in weights_text.split(",") if x.strip()]
    except ValueError:
        st.error("Bobot harus berupa angka yang dipisahkan koma.")
        return
    if not symbols or len(symbols) < 1 or len(weights) != len(symbols):
        st.error("Jumlah bobot harus sama dengan jumlah ticker.")
        return
    if any(not np.isfinite(x) or x < 0 for x in weights) or sum(weights) <= 0:
        st.error("Bobot harus non-negatif dan totalnya lebih besar dari nol.")
        return
    weights = [x / sum(weights) for x in weights]
    with st.spinner("Mengunduh harga historis dan menjalankan mesin asli Fincept..."):
        returns, market_returns, error = _prepare_returns(history_fn, symbols, period, benchmark.strip().upper())
        if error:
            st.error(error)
            return
        payload = {
            "returns_data": {name: returns[name].astype(float).tolist() for name in returns.columns},
            "weights": weights,
            "risk_free_rate": risk_free,
            "frontier_points": frontier_points,
        }
        if market_returns is not None:
            payload["market_returns"] = market_returns
        portfolio = _run_engine(PORTFOLIO_ENGINE, "comprehensive_analysis", payload)
        risk_payload = {
            "returns_data": payload["returns_data"],
            "weights": weights,
            "portfolio_value": portfolio_value,
        }
        risk = _run_engine(RISK_ENGINE, "comprehensive_risk_analysis", risk_payload)

    if portfolio.get("error"):
        st.error(f"Portfolio engine: {portfolio['error']}")
        return
    if risk.get("error"):
        st.error(f"Risk engine: {risk['error']}")
        return

    metrics = portfolio.get("portfolio_metrics", {})
    risk_metrics = portfolio.get("risk_metrics", {})
    risk_basic = risk.get("basic_risk_metrics", {})
    c = st.columns(5)
    c[0].metric("EXPECTED RETURN / YEAR", f"{metrics.get('expected_return', 0) * 100:.2f}%")
    c[1].metric("ANNUAL VOLATILITY", f"{metrics.get('standard_deviation', 0) * 100:.2f}%")
    c[2].metric("SHARPE RATIO", f"{metrics.get('sharpe_ratio', 0):.3f}")
    c[3].metric("HISTORICAL VaR 95%", f"{risk_metrics.get('value_at_risk_95', 0) * 100:.2f}%")
    c[4].metric("MAX DRAWDOWN", f"{risk_metrics.get('maximum_drawdown', {}).get('max_drawdown', 0) * 100:.2f}%")
    st.subheader("Portfolio composition")
    st.dataframe(pd.DataFrame({"Symbol": list(returns.columns), "Weight": [weights[symbols.index(s)] for s in returns.columns], "Observations": [len(returns)] * len(returns.columns)}), use_container_width=True, hide_index=True)
    st.plotly_chart(px.pie(names=list(returns.columns), values=[weights[symbols.index(s)] for s in returns.columns], hole=0.45, title="Target asset allocation"), use_container_width=True)

    # Reconstruct a daily rebalanced-to-target-weight performance series from the
    # same aligned return observations used by the native Fincept analytics engine.
    aligned_weights = pd.Series(
        {symbol: weights[symbols.index(symbol)] for symbol in returns.columns},
        dtype=float,
    )
    aligned_weights = aligned_weights / aligned_weights.sum()
    portfolio_daily = returns[aligned_weights.index].mul(aligned_weights, axis=1).sum(axis=1)
    portfolio_daily = portfolio_daily.replace([np.inf, -np.inf], np.nan).dropna()
    if not portfolio_daily.empty:
        portfolio_equity = (1.0 + portfolio_daily).cumprod() * portfolio_value
        running_peak = portfolio_equity.cummax()
        portfolio_drawdown = portfolio_equity.div(running_peak).sub(1.0)
        rolling_volatility = portfolio_daily.rolling(63, min_periods=20).std() * np.sqrt(252)
        performance = pd.DataFrame({
            "Daily portfolio return": portfolio_daily,
            "Portfolio value": portfolio_equity,
            "Drawdown": portfolio_drawdown,
            "63-day annualized volatility": rolling_volatility,
        })
        benchmark_equity = None
        if market_returns is not None and len(market_returns) == len(portfolio_daily):
            benchmark_daily = pd.Series(market_returns, index=portfolio_daily.index, dtype=float)
            benchmark_daily = benchmark_daily.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            benchmark_equity = (1.0 + benchmark_daily).cumprod() * portfolio_value
            performance["Benchmark value"] = benchmark_equity
        attribution_weights = {symbol: float(aligned_weights[symbol]) for symbol in aligned_weights.index}
        attribution = calculate_asset_contributions(returns, attribution_weights)
        st.subheader("Portfolio performance attribution · asset contribution")
        st.caption("Additive contribution is the sum of daily target-weight × asset return. It reconciles to the portfolio's arithmetic daily-return sum; it is not a Brinson sector/selection attribution or a geometrically linked return decomposition.")
        st.dataframe(attribution, use_container_width=True, hide_index=True, column_config={
            "Weight %": st.column_config.NumberColumn(format="%.2f%%"),
            "Standalone return %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Arithmetic contribution %": st.column_config.NumberColumn(format="%+.3f%%"),
            "Contribution share %": st.column_config.NumberColumn(format="%+.2f%%"),
        })
        st.download_button("EXPORT ASSET CONTRIBUTION ATTRIBUTION CSV",
            attribution.to_csv(index=False).encode("utf-8"),
            "ulil_asset_performance_attribution.csv", "text/csv")
        st.subheader("Component risk attribution · Euler volatility & historical ES")
        risk_confidence = st.selectbox("Historical ES confidence", [0.90, 0.95, 0.99], index=1, key="ulil_component_es_confidence")
        try:
            component_risk = calculate_component_risk_contributions(
                returns[aligned_weights.index], attribution_weights,
                confidence=risk_confidence, annualization=252,
            )
            risk_metrics = st.columns(3)
            risk_metrics[0].metric("ANNUALIZED PORTFOLIO VOLATILITY", f"{component_risk['portfolio_annualized_volatility'] * 100:.2f}%")
            risk_metrics[1].metric(f"HISTORICAL ES {risk_confidence:.0%}", f"{component_risk['historical_expected_shortfall'] * 100:.2f}%")
            risk_metrics[2].metric("TAIL OBSERVATIONS", str(component_risk["tail_observations"]))
            st.dataframe(component_risk["attribution"], use_container_width=True, hide_index=True)
            st.caption("Euler volatility contributions reconcile to annualized portfolio volatility. Historical ES contributions are weighted average asset losses in the portfolio's worst-return tail; they reconcile to portfolio ES. Negative component values can offset portfolio risk.")
            st.download_button("EXPORT COMPONENT RISK ATTRIBUTION CSV",
                component_risk["attribution"].to_csv(index=False).encode("utf-8"),
                "ulil_component_risk_attribution.csv", "text/csv")
        except ValueError as exc:
            st.warning(f"Component risk attribution unavailable: {exc}")
        st.subheader("Portfolio scenario loss attribution")
        st.caption("Upload scenario shocks as simple asset returns (for example -0.15 = -15%). Asset loss contributions are additive and reconcile to total portfolio loss; these are user-defined shocks, not forecasts.")
        scenario_template = pd.DataFrame({
            "Scenario": ["Equity selloff", "Rates and credit shock"],
            **{symbol: [-0.15, -0.05] for symbol in aligned_weights.index},
        })
        st.download_button(
            "DOWNLOAD SCENARIO SHOCK TEMPLATE CSV",
            scenario_template.to_csv(index=False).encode("utf-8"),
            "ulil_portfolio_scenario_template.csv",
            "text/csv",
        )
        scenario_file = st.file_uploader(
            "Upload scenario shocks CSV", type=["csv"], key="ulil_portfolio_scenario_upload"
        )
        if scenario_file is not None:
            try:
                scenario_input = pd.read_csv(scenario_file)
                scenario_result = calculate_scenario_loss_attribution(
                    scenario_input, attribution_weights, portfolio_value
                )
                st.dataframe(scenario_result, use_container_width=True, hide_index=True)
                st.download_button(
                    "EXPORT SCENARIO LOSS ATTRIBUTION CSV",
                    scenario_result.to_csv(index=False).encode("utf-8"),
                    "ulil_portfolio_scenario_loss_attribution.csv",
                    "text/csv",
                )
            except (ValueError, TypeError, KeyError) as exc:
                st.error(f"Scenario attribution could not run: {exc}")
            except Exception as exc:
                st.error(f"Scenario file could not be processed: {type(exc).__name__}: {exc}")
        st.subheader("Historical portfolio performance")
        p1, p2, p3 = st.columns(3)
        p1.metric("PERIOD RETURN", f"{(portfolio_equity.iloc[-1] / portfolio_value - 1) * 100:.2f}%")
        p2.metric("REALIZED MAX DRAWDOWN", f"{portfolio_drawdown.min() * 100:.2f}%")
        p3.metric("LATEST 63D VOLATILITY", f"{rolling_volatility.dropna().iloc[-1] * 100:.2f}%" if rolling_volatility.notna().any() else "—")
        perf_tab, dd_tab, vol_tab = st.tabs(["Equity curve", "Drawdown", "Rolling volatility"])
        with perf_tab:
            curve = pd.DataFrame({"Portfolio value": portfolio_equity})
            if benchmark_equity is not None:
                curve["Benchmark value"] = benchmark_equity
            st.line_chart(curve, height=260)
        with dd_tab:
            st.area_chart(portfolio_drawdown.rename("Drawdown"), height=220)
        with vol_tab:
            st.line_chart(rolling_volatility.rename("63-day annualized volatility"), height=220)
        st.download_button(
            "EXPORT HISTORICAL PERFORMANCE CSV",
            performance.to_csv(index_label="Date").encode("utf-8"),
            "ulil_fincept_portfolio_performance.csv",
            "text/csv",
        )
    basic = portfolio.get("basic_statistics", {})
    names = basic.get("asset_names", [])
    if names:
        st.subheader("Annualized asset risk / return")
        stats = pd.DataFrame({"Symbol": names, "Expected return": np.asarray(basic.get("expected_returns", [])).astype(float), "Volatility": np.asarray(basic.get("volatilities", [])).astype(float)})
        st.dataframe(stats.style.format({"Expected return": "{:.2%}", "Volatility": "{:.2%}"}), use_container_width=True, hide_index=True)
        corr = np.asarray(basic.get("correlation_matrix", []), dtype=float)
        if corr.ndim == 2 and corr.size:
            st.subheader("Correlation matrix")
            st.dataframe(pd.DataFrame(corr, index=names, columns=names).style.format("{:.2f}"), use_container_width=True)
    frontier = portfolio.get("efficient_frontier")
    if isinstance(frontier, dict) and frontier.get("returns") is not None:
        f = pd.DataFrame({"Expected return": frontier.get("returns"), "Volatility": frontier.get("volatilities")})
        if not f.empty:
            st.subheader("Efficient frontier · native Fincept output")
            st.plotly_chart(px.scatter(f, x="Volatility", y="Expected return", title="Risk / return efficient frontier"), use_container_width=True)
    capm = portfolio.get("capm_analysis")
    if capm:
        st.subheader("CAPM / benchmark analysis")
        st.json(capm)
    st.subheader("Native risk analytics")
    left, right = st.columns(2)
    with left:
        st.write("**Basic risk metrics**")
        st.json({k: v for k, v in risk_basic.items() if k != "max_drawdown"})
        st.write("**Historical and parametric VaR / Expected Shortfall**")
        st.json(risk.get("var_analysis", {}))
    with right:
        st.write("**Stress testing**")
        st.json(risk.get("stress_testing", {}))
        st.write("**Risk contribution**")
        st.json(risk.get("risk_decomposition", {}))
        st.write("**Dollar risk estimates**")
        st.json(risk.get("dollar_metrics", {}))
    notes = portfolio.get("notes", []) + risk.get("notes", [])
    if notes:
        st.warning("Engine notes: " + " · ".join(str(x) for x in notes))
    result_bundle = {"portfolio_analysis": portfolio, "risk_analysis": risk, "inputs": {"symbols": symbols, "weights": weights, "period": period, "benchmark": benchmark}}
    st.download_button("EXPORT PORTFOLIO + RISK REPORT JSON", json.dumps(result_bundle, indent=2, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)).encode(), "ulil_fincept_portfolio_risk.json", "application/json")
    st.caption("VaR / ES are positive estimated one-day loss fractions; annualization uses 252 trading days. Historical estimates are not forecasts. Benchmark CAPM is shown only when benchmark observations align. Research and risk analysis only; no broker orders are sent.")

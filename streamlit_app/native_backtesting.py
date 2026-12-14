from __future__ import annotations

from datetime import date, timedelta
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
PROVIDER = ROOT / "fincept-qt" / "scripts" / "Analytics" / "backtesting" / "fincept" / "fincept_provider.py"


def split_backtest_window(start: date, end: date, train_fraction: float = 0.70):
    """Return chronological train and holdout windows; end is exclusive."""
    if not 0.50 <= float(train_fraction) <= 0.90:
        raise ValueError("Training fraction must be between 50% and 90%.")
    total_days = (end - start).days
    if total_days < 60:
        raise ValueError("Out-of-sample testing needs at least 60 calendar days.")
    split = start + timedelta(days=int(total_days * float(train_fraction)))
    if (split - start).days < 30 or (end - split).days < 30:
        raise ValueError("Training and holdout windows must each contain at least 30 calendar days.")
    return (start, split), (split, end)



def build_walk_forward_windows(
    start: date,
    end: date,
    train_days: int = 252,
    test_days: int = 63,
    step_days: int = 63,
    max_windows: int = 100,
):
    """Build rolling chronological train/test windows; all end dates are exclusive."""
    if not isinstance(start, date) or not isinstance(end, date):
        raise ValueError("Walk-forward boundaries must be dates.")
    if start >= end:
        raise ValueError("Walk-forward end must be later than start.")
    for name, value in (("train_days", train_days), ("test_days", test_days),
                        ("step_days", step_days), ("max_windows", max_windows)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
    if train_days < 30 or test_days < 5 or step_days < 1:
        raise ValueError("Training must be at least 30 days, test at least 5 days, and step at least 1 day.")
    if not 1 <= max_windows <= 100:
        raise ValueError("max_windows must be between 1 and 100.")
    if (end - start).days < train_days + test_days:
        raise ValueError("Date range is too short for one complete walk-forward window.")
    windows = []
    train_start = start
    while len(windows) < max_windows:
        train_end = train_start + timedelta(days=train_days)
        test_end = train_end + timedelta(days=test_days)
        if test_end > end:
            break
        windows.append((train_start, train_end, train_end, test_end))
        train_start += timedelta(days=step_days)
    if not windows:
        raise ValueError("No complete walk-forward windows could be generated.")
    return windows


def validate_backtest_request(payload: dict) -> None:
    """Reject malformed or unsafe backtest requests before invoking the native engine."""
    if not isinstance(payload, dict):
        raise ValueError("Backtest request must be an object.")
    symbols = payload.get("symbols")
    if not isinstance(symbols, list) or not 1 <= len(symbols) <= 20:
        raise ValueError("Backtest requires between 1 and 20 symbols.")
    normalized = []
    for symbol in symbols:
        if not isinstance(symbol, str):
            raise ValueError("Every backtest symbol must be text.")
        value = symbol.strip().upper()
        if not value or len(value) > 40 or any(ch.isspace() for ch in value):
            raise ValueError("Backtest symbols must be non-empty, at most 40 characters, and contain no spaces.")
        normalized.append(value)
    if len(set(normalized)) != len(normalized):
        raise ValueError("Backtest symbols must be unique.")
    try:
        start = date.fromisoformat(str(payload.get("startDate", "")))
        end = date.fromisoformat(str(payload.get("endDate", "")))
    except (TypeError, ValueError):
        raise ValueError("Backtest dates must use YYYY-MM-DD format.") from None
    if start >= end or (end - start).days > 365 * 50:
        raise ValueError("Backtest date range must be positive and no longer than 50 years.")
    interval = payload.get("interval")
    if not isinstance(interval, str) or interval not in {"1d", "1h", "30m", "15m", "5m", "1m"}:
        raise ValueError("Unsupported backtest data interval.")
    try:
        capital = float(payload.get("initialCapital"))
        commission = float(payload.get("commission"))
        slippage = float(payload.get("slippage"))
        risk_free = float(payload.get("riskFreeRate", 0))
        position_size = float(payload.get("positionSizeValue", 100))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Backtest capital, costs, rates and position size must be numeric.") from None
    values = (capital, commission, slippage, risk_free, position_size)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Backtest numeric inputs must all be finite.")
    if not 1000 <= capital <= 1e15:
        raise ValueError("Initial capital must be between 1,000 and 1 quadrillion.")
    if not 0 <= commission <= 0.05 or not 0 <= slippage <= 0.05:
        raise ValueError("Commission and slippage must each be between 0% and 5%.")
    if not -1 <= risk_free <= 1:
        raise ValueError("Risk-free rate must be between -100% and 100%.")
    if not 0 < position_size <= 100:
        raise ValueError("Position size must be greater than 0% and no more than 100%.")
    fill_timing = payload.get("fillTiming")
    if not isinstance(fill_timing, str) or fill_timing not in {"next_open", "next_close", "same_close"}:
        raise ValueError("Unsupported market order fill timing.")
    benchmark = payload.get("benchmarkSymbol")
    if not isinstance(benchmark, str) or not benchmark.strip() or len(benchmark.strip()) > 40 or any(ch.isspace() for ch in benchmark.strip()):
        raise ValueError("Benchmark symbol is invalid.")
    strategy = payload.get("strategy")
    if not isinstance(strategy, dict) or not isinstance(strategy.get("type"), str) or not strategy["type"].strip():
        raise ValueError("A registered strategy ID is required.")
    if not isinstance(strategy.get("params", {}), dict):
        raise ValueError("Strategy parameters must be an object.")



def validate_monte_carlo_request(payload: dict) -> None:
    """Validate Monte Carlo controls before invoking the native Fincept provider."""
    if not isinstance(payload, dict):
        raise ValueError("Monte Carlo request must be an object.")
    method = payload.get("mcMethod", "block_bootstrap")
    if not isinstance(method, str) or method not in {
        "trade_bootstrap", "trade_shuffle", "returns_bootstrap", "block_bootstrap"
    }:
        raise ValueError("Unsupported Monte Carlo resampling method.")
    for field, low, high in (("mcSimulations", 100, 20000), ("mcSeed", 0, 2147483647)):
        value = payload.get(field, 1000 if field == "mcSimulations" else 42)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be an integer.")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{field} must be an integer.") from None
        if not math.isfinite(numeric) or not numeric.is_integer() or not low <= numeric <= high:
            raise ValueError(f"{field} must be an integer between {low} and {high}.")
    for field, low, high in (("mcBlockSize", 1.0, 500.0), ("mcRuinLevel", 0.01, 0.99)):
        value = payload.get(field, 20.0 if field == "mcBlockSize" else 0.5)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be finite and between {low} and {high}.")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{field} must be finite and between {low} and {high}.") from None
        if not math.isfinite(numeric) or not low <= numeric <= high:
            raise ValueError(f"{field} must be finite and between {low} and {high}.")



def validate_optimization_request(payload: dict) -> None:
    """Validate native Fincept parameter-search controls before running optimization."""
    if not isinstance(payload, dict):
        raise ValueError("Optimization request must be an object.")
    method = payload.get("optimizeMethod", "grid")
    if not isinstance(method, str) or method not in {"grid", "random"}:
        raise ValueError("Optimization method must be grid or random.")
    objective = payload.get("optimizeObjective", "sharpe")
    allowed = {"sharpe", "sortino", "calmar", "return", "cagr", "max_drawdown",
               "omega", "profit_factor", "win_rate", "sqn"}
    if not isinstance(objective, str) or objective not in allowed:
        raise ValueError("Unsupported optimization objective.")
    ranges = payload.get("paramRanges")
    if not isinstance(ranges, dict) or not ranges or len(ranges) > 30:
        raise ValueError("Optimization requires 1 to 30 parameter ranges.")
    for name, spec in ranges.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 80 or not isinstance(spec, dict):
            raise ValueError("Each optimization parameter must have a named range object.")
        try:
            low, high, step = (float(spec.get(k)) for k in ("min", "max", "step"))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Range for {name} must include numeric min, max and step.") from None
        if not all(math.isfinite(v) for v in (low, high, step)) or high < low or step <= 0:
            raise ValueError(f"Range for {name} must be finite, ordered and use a positive step.")
        if (high - low) / step > 10000:
            raise ValueError(f"Range for {name} contains too many values.")
    for field, default, low, high in (("maxIterations", 100, 1, 5000), ("seed", 7, 0, 2147483647)):
        value = payload.get(field, default)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be an integer.")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{field} must be an integer.") from None
        if not math.isfinite(number) or not number.is_integer() or not low <= number <= high:
            raise ValueError(f"{field} must be an integer between {low} and {high}.")
    holdout = payload.get("holdoutFraction", 0.0)
    if isinstance(holdout, bool):
        raise ValueError("Holdout fraction must be between 0 and 0.5.")
    try:
        holdout = float(holdout)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Holdout fraction must be between 0 and 0.5.") from None
    if not math.isfinite(holdout) or not 0 <= holdout <= 0.5:
        raise ValueError("Holdout fraction must be between 0 and 0.5.")



def validate_native_walk_forward_request(payload: dict) -> None:
    """Validate native optimizer walk-forward fold controls."""
    validate_optimization_request(payload)
    for field, default, low, high in (
        ("wfSplits", 5, 2, 20), ("purgeBars", 0, 0, 10000), ("embargoBars", 0, 0, 10000)
    ):
        value = payload.get(field, default)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be an integer.")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{field} must be an integer.") from None
        if not math.isfinite(number) or not number.is_integer() or not low <= number <= high:
            raise ValueError(f"{field} must be an integer between {low} and {high}.")
    ratio = payload.get("wfTrainRatio", 0.7)
    if isinstance(ratio, bool):
        raise ValueError("Walk-forward training ratio must be between 0.5 and 0.9.")
    try:
        ratio = float(ratio)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Walk-forward training ratio must be between 0.5 and 0.9.") from None
    if not math.isfinite(ratio) or not 0.5 <= ratio <= 0.9:
        raise ValueError("Walk-forward training ratio must be between 0.5 and 0.9.")
    mode = payload.get("wfMode", "rolling")
    if not isinstance(mode, str) or mode not in {"rolling", "anchored"}:
        raise ValueError("Walk-forward mode must be rolling or anchored.")



def summarize_walk_forward_windows(rows: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Summarize observed out-of-sample consistency across chronological windows."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Walk-forward summary requires at least one result window.")
    metrics = {
        "Test return": "test_return",
        "Test CAGR": "test_cagr",
        "Test Sharpe": "test_sharpe",
        "Test max drawdown": "test_max_drawdown",
    }
    frame = pd.DataFrame(rows).copy()
    if "Window" not in frame or frame["Window"].isna().any():
        raise ValueError("Every walk-forward row must include a window identifier.")
    if frame["Window"].duplicated().any():
        raise ValueError("Walk-forward window identifiers must be unique.")
    output = []
    for source, label in metrics.items():
        if source not in frame:
            values = pd.Series(dtype=float)
        else:
            values = pd.to_numeric(frame[source], errors="coerce")
            raw_present = frame[source].notna()
            if raw_present.any() and values[raw_present].isna().any():
                raise ValueError(f"{source} contains non-numeric values.")
            finite = values.dropna().to_numpy(dtype=float)
            if not all(math.isfinite(float(value)) for value in finite):
                raise ValueError(f"{source} contains non-finite values.")
            values = values.dropna()
        if values.empty:
            stats = {"Observations": 0, "Mean": None, "Median": None,
                     "Std. dev.": None, "Best": None, "Worst": None}
        else:
            stats = {
                "Observations": int(len(values)),
                "Mean": float(values.mean()),
                "Median": float(values.median()),
                "Std. dev.": float(values.std(ddof=0)),
                "Best": float(values.max()),
                "Worst": float(values.min()),
            }
        output.append({"Metric": label, **stats})
    returns = pd.to_numeric(frame.get("Test return", pd.Series(dtype=float)), errors="coerce").dropna()
    sharpe_values = pd.to_numeric(frame.get("Test Sharpe", pd.Series(dtype=float)), errors="coerce").dropna()
    drawdowns = pd.to_numeric(frame.get("Test max drawdown", pd.Series(dtype=float)), errors="coerce").dropna()
    median_return = float(returns.median()) if len(returns) else None
    lower_quartile_mean = (
        float(returns.nsmallest(max(1, int(math.ceil(len(returns) * 0.25)))).mean())
        if len(returns) else None
    )
    return_iqr = float(returns.quantile(0.75) - returns.quantile(0.25)) if len(returns) else None
    median_abs_deviation = (
        float((returns - median_return).abs().median()) if len(returns) else None
    )
    summary = {
        "windows": int(len(frame)),
        "return_observations": int(len(returns)),
        "positive_return_windows": int((returns > 0).sum()),
        "negative_return_windows": int((returns < 0).sum()),
        "flat_return_windows": int((returns == 0).sum()),
        "positive_window_rate": float((returns > 0).mean()) if len(returns) else None,
        "median_test_return": median_return,
        "worst_test_return": float(returns.min()) if len(returns) else None,
        "best_test_return": float(returns.max()) if len(returns) else None,
        "worst_quartile_mean_return": lower_quartile_mean,
        "test_return_iqr": return_iqr,
        "test_return_median_abs_deviation": median_abs_deviation,
        "positive_sharpe_windows": int((sharpe_values > 0).sum()),
        "positive_sharpe_window_rate": float((sharpe_values > 0).mean()) if len(sharpe_values) else None,
        "median_test_sharpe": float(sharpe_values.median()) if len(sharpe_values) else None,
        "worst_test_drawdown": float(drawdowns.min()) if len(drawdowns) else None,
        "median_test_drawdown": float(drawdowns.median()) if len(drawdowns) else None,
    }
    numeric_summary = [value for value in summary.values()
                       if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if not all(math.isfinite(float(value)) for value in numeric_summary):
        raise ValueError("Walk-forward consistency diagnostics contain non-finite values.")
    return pd.DataFrame(output), summary

def _native_backtest_call(command: str, payload: dict, timeout: int = 600):
    if command in {"run_backtest", "monte_carlo", "optimize"}:
        validate_backtest_request(payload)
    if command == "optimize":
        validate_optimization_request(payload)
    if command == "walk_forward":
        validate_backtest_request(payload)
        validate_native_walk_forward_request(payload)
    if command == "monte_carlo":
        validate_monte_carlo_request(payload)
    if not PROVIDER.is_file():
        raise FileNotFoundError("Native Fincept backtesting provider is missing from the repository.")
    env = os.environ.copy()
    env.setdefault("FINCEPT_BT_PROGRESS", "0")
    completed = subprocess.run(
        [sys.executable, str(PROVIDER), command, "--stdin"],
        input=json.dumps(payload, allow_nan=False),
        text=True,
        capture_output=True,
        cwd=str(PROVIDER.parent),
        env=env,
        timeout=timeout,
        check=False,
    )
    stdout = completed.stdout.strip()
    if not stdout:
        raise RuntimeError(f"Backtesting engine returned no JSON. {completed.stderr[-4000:]}")
    try:
        result = json.loads(stdout)
    except Exception as exc:
        raise RuntimeError(f"Backtesting engine returned invalid JSON: {exc}. Output: {stdout[:4000]}")
    if completed.returncode != 0 or not result.get("success", False):
        raise RuntimeError(str(result.get("error") or result.get("message") or completed.stderr[-5000:] or "Backtest failed"))
    return result, completed.stderr


@st.cache_data(ttl=3600, show_spinner=False)
def _native_strategy_catalog():
    result, _ = _native_backtest_call("get_strategies", {})
    data = result.get("data", result)
    catalog = data.get("strategies", data) if isinstance(data, dict) else {}
    rows = []
    if isinstance(catalog, dict):
        for category, strategies in catalog.items():
            if isinstance(strategies, list):
                for item in strategies:
                    if isinstance(item, dict):
                        row = dict(item)
                        row.setdefault("category", category)
                        rows.append(row)
    elif isinstance(catalog, list):
        rows = [x for x in catalog if isinstance(x, dict)]
    return rows


def native_backtesting_page():
    st.title("NATIVE FINCEPT STRATEGY BACKTESTING")
    st.caption("Native Fincept strategy engine plus warehouse-backed portfolio allocation research. All simulations are historical and do not send broker orders.")
    with st.expander("HISTORICAL WAREHOUSE PORTFOLIO BACKTEST", expanded=False):
        st.caption("Backtest a multi-asset equal-weight allocation directly from archived OHLCV. This is a portfolio allocation simulation, distinct from the native Fincept signal-strategy engine below.")
        try:
            from market_data_warehouse import store_inventory
            from monte_carlo_portfolio import build_monte_carlo_returns_from_warehouse
            inventory, _ = store_inventory()
            available = sorted(inventory.loc[inventory["interval"].isin(["1d", "1wk", "1mo"]), "symbol"].astype(str).str.upper().unique())
            if not available:
                st.info("Warehouse belum memiliki data OHLCV. Arsipkan data melalui Market Data Hub terlebih dahulu.")
            else:
                wh1, wh2 = st.columns([2, 1])
                with wh1:
                    wh_symbols = st.multiselect("Portfolio instruments", available, default=available[:min(3, len(available))], max_selections=40, key="native_bt_wh_symbols")
                with wh2:
                    wh_interval = st.selectbox("Warehouse interval", ["1d", "1wk", "1mo"], key="native_bt_wh_interval")
                whd1, whd2 = st.columns(2)
                with whd1:
                    wh_start = st.date_input("Warehouse start date", value=date.today() - timedelta(days=365 * 3), key="native_bt_wh_start")
                with whd2:
                    wh_end = st.date_input("Warehouse end date (inclusive)", value=date.today() - timedelta(days=1), key="native_bt_wh_end")
                wh_rebalance = st.selectbox("Rebalancing", ["never", "monthly", "quarterly", "daily"], index=1, key="native_bt_wh_rebalance")
                wh_cost = float(st.number_input("Transaction cost (bps)", min_value=0.0, max_value=500.0, value=10.0, step=1.0, key="native_bt_wh_cost"))
                wh_capital = float(st.number_input("Initial portfolio capital", min_value=1000.0, value=100000.0, step=10000.0, key="native_bt_wh_capital"))
                if st.button("LOAD WAREHOUSE PORTFOLIO DATA", type="primary", key="native_bt_wh_load"):
                    try:
                        if not wh_symbols:
                            raise ValueError("Select at least one instrument.")
                        if wh_start >= wh_end:
                            raise ValueError("Start date must be earlier than end date.")
                        wh_returns = build_monte_carlo_returns_from_warehouse(
                            wh_symbols, interval=wh_interval, start=wh_start.isoformat(),
                            end=wh_end.isoformat(), min_observations=60,
                        )
                        wh_returns = wh_returns.rename_axis("Date").reset_index()
                        wh_weights = {symbol: 1.0 / len(wh_symbols) for symbol in wh_symbols}
                        st.session_state["native_bt_wh_data"] = wh_returns
                        st.session_state["native_bt_wh_weights"] = wh_weights
                        st.session_state["native_bt_wh_config"] = (tuple(wh_symbols), wh_interval, wh_start, wh_end)
                    except Exception as exc:
                        st.error(f"Warehouse data load failed: {exc}")
                wh_config = (tuple(wh_symbols), wh_interval, wh_start, wh_end)
                wh_data = st.session_state.get("native_bt_wh_data")
                if wh_data is not None and st.session_state.get("native_bt_wh_config") == wh_config:
                    st.caption(f"Loaded {len(wh_data)} synchronized return observations · equal-weight baseline · no forward-fill.")
                    if st.button("RUN WAREHOUSE PORTFOLIO BACKTEST", type="primary", key="native_bt_wh_run"):
                        try:
                            from portfolio_optimizer_bridge import simulate_optimizer_allocation
                            result = simulate_optimizer_allocation(
                                wh_data, st.session_state["native_bt_wh_weights"], wh_capital,
                                wh_rebalance, wh_cost,
                            )
                            st.session_state["native_bt_wh_result"] = result
                            st.session_state["native_bt_wh_run_config"] = (wh_config, wh_rebalance, wh_cost, wh_capital)
                        except Exception as exc:
                            st.error(f"Warehouse portfolio backtest failed: {exc}")
                    result = st.session_state.get("native_bt_wh_result")
                    expected = (wh_config, wh_rebalance, wh_cost, wh_capital)
                    if result is not None and st.session_state.get("native_bt_wh_run_config") == expected:
                        from portfolio_optimizer_bridge import calculate_backtest_performance_metrics
                        periods = {"1d": 252, "1wk": 52, "1mo": 12}[wh_interval]
                        wh_rf = float(st.number_input("Annual risk-free rate (%)", value=0.0, step=0.25, key="native_bt_wh_rf")) / 100.0
                        metrics = calculate_backtest_performance_metrics(result, wh_capital, periods, wh_rf)
                        k1, k2, k3, k4 = st.columns(4)
                        k1.metric("TOTAL RETURN", f'{metrics["total_return"]:.2%}')
                        k2.metric("CAGR", f'{metrics["cagr"]:.2%}')
                        k3.metric("ANNUALIZED VOLATILITY", f'{metrics["annualized_volatility"]:.2%}')
                        k4.metric("MAX DRAWDOWN", f'{metrics["max_drawdown"]:.2%}')
                        k5, k6, k7, k8 = st.columns(4)
                        k5.metric("SHARPE", f'{metrics["sharpe"]:.2f}' if math.isfinite(metrics["sharpe"]) else "N/A")
                        k6.metric("SORTINO", f'{metrics["sortino"]:.2f}' if math.isfinite(metrics["sortino"]) else "N/A")
                        k7.metric("CALMAR", f'{metrics["calmar"]:.2f}' if math.isfinite(metrics["calmar"]) else "N/A")
                        k8.metric("OMEGA", f'{metrics["omega"]:.2f}' if math.isfinite(metrics["omega"]) else "N/A")
                        st.dataframe(pd.DataFrame([metrics]).T.rename(columns={0: "Value"}), use_container_width=True)
                        st.line_chart(result.set_index("Date")["NAV"])
                        st.dataframe(result, use_container_width=True, hide_index=True)
                        st.download_button("EXPORT WAREHOUSE BACKTEST CSV", result.to_csv(index=False).encode(), "ulil_warehouse_portfolio_backtest.csv", "text/csv")
        except Exception as exc:
            st.error(f"Warehouse portfolio backtest is unavailable: {exc}")
    optimizer_returns = st.session_state.get("ulil_optimizer_source_returns")
    st.caption("Runs the repository's original Fincept QCAlgorithm-compatible backtesting engine and registered strategies. Historical simulation only; no broker orders are sent.")
    optimizer_returns = st.session_state.get("ulil_optimizer_source_returns")
    optimizer_weights = st.session_state.get("ulil_optimizer_handoff_weights")
    if optimizer_returns is not None and optimizer_weights is not None:
        with st.expander("OPTIMIZER PORTFOLIO BACKTEST — run optimized allocation on historical returns", expanded=True):
            strategy_label = st.session_state.get("ulil_optimizer_handoff_strategy", "Optimizer allocation")
            st.info(f"Allocation source: {strategy_label} · {len(optimizer_weights)} assets · {len(optimizer_returns)} observations")
            st.dataframe(pd.DataFrame({"Symbol": list(optimizer_weights), "Target Weight": list(optimizer_weights.values())}), use_container_width=True, hide_index=True)
            rb1, rb2, rb3 = st.columns(3)
            with rb1:
                portfolio_capital = float(st.number_input("Portfolio initial capital", min_value=1000.0, value=100000.0, step=10000.0, key="ulil_optimizer_bt_capital"))
            with rb2:
                portfolio_rebalance = st.selectbox("Rebalancing policy", ["never", "monthly", "quarterly", "daily"], index=1, format_func=lambda x: {"never":"Buy & hold / no rebalance","monthly":"Monthly","quarterly":"Quarterly","daily":"Every observation"}[x], key="ulil_optimizer_bt_rebalance")
            with rb3:
                portfolio_cost_bps = float(st.number_input("Transaction cost (bps)", min_value=0.0, max_value=500.0, value=10.0, step=1.0, key="ulil_optimizer_bt_cost"))
            st.caption("Simulation menggunakan return aset historis yang sama dari optimizer, bobot target, drift bobot antar-rebalance, dan biaya transaksi berdasarkan turnover. Ini backtest alokasi portofolio; bukan backtest strategi sinyal/stock-picking native.")
            if st.button("RUN OPTIMIZER PORTFOLIO BACKTEST", type="primary", key="ulil_optimizer_bt_run"):
                try:
                    from portfolio_optimizer_bridge import simulate_optimizer_allocation
                    bt_result = simulate_optimizer_allocation(optimizer_returns, optimizer_weights, portfolio_capital, portfolio_rebalance, portfolio_cost_bps)
                    st.session_state["ulil_optimizer_backtest_result"] = bt_result
                    st.session_state["ulil_optimizer_backtest_config"] = {"strategy": strategy_label, "rebalance": portfolio_rebalance, "capital": portfolio_capital, "cost_bps": portfolio_cost_bps}
                except Exception as exc:
                    st.error(f"Portfolio backtest failed: {exc}")
            bt_result = st.session_state.get("ulil_optimizer_backtest_result")
            config = st.session_state.get("ulil_optimizer_backtest_config", {})
            current_config = {"strategy": strategy_label, "rebalance": portfolio_rebalance, "capital": portfolio_capital, "cost_bps": portfolio_cost_bps}
            if bt_result is not None and config != current_config:
                st.info("Konfigurasi optimizer atau biaya berubah sejak simulasi terakhir. Jalankan ulang backtest agar hasil sesuai input terkini.")
                bt_result = None
            if bt_result is not None:
                from portfolio_optimizer_bridge import calculate_backtest_performance_metrics
                periods = st.selectbox("Annualization periods", [252, 52, 12, 365], index=0, key="ulil_optimizer_bt_periods")
                risk_free = float(st.number_input("Annual risk-free rate (%)", value=0.0, step=0.25, key="ulil_optimizer_bt_rf")) / 100.0
                metrics = calculate_backtest_performance_metrics(bt_result, float(config.get("capital", portfolio_capital)), int(periods), risk_free)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("TOTAL RETURN", f'{metrics["total_return"]:.2%}')
                m2.metric("ANNUALIZED VOLATILITY", f'{metrics["annualized_volatility"]:.2%}')
                m3.metric("MAX DRAWDOWN", f'{metrics["max_drawdown"]:.2%}')
                m4.metric("SHARPE RATIO", f'{metrics["sharpe"]:.2f}' if math.isfinite(metrics["sharpe"]) else "N/A")
                n1, n2, n3, n4 = st.columns(4)
                n1.metric("SORTINO", f'{metrics["sortino"]:.2f}' if math.isfinite(metrics["sortino"]) else "N/A")
                n2.metric("CALMAR", f'{metrics["calmar"]:.2f}' if math.isfinite(metrics["calmar"]) else "N/A")
                n3.metric("OMEGA", f'{metrics["omega"]:.2f}' if math.isfinite(metrics["omega"]) else "N/A")
                n4.metric("ULCER INDEX", f'{metrics["ulcer_index_pct"]:.2f}%')
                st.dataframe(pd.DataFrame([metrics]).T.rename(columns={0: "Value"}), use_container_width=True)
                st.line_chart(bt_result.set_index("Date")["NAV"])
                st.dataframe(bt_result, use_container_width=True, hide_index=True)
                st.download_button("EXPORT OPTIMIZER PORTFOLIO BACKTEST CSV", bt_result.to_csv(index=False).encode(), "ulil_optimizer_portfolio_backtest.csv", "text/csv")
    try:
        strategies = _native_strategy_catalog()
    except Exception as exc:
        st.error(f"Native strategy catalog could not be loaded: {exc}")
        st.info("The native engine may require additional Python packages not included in the lightweight web environment.")
        return
    if not strategies:
        st.warning("No strategy catalog entries were returned by the native engine.")
        return
    runnable = [x for x in strategies if x.get("runnable", x.get("supported", False))]
    categories = sorted({str(x.get("category") or "Other") for x in runnable})
    a, b, c = st.columns([1, 1, 1])
    with a:
        category = st.selectbox("Strategy category", ["All"] + categories, key="native_bt_category")
    with b:
        show_unsupported = st.checkbox("Show unsupported strategies", value=False, key="native_bt_unsupported")
    with c:
        st.metric("STRATEGIES IN CATALOG", len(strategies), f"{len(runnable)} marked runnable")
    universe = strategies if show_unsupported else runnable
    if category != "All":
        universe = [x for x in universe if str(x.get("category") or "Other") == category]
    labels = {}
    for item in universe:
        sid = str(item.get("id") or "")
        name = str(item.get("name") or sid)
        if sid:
            labels[f"{name} · {sid}"] = item
    if not labels:
        st.info("No strategies match the selected filter.")
        return
    chosen_label = st.selectbox("Fincept strategy", list(labels), key="native_bt_strategy")
    strategy = labels[chosen_label]
    st.write(strategy.get("description") or "Native registered strategy.")
    if not strategy.get("runnable", strategy.get("supported", False)):
        st.warning(str(strategy.get("reason") or "This strategy is not marked runnable in the current environment."))
        return
    params_spec = strategy.get("params") or []
    with st.form("native_fincept_backtest_form"):
        st.subheader("Backtest configuration")
        x, y, z = st.columns(3)
        with x:
            symbols_raw = st.text_input("Symbols (comma-separated)", "SPY", key="native_bt_symbols")
            start = st.date_input("Start date", value=date.today() - timedelta(days=365 * 3), key="native_bt_start")
        with y:
            initial_capital = float(st.number_input("Initial capital", min_value=1000.0, value=100000.0, step=10000.0, key="native_bt_capital"))
            end = st.date_input("End date (exclusive)", value=date.today() - timedelta(days=1), key="native_bt_end")
        with z:
            benchmark = st.text_input("Benchmark symbol", "SPY", key="native_bt_benchmark").strip().upper()
            fill_timing = st.selectbox("Market order fill timing", ["next_open", "next_close", "same_close"], key="native_bt_fill")
        c1, c2, c3 = st.columns(3)
        with c1:
            commission = float(st.number_input("Commission (% of notional)", min_value=0.0, max_value=5.0, value=0.10, step=0.01, key="native_bt_commission")) / 100
        with c2:
            slippage = float(st.number_input("Slippage (%)", min_value=0.0, max_value=5.0, value=0.05, step=0.01, key="native_bt_slippage")) / 100
        with c3:
            risk_free = float(st.number_input("Risk-free rate (%)", value=0.0, step=0.25, key="native_bt_rf")) / 100
        st.subheader("Validation design")
        use_holdout = st.checkbox(
            "Run chronological out-of-sample holdout after training window",
            value=False, key="native_bt_holdout"
        )
        train_fraction = st.slider(
            "Training window (%)", min_value=50, max_value=90, value=70, step=5,
            disabled=not use_holdout, key="native_bt_train_fraction"
        ) / 100.0
        st.caption("When enabled, the selected strategy and parameters are frozen: the engine runs the earlier training window, then a separate later holdout window. This is a chronological split, not parameter fitting or walk-forward optimization.")
        use_walk_forward = st.checkbox(
            "Run rolling walk-forward validation (multiple chronological test windows)",
            value=False, key="native_bt_walk_forward"
        )
        wf_train_days, wf_test_days, wf_step_days = 252, 63, 63
        if use_walk_forward:
            wf1, wf2, wf3 = st.columns(3)
            with wf1:
                wf_train_days = int(st.number_input("Rolling training days", min_value=30, max_value=1825, value=252, step=21))
            with wf2:
                wf_test_days = int(st.number_input("Each test window (days)", min_value=5, max_value=365, value=63, step=7))
            with wf3:
                wf_step_days = int(st.number_input("Advance each window (days)", min_value=1, max_value=365, value=63, step=7))
            st.caption("Each test window is evaluated by the native engine using the same frozen strategy configuration. Training windows roll forward; this is not automatic parameter optimization.")

        numeric_param_specs = [
            spec for spec in params_spec
            if spec.get("type") in {"int", "float"} and spec.get("id")
        ]
        run_optimization = st.checkbox(
            "Optimize strategy parameters with native Fincept engine (DSR + PBO)",
            value=False, disabled=not numeric_param_specs, key="native_bt_optimize_enabled",
        )
        run_native_walk_forward = st.checkbox(
            "Run native Fincept walk-forward parameter re-optimization",
            value=False, disabled=not numeric_param_specs, key="native_bt_native_wf_enabled",
        )
        optimization_method, optimization_objective = "grid", "sharpe"
        optimization_iterations, optimization_seed, optimization_holdout = 100, 7, 0.20
        if run_optimization or run_native_walk_forward:
            st.caption("The original Fincept optimizer evaluates the registered strategy for each parameter combination, then calculates Deflated Sharpe Ratio and CSCV Probability of Backtest Overfitting.")
            o1, o2, o3 = st.columns(3)
            with o1:
                optimization_method = st.selectbox("Search method", ["grid", "random"], key="native_bt_opt_method")
                optimization_objective = st.selectbox(
                    "Optimization objective",
                    ["sharpe", "sortino", "calmar", "return", "cagr", "max_drawdown",
                     "omega", "profit_factor", "win_rate", "sqn"],
                    key="native_bt_opt_objective",
                )
            with o2:
                optimization_iterations = int(st.number_input(
                    "Maximum combinations", min_value=1, max_value=5000, value=100, step=25,
                    key="native_bt_opt_iterations",
                ))
                optimization_seed = int(st.number_input(
                    "Search seed", min_value=0, max_value=2147483647, value=7,
                    key="native_bt_opt_seed",
                ))
            with o3:
                optimization_holdout = float(st.slider(
                    "Untouched holdout fraction (%)", min_value=0, max_value=50, value=20, step=5,
                    key="native_bt_opt_holdout",
                )) / 100.0
            st.markdown("**Parameter search ranges**")
            optimization_ranges = {}
            for index, spec in enumerate(numeric_param_specs):
                pid = str(spec.get("id"))
                label = str(spec.get("label") or spec.get("name") or pid)
                is_int = spec.get("type") == "int"
                current = float(spec.get("default") if spec.get("default") is not None else spec.get("min", 1))
                low_default = float(spec.get("min", max(0.0, current * 0.5)))
                high_default = float(spec.get("max", max(low_default + 1.0, current * 1.5)))
                if high_default <= low_default:
                    high_default = low_default + (1 if is_int else 0.01)
                step_default = float(spec.get("step", 1 if is_int else max(0.01, (high_default-low_default)/10)))
                st.caption(f"{label} · {pid}")
                ra, rb, rc = st.columns(3)
                with ra:
                    low = st.number_input(
                        f"{label} minimum", value=low_default, key=f"native_bt_opt_{index}_min"
                    )
                with rb:
                    high = st.number_input(
                        f"{label} maximum", value=high_default, key=f"native_bt_opt_{index}_max"
                    )
                with rc:
                    step = st.number_input(
                        f"{label} step", min_value=0.000001, value=max(0.000001, step_default),
                        format="%.6f", key=f"native_bt_opt_{index}_step"
                    )
                if is_int:
                    low, high, step = int(round(low)), int(round(high)), int(round(step))
                optimization_ranges[pid] = {"min": low, "max": high, "step": step}
            if run_native_walk_forward:
                st.markdown("**Native walk-forward fold design**")
                wfa, wfb, wfc = st.columns(3)
                with wfa:
                    native_wf_splits = int(st.number_input(
                        "Walk-forward folds", min_value=2, max_value=20, value=5,
                        key="native_bt_native_wf_splits",
                    ))
                    native_wf_mode = st.selectbox(
                        "Training window mode", ["rolling", "anchored"],
                        key="native_bt_native_wf_mode",
                    )
                with wfb:
                    native_wf_train_ratio = float(st.slider(
                        "Training share per fold (%)", min_value=50, max_value=90, value=70, step=5,
                        key="native_bt_native_wf_ratio",
                    )) / 100.0
                    native_wf_purge = int(st.number_input(
                        "Purge bars", min_value=0, max_value=10000, value=0,
                        key="native_bt_native_wf_purge",
                    ))
                with wfc:
                    native_wf_embargo = int(st.number_input(
                        "Embargo bars", min_value=0, max_value=10000, value=0,
                        key="native_bt_native_wf_embargo",
                    ))
                    st.caption("Each fold selects parameters on its training slice, then evaluates the winner on the later test slice.")
            else:
                native_wf_splits, native_wf_mode = 5, "rolling"
                native_wf_train_ratio, native_wf_purge, native_wf_embargo = 0.7, 0, 0
        else:
            optimization_ranges = {}
            native_wf_splits, native_wf_mode = 5, "rolling"
            native_wf_train_ratio, native_wf_purge, native_wf_embargo = 0.7, 0, 0

        st.subheader("Monte Carlo robustness")
        run_monte_carlo = st.checkbox("Run Monte Carlo after the backtest", value=False, disabled=(run_optimization or run_native_walk_forward), key="native_bt_mc_enabled")
        mc_method = "block_bootstrap"
        mc_simulations, mc_seed, mc_block_size, mc_ruin_level = 2000, 42, 20.0, 0.5
        if run_monte_carlo:
            mc1, mc2 = st.columns(2)
            with mc1:
                mc_method = st.selectbox(
                    "Resampling method",
                    ["block_bootstrap", "returns_bootstrap", "trade_bootstrap", "trade_shuffle"],
                    format_func=lambda x: {
                        "block_bootstrap": "Stationary block bootstrap (recommended)",
                        "returns_bootstrap": "Independent daily-return bootstrap",
                        "trade_bootstrap": "Trade bootstrap (minimum 3 trades)",
                        "trade_shuffle": "Trade shuffle (drawdown path only)",
                    }[x],
                    key="native_bt_mc_method",
                )
                mc_simulations = int(st.number_input(
                    "Simulation paths", min_value=100, max_value=20000, value=2000, step=100,
                    key="native_bt_mc_sims",
                ))
            with mc2:
                mc_seed = int(st.number_input(
                    "Reproducible random seed", min_value=0, max_value=2147483647, value=42,
                    key="native_bt_mc_seed",
                ))
                mc_block_size = float(st.number_input(
                    "Mean block length (bars)", min_value=1.0, max_value=500.0, value=20.0, step=1.0,
                    disabled=mc_method != "block_bootstrap", key="native_bt_mc_block",
                ))
                mc_ruin_level = float(st.slider(
                    "Ruin threshold (% of initial capital)", min_value=1, max_value=99, value=50,
                    key="native_bt_mc_ruin",
                )) / 100.0
            st.caption("Monte Carlo reruns the native backtest before resampling. Block bootstrap preserves short-range return clustering; results are scenario distributions, not forecasts.")

        st.subheader("Strategy parameters")
        params = {}
        required_params = []
        for i, spec in enumerate(params_spec):
            pid = str(spec.get("id") or spec.get("name") or f"param_{i}")
            label = str(spec.get("label") or spec.get("name") or pid)
            kind = spec.get("type")
            default = spec.get("default")
            if default is None and not spec.get("choices"):
                required_params.append((pid, label))
            if kind == "bool":
                params[pid] = st.checkbox(label, value=bool(default), key=f"native_bt_param_{i}")
            elif kind == "int":
                lo = int(spec.get("min", 0))
                hi = int(spec.get("max", max(lo + 1, int(default or 1) * 10)))
                val = int(default if default is not None else lo)
                val = min(max(val, lo), hi)
                params[pid] = int(st.number_input(label, min_value=lo, max_value=hi, value=val, step=max(1, int(spec.get("step", 1))), key=f"native_bt_param_{i}"))
            elif kind == "float":
                lo = float(spec.get("min", 0.0))
                hi = float(spec.get("max", max(lo + 0.01, float(default or 1.0) * 10)))
                val = float(default if default is not None else lo)
                val = min(max(val, lo), hi)
                params[pid] = float(st.number_input(label, min_value=lo, max_value=hi, value=val, step=float(spec.get("step", 0.01)), key=f"native_bt_param_{i}"))
            else:
                choices = spec.get("choices") or []
                if choices:
                    opts = list(choices)
                    index = opts.index(default) if default in opts else 0
                    params[pid] = st.selectbox(label, opts, index=index, key=f"native_bt_param_{i}")
                else:
                    params[pid] = st.text_input(label, value=str(default or ""), key=f"native_bt_param_{i}")
        submitted = st.form_submit_button("RUN NATIVE FINCEPT BACKTEST", type="primary", use_container_width=True)
    if submitted:
        symbols = list(dict.fromkeys(x.strip().upper() for x in symbols_raw.split(",") if x.strip()))[:20]
        if not symbols:
            st.error("Enter at least one symbol.")
            return
        missing_params = [label for pid, label in required_params if params.get(pid) in (None, "")]
        if missing_params:
            st.error("Required strategy parameters are missing: " + ", ".join(missing_params))
            return
        if start >= end:
            st.error("Start date must be earlier than end date.")
            return
        payload = {
            "symbols": symbols,
            "startDate": start.isoformat(),
            "endDate": end.isoformat(),
            "interval": "1d",
            "initialCapital": initial_capital,
            "commission": commission,
            "slippage": slippage,
            "positionSizing": "percent",
            "positionSizeValue": 100,
            "allowShort": False,
            "benchmarkSymbol": benchmark or symbols[0],
            "riskFreeRate": risk_free,
            "fillTiming": fill_timing,
            "strategy": {
                "type": strategy.get("id"),
                "name": strategy.get("name") or strategy.get("id"),
                "params": params,
            },
        }
        if run_optimization or run_native_walk_forward:
            payload.update({
                "paramRanges": optimization_ranges,
                "optimizeMethod": optimization_method,
                "optimizeObjective": optimization_objective,
                "maxIterations": optimization_iterations,
                "seed": optimization_seed,
                "holdoutFraction": optimization_holdout if run_optimization else 0.0,
            })
        if run_native_walk_forward:
            payload.update({
                "maxIterations": min(optimization_iterations, 2000),
                "wfSplits": native_wf_splits,
                "wfTrainRatio": native_wf_train_ratio,
                "wfMode": native_wf_mode,
                "purgeBars": native_wf_purge,
                "embargoBars": native_wf_embargo,
            })
        if run_monte_carlo:
            payload.update({
                "mcMethod": mc_method,
                "mcSimulations": mc_simulations,
                "mcSeed": mc_seed,
                "mcBlockSize": mc_block_size,
                "mcRuinLevel": mc_ruin_level,
            })
        if (run_optimization or run_native_walk_forward) and (use_holdout or use_walk_forward):
            st.error("Native parameter optimization/walk-forward has its own validation design. Turn off the frozen-parameter validation options.")
            return
        if use_holdout and use_walk_forward:
            st.error("Choose either a single holdout or rolling walk-forward validation, not both.")
            return
        try:
            with st.spinner("Running original Fincept backtesting engine. This may take several minutes…"):
                holdout_data = None
                walk_forward_data = None
                diagnostics = ""
                if run_optimization:
                    result, diagnostics = _native_backtest_call("optimize", payload, timeout=2700)
                elif run_native_walk_forward:
                    result, diagnostics = _native_backtest_call("walk_forward", payload, timeout=2700)
                elif use_walk_forward:
                    windows = build_walk_forward_windows(
                        start, end, wf_train_days, wf_test_days, wf_step_days
                    )
                    walk_rows = []
                    walk_results = []
                    diagnostic_parts = []
                    for index, (train_start, train_end, test_start, test_end) in enumerate(windows, start=1):
                        train_payload = dict(payload)
                        train_payload["startDate"] = train_start.isoformat()
                        train_payload["endDate"] = train_end.isoformat()
                        train_result, train_diagnostics = _native_backtest_call(
                            "run_backtest", train_payload, timeout=600
                        )
                        wf_payload = dict(payload)
                        wf_payload["startDate"] = test_start.isoformat()
                        wf_payload["endDate"] = test_end.isoformat()
                        wf_result, wf_diagnostics = _native_backtest_call(
                            "run_backtest", wf_payload, timeout=600
                        )
                        train_data = train_result.get("data") or {}
                        wf_data = wf_result.get("data") or {}
                        train_stats = train_data.get("statistics") or {}
                        wf_stats = wf_data.get("statistics") or {}
                        walk_results.append({
                            "window": index,
                            "training_start": train_start.isoformat(),
                            "training_end_exclusive": train_end.isoformat(),
                            "test_start": test_start.isoformat(),
                            "test_end_exclusive": test_end.isoformat(),
                            "training_statistics": train_stats,
                            "test_statistics": wf_stats,
                        })
                        walk_rows.append({
                            "Window": index,
                            "Training": f"{train_start} → {train_end}",
                            "Test": f"{test_start} → {test_end}",
                            "Train return": train_stats.get("totalReturn"),
                            "Test return": wf_stats.get("totalReturn"),
                            "Test CAGR": wf_stats.get("cagr"),
                            "Test Sharpe": wf_stats.get("sharpeRatio"),
                            "Test max drawdown": wf_stats.get("maxDrawdown"),
                        })
                        diagnostic_parts.extend([train_diagnostics or "", wf_diagnostics or ""])
                        result = wf_result
                    walk_forward_data = {"windows": walk_results}
                    diagnostics = "\\n--- WALK-FORWARD WINDOW ---\\n".join(diagnostic_parts)
                elif use_holdout:
                    (train_start, train_end), (test_start, test_end) = split_backtest_window(
                        start, end, train_fraction
                    )
                    train_payload = dict(payload)
                    train_payload["startDate"] = train_start.isoformat()
                    train_payload["endDate"] = train_end.isoformat()
                    train_result, train_diagnostics = _native_backtest_call(
                        "run_backtest", train_payload, timeout=600
                    )
                    test_payload = dict(payload)
                    test_payload["startDate"] = test_start.isoformat()
                    test_payload["endDate"] = test_end.isoformat()
                    test_result, test_diagnostics = _native_backtest_call(
                        "run_backtest", test_payload, timeout=600
                    )
                    result = test_result
                    holdout_data = {
                        "training": train_result.get("data") or {},
                        "holdout": test_result.get("data") or {},
                        "training_window": [train_start.isoformat(), train_end.isoformat()],
                        "holdout_window": [test_start.isoformat(), test_end.isoformat()],
                    }
                    diagnostics = (train_diagnostics or "") + "\\n--- HOLDOUT RUN ---\\n" + (test_diagnostics or "")
                else:
                    result, diagnostics = _native_backtest_call("run_backtest", payload, timeout=600)
        except (subprocess.TimeoutExpired, ValueError) as exc:
            if isinstance(exc, ValueError):
                st.error(f"Out-of-sample configuration: {exc}")
                return
            st.error("Backtest exceeded the 10-minute web execution limit. Try a shorter date range or fewer symbols.")
            return
        except Exception as exc:
            st.error(f"Native backtest failed: {exc}")
            return
        data = result.get("data") or {}
        monte_carlo_result = None
        if run_monte_carlo:
            try:
                with st.spinner("Running native Monte Carlo resampling paths…"):
                    mc_response, _mc_diagnostics = _native_backtest_call("monte_carlo", payload, timeout=900)
                monte_carlo_result = mc_response.get("data") or {}
            except Exception as exc:
                st.warning(f"Backtest completed, but Monte Carlo did not: {exc}")
        if run_optimization or run_native_walk_forward:
            st.session_state["native_bt_last_optimization"] = data
            if run_native_walk_forward:
                st.subheader("Native Fincept optimized walk-forward results")
                wf_metrics = [
                    ("Compounded OOS return", data.get("compoundedOosReturn"), "percent"),
                    ("OOS Sharpe", data.get("oosSharpe"), "number"),
                    ("Average OOS Sharpe", data.get("avgOosSharpe"), "number"),
                    ("Average IS Sharpe", data.get("avgIsSharpe"), "number"),
                    ("Degradation ratio", data.get("degradationRatio"), "number"),
                    ("Walk-forward efficiency", data.get("walkForwardEfficiency"), "percent"),
                    ("OOS coverage", data.get("oosCoverage"), "percent"),
                    ("Robustness score", data.get("robustnessScore"), "percent"),
                ]
                wf_cols = st.columns(4)
                for wf_col, (label, value, kind) in zip(wf_cols * 2, wf_metrics):
                    shown = "—" if value is None else (
                        f"{float(value) * 100:.2f}%" if kind == "percent" else f"{float(value):.3f}"
                    )
                    wf_col.metric(label, shown)
                fold_rows = data.get("windows") or []
                if fold_rows:
                    st.subheader("Fold-by-fold parameter selection and OOS results")
                    st.dataframe(pd.DataFrame(fold_rows), use_container_width=True, hide_index=True)
                equity_rows = data.get("oosEquity") or []
                if equity_rows:
                    equity_frame = pd.DataFrame(equity_rows)
                    equity_frame["date"] = pd.to_datetime(equity_frame["date"], errors="coerce")
                    wf_fig = go.Figure(go.Scatter(
                        x=equity_frame["date"], y=equity_frame["equity"],
                        mode="lines", name="Stitched out-of-sample equity",
                    ))
                    wf_fig.update_layout(template="plotly_dark", height=420, title="Native optimized walk-forward equity")
                    st.plotly_chart(wf_fig, use_container_width=True)
                if data.get("paramStability"):
                    st.subheader("Parameter stability across folds")
                    st.json(data["paramStability"])
                if data.get("warnings"):
                    for warning in data["warnings"]:
                        if isinstance(warning, dict):
                            st.warning(str(warning.get("message") or warning))
                st.download_button(
                    "EXPORT NATIVE WALK-FORWARD REPORT JSON",
                    json.dumps(data, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
                    "native_fincept_optimized_walk_forward.json",
                    "application/json",
                )
                st.caption("Each fold independently optimizes on its training window and evaluates the selected parameter set on the subsequent test window. Purge and embargo reduce temporal leakage; no method removes market-regime or data bias.")
                if diagnostics:
                    with st.expander("Walk-forward engine diagnostics"):
                        st.code(diagnostics[-8000:])
                return

            st.subheader("Native Fincept parameter optimization")
            best_perf = data.get("bestPerformance") or {}
            best_params = data.get("bestParameters") or {}
            st.json(best_params)
            metric_defs = [
                ("Best objective", data.get("bestObjectiveValue"), "number"),
                ("Best Sharpe", best_perf.get("sharpeRatio"), "number"),
                ("CAGR", best_perf.get("cagr"), "percent"),
                ("Max drawdown", best_perf.get("maxDrawdown"), "percent"),
                ("Evaluated trials", data.get("iterations"), "number"),
                ("Elapsed seconds", data.get("elapsedSec"), "number"),
            ]
            metric_cols = st.columns(3)
            for metric_col, (label, value, kind) in zip(metric_cols * 2, metric_defs):
                if value is None:
                    shown = "—"
                elif kind == "percent":
                    shown = f"{float(value) * 100:.2f}%"
                else:
                    shown = f"{float(value):,.3f}" if isinstance(value, (int, float)) else str(value)
                metric_col.metric(label, shown)
            overfit = data.get("overfitting") or {}
            st.subheader("Selection-aware statistical robustness")
            robust_metrics = [
                ("Deflated Sharpe Ratio", overfit.get("deflatedSharpe"), "percent"),
                ("Probability of Backtest Overfitting", overfit.get("pbo"), "percent"),
                ("Probabilistic Sharpe", overfit.get("probabilisticSharpe"), "percent"),
                ("Expected maximum Sharpe", overfit.get("expectedMaxSharpe"), "number"),
                ("Effective trials", overfit.get("effectiveTrials"), "number"),
                ("OOS loss probability", overfit.get("probOosLoss"), "percent"),
            ]
            robust_cols = st.columns(3)
            for metric_col, (label, value, kind) in zip(robust_cols * 2, robust_metrics):
                shown = "Not estimable" if value is None else (
                    f"{float(value) * 100:.2f}%" if kind == "percent" else f"{float(value):,.3f}"
                )
                metric_col.metric(label, shown)
            if overfit.get("pboReason"):
                st.info("PBO unavailable: " + str(overfit["pboReason"]))
            st.caption(str(overfit.get("method") or "DSR / CSCV robustness statistics from the native Fincept engine."))
            if data.get("holdout"):
                holdout = data["holdout"]
                st.subheader("Untouched chronological holdout")
                hold_frame = pd.DataFrame([
                    {"Metric": key, "In sample": value}
                    for key, value in (holdout.get("inSample") or {}).items()
                ])
                out_map = holdout.get("outOfSample") or {}
                if not hold_frame.empty:
                    hold_frame["Out of sample"] = hold_frame["Metric"].map(out_map)
                    st.dataframe(hold_frame, use_container_width=True, hide_index=True)
                st.caption(f"Holdout split date: {holdout.get('splitDate') or 'not returned'}")
            result_rows = data.get("allResults") or []
            if result_rows:
                flattened = []
                for row in result_rows:
                    flattened.append({
                        **(row.get("parameters") or {}),
                        "Objective": row.get("objectiveValue"),
                        **(row.get("performance") or {}),
                    })
                st.subheader("Ranked parameter combinations")
                st.dataframe(pd.DataFrame(flattened), use_container_width=True, hide_index=True)
            if data.get("warnings"):
                for warning in data["warnings"]:
                    if isinstance(warning, dict):
                        st.warning(str(warning.get("message") or warning))
            st.download_button(
                "EXPORT OPTIMIZATION + DSR/PBO REPORT JSON",
                json.dumps(data, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
                "native_fincept_optimization_dsr_pbo.json",
                "application/json",
            )
            st.caption("DSR and PBO are diagnostics of historical strategy selection and trial multiplicity. They do not guarantee future performance or eliminate model/data bias.")
            if diagnostics:
                with st.expander("Optimization engine diagnostics"):
                    st.code(diagnostics[-8000:])
            return
        stats = data.get("statistics") or {}
        costs = data.get("costs") or {}
        st.session_state["native_bt_last_result"] = data
        if walk_forward_data:
            st.subheader("Rolling walk-forward results")
            walk_frame = pd.DataFrame(walk_rows)
            st.dataframe(walk_frame, use_container_width=True, hide_index=True)
            consistency_frame, consistency = summarize_walk_forward_windows(walk_rows)
            st.subheader("Out-of-sample consistency diagnostics")
            wc1, wc2, wc3, wc4 = st.columns(4)
            wc1.metric("POSITIVE TEST WINDOWS", f"{consistency['positive_return_windows']}/{consistency['return_observations']}")
            wc2.metric("POSITIVE WINDOW RATE", f"{consistency['positive_window_rate']:.1%}" if consistency["positive_window_rate"] is not None else "N/A")
            wc3.metric("MEDIAN TEST RETURN", f"{consistency['median_test_return']:.2%}" if consistency["median_test_return"] is not None else "N/A")
            wc4.metric("WORST TEST RETURN", f"{consistency['worst_test_return']:.2%}" if consistency["worst_test_return"] is not None else "N/A")
            st.dataframe(consistency_frame, use_container_width=True, hide_index=True)
            st.subheader("Downside and dispersion diagnostics")
            dc1, dc2, dc3, dc4 = st.columns(4)
            dc1.metric("WORST-QUARTILE MEAN", f"{consistency['worst_quartile_mean_return']:.2%}" if consistency["worst_quartile_mean_return"] is not None else "N/A")
            dc2.metric("RETURN IQR", f"{consistency['test_return_iqr']:.2%}" if consistency["test_return_iqr"] is not None else "N/A")
            dc3.metric("MEDIAN ABS. DEVIATION", f"{consistency['test_return_median_abs_deviation']:.2%}" if consistency["test_return_median_abs_deviation"] is not None else "N/A")
            dc4.metric("POSITIVE SHARPE WINDOWS", f"{consistency['positive_sharpe_windows']}/{len(walk_frame)}")
            downside_frame = pd.DataFrame([{"Diagnostic": key, "Value": value} for key, value in consistency.items()])
            st.download_button(
                "EXPORT WALK-FORWARD RISK DIAGNOSTICS CSV",
                downside_frame.to_csv(index=False).encode(),
                "native_fincept_walk_forward_risk_diagnostics.csv",
                "text/csv",
            )
            st.caption("Consistency statistics summarize realized test windows only. Worst-quartile mean, interquartile range and median absolute deviation describe observed downside/dispersion; overlapping windows are not independent and these statistics are not probability forecasts.")
            st.download_button(
                "EXPORT WALK-FORWARD CONSISTENCY CSV",
                consistency_frame.to_csv(index=False).encode(),
                "native_fincept_walk_forward_consistency.csv",
                "text/csv",
            )
            st.session_state["native_bt_walk_forward_result"] = walk_forward_data
            st.download_button(
                "EXPORT WALK-FORWARD RESULTS JSON",
                json.dumps(walk_forward_data, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
                "native_fincept_walk_forward.json",
                "application/json",
            )
            st.caption(f"Completed {len(walk_forward_data['windows'])} chronological test windows. Each test window is a separate native-engine run; no future observations are included in the test period.")
        if holdout_data:
            train_stats = holdout_data["training"].get("statistics") or {}
            test_stats = holdout_data["holdout"].get("statistics") or {}
            st.subheader("Chronological out-of-sample validation")
            st.caption(
                f"Training: {holdout_data['training_window'][0]} to {holdout_data['training_window'][1]} (exclusive) · "
                f"Holdout: {holdout_data['holdout_window'][0]} to {holdout_data['holdout_window'][1]} (exclusive)"
            )
            metric_keys = [
                ("Total return", "totalReturn"), ("CAGR", "cagr"),
                ("Sharpe", "sharpeRatio"), ("Max drawdown", "maxDrawdown"),
                ("Volatility", "volatility"), ("Win rate", "winRate"),
            ]
            comparison = []
            for label, key in metric_keys:
                comparison.append({
                    "Metric": label,
                    "Training": train_stats.get(key),
                    "Out-of-sample": test_stats.get(key),
                })
            comparison_frame = pd.DataFrame(comparison)
            st.dataframe(comparison_frame, use_container_width=True, hide_index=True)
            st.session_state["native_bt_holdout_result"] = holdout_data
            st.download_button(
                "EXPORT TRAIN / HOLDOUT VALIDATION JSON",
                json.dumps(holdout_data, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
                "native_fincept_out_of_sample_validation.json",
                "application/json",
            )
            st.warning("The holdout is evaluated separately with unchanged strategy parameters. It is a single chronological split, not walk-forward analysis; results remain sensitive to market regime, survivorship and data quality.")
        if monte_carlo_result:
            st.subheader("Monte Carlo robustness distribution")
            mc_stats = monte_carlo_result.get("stats") or monte_carlo_result.get("statistics") or {}
            mc_metrics = [
                ("Probability of loss", mc_stats.get("probLoss"), "percent"),
                ("Probability of ruin", mc_stats.get("probRuin"), "percent"),
                ("95th percentile max drawdown", mc_stats.get("ddP95"), "percent"),
                ("Median final equity", mc_stats.get("finalP50"), "number"),
                ("5th percentile final equity", mc_stats.get("finalP5"), "number"),
                ("95th percentile final equity", mc_stats.get("finalP95"), "number"),
            ]
            mc_cols = st.columns(3)
            for mc_col, (label, value, kind) in zip(mc_cols * 2, mc_metrics):
                if value is None:
                    shown = "Not available for this resampling method"
                elif kind == "percent":
                    shown = f"{float(value) * 100:.2f}%"
                else:
                    shown = f"{float(value):,.2f}"
                mc_col.metric(label, shown)
            st.download_button(
                "EXPORT MONTE CARLO RESULTS JSON",
                json.dumps(monte_carlo_result, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
                "native_fincept_monte_carlo.json",
                "application/json",
            )
            st.caption("Monte Carlo results are conditional on the selected historical strategy, data and resampling assumptions. They are not probability forecasts or investment recommendations.")
        st.subheader("Backtest results" + (" · OUT-OF-SAMPLE HOLDOUT" if holdout_data else ""))
        preferred = [
            ("Total return", stats.get("totalReturn"), "%"),
            ("CAGR", stats.get("cagr"), "%"),
            ("Annualized volatility", stats.get("volatility"), "%"),
            ("Sharpe ratio", stats.get("sharpeRatio"), ""),
            ("Max drawdown", stats.get("maxDrawdown"), "%"),
            ("Win rate", stats.get("winRate"), "%"),
        ]
        cols = st.columns(3)
        for col, (label, value, suffix) in zip(cols * 2, preferred):
            if value is None:
                shown = "—"
            else:
                try:
                    numeric = float(value)
                    shown = f"{numeric*100:.2f}%" if suffix == "%" else f"{numeric:.3f}"
                except Exception:
                    shown = str(value)
            col.metric(label, shown)
        equity = data.get("equity") or []
        if equity:
            eq = pd.DataFrame(equity)
            date_col = "date" if "date" in eq else "time"
            value_col = "equity" if "equity" in eq else "value"
            if date_col in eq and value_col in eq:
                eq[date_col] = pd.to_datetime(eq[date_col], errors="coerce")
                fig = go.Figure(go.Scatter(x=eq[date_col], y=eq[value_col], mode="lines", name="Portfolio equity"))
                fig.update_layout(template="plotly_dark", height=420, title="Native engine equity curve")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(eq.tail(30).sort_values(date_col, ascending=False), use_container_width=True, hide_index=True)
        trades = data.get("trades") or []
        if trades:
            st.subheader("Executed simulated trades")
            trade_frame = pd.DataFrame(trades)
            st.dataframe(trade_frame, use_container_width=True, hide_index=True)
            st.download_button("EXPORT NATIVE TRADE HISTORY", trade_frame.to_csv(index=False).encode(), "native_fincept_trades.csv", "text/csv")
        if costs:
            with st.expander("Execution costs and assumptions"):
                st.json(costs)
        if diagnostics:
            with st.expander("Engine diagnostics"):
                st.code(diagnostics[-8000:])
        st.warning("This runs historical simulation only. It does not connect to a broker or send live orders. Engine capabilities, strategy dependencies and supported instruments vary; inspect the returned assumptions and warnings.")
    else:
        st.caption("Choose a runnable strategy and configuration, then run the original engine. Unsupported strategies are not silently substituted.")

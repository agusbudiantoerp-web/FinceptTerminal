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


def _native_backtest_call(command: str, payload: dict, timeout: int = 600):
    if command == "run_backtest":
        validate_backtest_request(payload)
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
    st.caption("Runs the repository's original Fincept QCAlgorithm-compatible backtesting engine and registered strategies. Historical simulation only; no broker orders are sent.")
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
        if use_holdout and use_walk_forward:
            st.error("Choose either a single holdout or rolling walk-forward validation, not both.")
            return
        try:
            with st.spinner("Running original Fincept backtesting engine. This may take several minutes…"):
                holdout_data = None
                walk_forward_data = None
                diagnostics = ""
                if use_walk_forward:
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
        stats = data.get("statistics") or {}
        costs = data.get("costs") or {}
        st.session_state["native_bt_last_result"] = data
        if walk_forward_data:
            st.subheader("Rolling walk-forward results")
            walk_frame = pd.DataFrame(walk_rows)
            st.dataframe(walk_frame, use_container_width=True, hide_index=True)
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

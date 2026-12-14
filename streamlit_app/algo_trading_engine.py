from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REQUIRED = {"Date", "Open", "High", "Low", "Close", "Volume"}


def validate_ohlcv(upload) -> pd.DataFrame:
    frame = pd.read_csv(upload)
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("OHLCV CSV must be non-empty with unique columns.")
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("OHLCV CSV missing: " + ", ".join(sorted(missing)))
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for col in REQUIRED - {"Date"}:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[list(REQUIRED)].isna().any().any():
        raise ValueError("OHLCV rows must contain valid dates and numeric values; invalid rows are not silently dropped.")
    if not np.isfinite(frame[list(REQUIRED - {"Date"})].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite.")
    frame = frame.sort_values("Date")
    if frame["Date"].duplicated().any():
        raise ValueError("OHLCV dates must be unique; duplicate bars are not silently removed.")
    frame = frame.reset_index(drop=True)
    if len(frame) < 30:
        raise ValueError("Minimal 30 bar OHLCV diperlukan.")
    if (frame[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Harga OHLC harus positif.")
    if (frame["Volume"] < 0).any():
        raise ValueError("Volume tidak boleh negatif.")
    if (frame["High"] < frame[["Open", "Close", "Low"]].max(axis=1)).any():
        raise ValueError("High tidak boleh lebih rendah dari Open, Close atau Low.")
    if (frame["Low"] > frame[["Open", "Close", "High"]].min(axis=1)).any():
        raise ValueError("Low tidak boleh lebih tinggi dari Open, Close atau High.")
    return frame


def strategy_signal(frame: pd.DataFrame, strategy: str, fast: int = 20,
                    slow: int = 50, rsi_entry: float = 30,
                    rsi_exit: float = 55, momentum_window: int = 20) -> pd.Series:
    if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
        raise ValueError("Strategy input must be a non-empty OHLCV DataFrame with unique columns.")
    if not {"Close", "High"}.issubset(frame.columns):
        raise ValueError("Strategy input requires Close and High columns.")
    close = pd.to_numeric(frame["Close"], errors="coerce")
    if close.isna().any() or not np.isfinite(close.to_numpy(dtype=float)).all() or (close <= 0).any():
        raise ValueError("Close prices must be valid, finite and positive.")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 2
           for v in (fast, slow, momentum_window)):
        raise ValueError("Fast, slow and momentum windows must be whole numbers of at least 2.")
    if fast >= slow and strategy in {"Moving Average Crossover", "MACD Crossover"}:
        raise ValueError("Fast window must be smaller than slow window.")
    if not np.isfinite([rsi_entry, rsi_exit]).all() or not 0 <= rsi_entry < rsi_exit <= 100:
        raise ValueError("RSI thresholds must satisfy 0 <= entry < exit <= 100.")
    if strategy == "Moving Average Crossover":
        fast_ma, slow_ma = close.rolling(fast).mean(), close.rolling(slow).mean()
        signal = (fast_ma > slow_ma).astype(float)
        signal[fast_ma.isna() | slow_ma.isna()] = 0.0
        return signal
    if strategy == "RSI Mean Reversion":
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        state = 0.0
        values = []
        for value in rsi:
            if pd.notna(value):
                if state == 0 and value <= rsi_entry:
                    state = 1.0
                elif state == 1 and value >= rsi_exit:
                    state = 0.0
            values.append(state)
        return pd.Series(values, index=frame.index, dtype=float)
    if strategy == "Momentum":
        momentum = close.pct_change(momentum_window)
        return (momentum > 0).astype(float).where(momentum.notna(), 0.0)
    if strategy == "MACD Crossover":
        fast_ema = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
        slow_ema = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
        macd = fast_ema - slow_ema
        signal_line = macd.ewm(span=max(2, int(momentum_window)), adjust=False,
                               min_periods=max(2, int(momentum_window))).mean()
        signal = (macd > signal_line).astype(float)
        signal[macd.isna() | signal_line.isna()] = 0.0
        return signal
    if strategy == "Bollinger Breakout":
        mid = close.rolling(slow, min_periods=slow).mean()
        deviation = close.rolling(slow, min_periods=slow).std(ddof=0)
        upper = mid + 2.0 * deviation
        signal = (close > upper).astype(float)
        signal[mid.isna() | deviation.isna()] = 0.0
        return signal
    if strategy == "Donchian Breakout":
        prior_high = frame["High"].astype(float).shift(1).rolling(slow, min_periods=slow).max()
        signal = (close > prior_high).astype(float)
        signal[prior_high.isna()] = 0.0
        return signal
    raise ValueError("Strategi tidak dikenal.")


def run_paper_backtest(frame: pd.DataFrame, strategy: str = "Moving Average Crossover",
                       fast: int = 20, slow: int = 50, rsi_entry: float = 30,
                       rsi_exit: float = 55, momentum_window: int = 20,
                       initial_capital: float = 100_000_000,
                       risk_pct: float = 1.0, max_position_pct: float = 95.0,
                       fee_bps: float = 10.0, slippage_bps: float = 5.0,
                       stop_loss_pct: float = 0.0, take_profit_pct: float = 0.0,
                       max_daily_loss_pct: float = 3.0,
                       market_impact_bps: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
        raise ValueError("Backtest input must be a non-empty OHLCV DataFrame with unique columns.")
    if not REQUIRED.issubset(frame.columns):
        raise ValueError("Backtest input requires Date, Open, High, Low, Close and Volume.")
    numeric_params = [initial_capital, risk_pct, max_position_pct, fee_bps, slippage_bps,
                      stop_loss_pct, take_profit_pct, max_daily_loss_pct, market_impact_bps]
    if any(isinstance(v, (bool, np.bool_)) for v in numeric_params) or not np.isfinite(numeric_params).all():
        raise ValueError("Capital, risk and execution parameters must be finite numeric values.")
    if initial_capital <= 0 or not 0 < risk_pct <= 10 or not 0 < max_position_pct <= 100:
        raise ValueError("Periksa modal, risk budget (0–10%) dan batas posisi (0–100%).")
    if min(fee_bps, slippage_bps, market_impact_bps, stop_loss_pct, take_profit_pct, max_daily_loss_pct) < 0 or max(fee_bps, slippage_bps, market_impact_bps) > 5000 or max(stop_loss_pct, take_profit_pct, max_daily_loss_pct) > 100:
        raise ValueError("Biaya dan koefisien impact harus 0–5,000 bps; stop, target dan batas rugi harus 0–100%.")
    data = frame.copy().reset_index(drop=True)
    for col in REQUIRED - {"Date"}:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    if data[list(REQUIRED)].isna().any().any() or not np.isfinite(data[list(REQUIRED - {"Date"})].to_numpy(dtype=float)).all():
        raise ValueError("Backtest OHLCV rows must be valid and finite.")
    if data["Date"].duplicated().any() or not data["Date"].is_monotonic_increasing:
        raise ValueError("Backtest dates must be unique and chronological.")
    if (data[["Open", "High", "Low", "Close"]] <= 0).any().any() or (data["Volume"] < 0).any():
        raise ValueError("OHLC prices must be positive and volume must be non-negative.")
    if (data["High"] < data[["Open", "Close", "Low"]].max(axis=1)).any() or (data["Low"] > data[["Open", "Close", "High"]].min(axis=1)).any():
        raise ValueError("OHLC high/low range is inconsistent.")

    raw = strategy_signal(data, strategy, fast, slow, rsi_entry, rsi_exit, momentum_window)
    # A signal formed at bar close is actionable only at the next bar's open.
    desired = raw.shift(1).fillna(0.0).clip(0, 1)
    risk_weight = min(max_position_pct / 100.0,
                      (risk_pct / stop_loss_pct) if stop_loss_pct > 0 else max_position_pct / 100.0)
    base_cost_rate = (fee_bps + slippage_bps) / 10000.0

    equity = float(initial_capital)
    position = 0.0
    entry_price = np.nan
    halted = False
    equity_values, net_returns, gross_returns = [], [], []
    costs, impact_costs, impact_bps_values, participation_values = [], [], [], []
    turnovers, breaker_states, target_weights = [], [], []
    order_rows = []

    for i, row in data.iterrows():
        open_price = float(row["Open"])
        close_price = float(row["Close"])
        previous_close = float(data.loc[i - 1, "Close"]) if i > 0 else open_price

        # The prior close position bears the overnight gap before any new-open rebalance.
        gap_return = (open_price / previous_close - 1.0) if i > 0 else 0.0
        gap_pnl = position * gap_return
        desired_weight = 0.0 if halted else float(desired.iloc[i]) * risk_weight
        open_change = desired_weight - position
        turnover = abs(open_change)
        day_impact_bps = 0.0
        day_cost = abs(open_change) * base_cost_rate

        if abs(open_change) > 1e-12:
            order_rows.append({
                "Date": row["Date"], "Side": "BUY" if open_change > 0 else "SELL",
                "Target Weight Change": float(open_change), "Reference Price": open_price,
                "Notional": float(initial_capital * abs(open_change)),
                "Order Status": "PAPER FILLED",
                "Reason": "Circuit breaker liquidation" if halted and desired_weight == 0 else "Next-open strategy rebalance",
            })

        if desired_weight > 0 and position <= 0:
            entry_price = open_price
        elif desired_weight <= 0:
            entry_price = np.nan

        intraday_pnl = 0.0
        end_position = desired_weight
        exit_reason = None
        exit_price = None
        if desired_weight > 0:
            stop_price = entry_price * (1.0 - stop_loss_pct / 100.0) if stop_loss_pct > 0 else np.nan
            take_price = entry_price * (1.0 + take_profit_pct / 100.0) if take_profit_pct > 0 else np.nan
            # Conservative same-bar policy: if both barriers trade, assume the stop executes first.
            if stop_loss_pct > 0 and open_price <= stop_price:
                exit_price, exit_reason = open_price, "Stop loss gap"
            elif take_profit_pct > 0 and open_price >= take_price:
                exit_price, exit_reason = open_price, "Take profit gap"
            elif stop_loss_pct > 0 and float(row["Low"]) <= stop_price:
                exit_price, exit_reason = stop_price, "Stop loss"
            elif take_profit_pct > 0 and float(row["High"]) >= take_price:
                exit_price, exit_reason = take_price, "Take profit"

            if exit_price is None:
                intraday_pnl = desired_weight * (close_price / open_price - 1.0)
            else:
                intraday_pnl = desired_weight * (float(exit_price) / open_price - 1.0)
                exit_turnover = desired_weight
                turnover += exit_turnover
                order_rows.append({
                    "Date": row["Date"], "Side": "SELL",
                    "Target Weight Change": float(-exit_turnover), "Reference Price": float(exit_price),
                    "Notional": float(initial_capital * exit_turnover),
                    "Order Status": "PAPER FILLED", "Reason": exit_reason,
                })
                end_position = 0.0
                entry_price = np.nan

        traded_notional = equity * turnover
        dollar_volume = float(row["Volume"]) * open_price
        participation = traded_notional / dollar_volume if dollar_volume > 0 else (float("inf") if traded_notional > 0 else 0.0)
        if not np.isfinite(participation):
            raise ValueError("Order participation is undefined because traded volume is zero.")
        day_impact_bps = float(market_impact_bps) * np.sqrt(max(0.0, participation))
        impact_cost = turnover * day_impact_bps / 10000.0
        day_cost += impact_cost
        gross_daily = (1.0 + gap_pnl) * (1.0 + intraday_pnl) - 1.0
        daily = gross_daily - day_cost
        if not np.isfinite([gap_pnl, intraday_pnl, gross_daily, daily, day_cost, turnover]).all():
            raise ValueError("Backtest return, turnover or trading-cost calculation overflowed.")
        equity *= max(0.0, 1.0 + daily)
        if not np.isfinite(equity):
            raise ValueError("Paper backtest equity overflowed.")

        if not halted and daily <= -max_daily_loss_pct / 100.0:
            halted = True

        position = end_position
        target_weights.append(position)
        equity_values.append(equity)
        gross_returns.append(gross_daily)
        net_returns.append(daily)
        costs.append(day_cost)
        impact_costs.append(impact_cost)
        impact_bps_values.append(day_impact_bps)
        participation_values.append(participation)
        turnovers.append(turnover)
        breaker_states.append(halted)

    result = data.copy()
    result["Signal"] = raw
    result["Target Weight"] = target_weights
    result["Gross Return"] = gross_returns
    result["Turnover"] = turnovers
    result["Trading Cost"] = costs
    result["Market Impact (bps)"] = impact_bps_values
    result["Estimated Impact Cost"] = impact_costs
    result["Volume Participation"] = participation_values
    result["Net Return"] = net_returns
    result["Equity"] = equity_values
    result["Drawdown"] = result["Equity"] / result["Equity"].cummax() - 1
    result["Circuit Breaker"] = breaker_states
    orders = pd.DataFrame(order_rows, columns=[
        "Date", "Side", "Target Weight Change", "Reference Price",
        "Notional", "Order Status", "Reason",
    ])
    returns = result["Net Return"]
    years = max(len(returns) / 252, 1 / 252)
    total = result["Equity"].iloc[-1] / initial_capital - 1
    vol = returns.std(ddof=1) * np.sqrt(252) if len(returns) > 1 else 0.0
    sharpe = (returns.mean() * 252) / vol if vol > 0 else np.nan
    downside = returns[returns < 0]
    downside_vol = downside.std(ddof=1) * np.sqrt(252) if len(downside) > 1 else np.nan
    sortino = (returns.mean() * 252) / downside_vol if pd.notna(downside_vol) and downside_vol > 0 else np.nan
    metrics = {
        "Initial Capital": float(initial_capital), "Ending Equity": float(result["Equity"].iloc[-1]),
        "Total Return %": float(total * 100), "CAGR %": float(((1 + total) ** (1 / years) - 1) * 100) if total > -1 else -100.0,
        "Annualized Volatility %": float(vol * 100), "Sharpe": float(sharpe) if pd.notna(sharpe) else np.nan,
        "Sortino": float(sortino) if pd.notna(sortino) else np.nan,
        "Maximum Drawdown %": float(result["Drawdown"].min() * 100),
        "Total Trading Cost %": float(result["Trading Cost"].sum() * 100),
        "Estimated Market Impact Cost": float(result["Estimated Impact Cost"].sum()),
        "Average Volume Participation %": float(result["Volume Participation"].mean() * 100),
        "Maximum Volume Participation %": float(result["Volume Participation"].max() * 100),
        "Average Market Impact (bps)": float(result["Market Impact (bps)"].mean()),
        "Exposure %": float(result["Target Weight"].mean() * 100), "Paper Orders": int(len(orders)),
        "Circuit Breaker": bool(halted),
    }
    return result, orders, metrics

def algo_trading_engine_page():
    st.title("ALGO TRADING ENGINE & PAPER EXECUTION")
    st.caption("Signal-to-order orchestration, position sizing, execution-cost assumptions and portfolio risk guardrails. Historical paper simulation only.")
    upload = st.file_uploader("Upload OHLCV CSV", type=["csv"], key="algo_engine_ohlcv")
    st.caption("Required columns: Date, Open, High, Low, Close, Volume. Use one instrument and a consistent bar interval.")
    if upload is None:
        st.info("Unggah data OHLCV untuk menjalankan strategi dan membangun paper order ledger.")
        return
    try:
        frame = validate_ohlcv(upload)
        st.write(f"**{len(frame):,} bars** · {frame['Date'].min().date()} — {frame['Date'].max().date()}")
        c1, c2, c3 = st.columns(3)
        with c1:
            strategy = st.selectbox("Strategy", ["Moving Average Crossover", "RSI Mean Reversion", "Momentum", "MACD Crossover", "Bollinger Breakout", "Donchian Breakout"])
            fast = st.number_input("Fast MA", min_value=2, max_value=100, value=20)
            slow = st.number_input("Slow MA", min_value=3, max_value=300, value=50)
        with c2:
            rsi_entry = st.slider("RSI entry", 5, 45, 30)
            rsi_exit = st.slider("RSI exit", 50, 90, 55)
            momentum_window = st.number_input("Momentum lookback", min_value=2, max_value=120, value=20)
        with c3:
            capital = st.number_input("Initial capital", min_value=1000.0, value=100_000_000.0, step=1_000_000.0)
            risk_pct = st.slider("Risk budget (%)", 0.1, 10.0, 1.0, 0.1)
            max_position = st.slider("Max allocation (%)", 1.0, 100.0, 95.0, 1.0)
        d1, d2, d3, d4 = st.columns(4)
        fee = d1.number_input("Fee (bps)", min_value=0.0, value=10.0)
        slip = d2.number_input("Slippage (bps)", min_value=0.0, value=5.0)
        stop = d3.number_input("Stop loss (%)", min_value=0.0, value=0.0, step=0.5)
        take = d4.number_input("Take profit (%)", min_value=0.0, value=0.0, step=0.5)
        daily_limit = st.slider("Daily loss circuit breaker (%)", 0.5, 20.0, 3.0, 0.5)
        impact = st.number_input("Market impact coefficient (bps at 100% daily dollar volume)", min_value=0.0, max_value=5000.0, value=0.0, step=1.0)
        if st.button("RUN PAPER STRATEGY", type="primary"):
            result, orders, metrics = run_paper_backtest(
                frame, strategy, int(fast), int(slow), float(rsi_entry), float(rsi_exit),
                int(momentum_window), float(capital), float(risk_pct), float(max_position),
                float(fee), float(slip), float(stop), float(take), float(daily_limit),
                float(impact))
            st.session_state["algo_engine_result"] = result
            st.session_state["algo_engine_orders"] = orders
            st.session_state["algo_engine_metrics"] = metrics
        if "algo_engine_result" in st.session_state:
            result = st.session_state["algo_engine_result"]
            orders = st.session_state["algo_engine_orders"]
            metrics = st.session_state["algo_engine_metrics"]
            st.markdown("### STRATEGY PERFORMANCE")
            cols = st.columns(4)
            for col, key in zip(cols, ["Total Return %", "CAGR %", "Sharpe", "Maximum Drawdown %"]):
                value = metrics[key]
                col.metric(key.upper(), f"{value:,.2f}" if np.isfinite(value) else "—")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=result["Date"], y=result["Equity"], name="Paper equity", line=dict(width=2)))
            fig.update_layout(template="plotly_dark", title="Equity Curve", yaxis_title="Equity", height=390)
            st.plotly_chart(fig, use_container_width=True)
            tabs = st.tabs(["Paper Orders", "Trade & Risk Ledger", "Metrics & Export"])
            with tabs[0]:
                st.dataframe(orders, use_container_width=True, hide_index=True)
            with tabs[1]:
                st.dataframe(result.tail(500), use_container_width=True, hide_index=True)
            with tabs[2]:
                st.json(metrics)
                st.download_button("EXPORT ORDER LEDGER", orders.to_csv(index=False).encode(), "ulil_algo_paper_orders.csv", "text/csv")
                st.download_button("EXPORT BACKTEST", result.to_csv(index=False).encode(), "ulil_algo_backtest.csv", "text/csv")
                    st.caption("Market impact uses a square-root participation proxy: coefficient × √(order notional / daily traded-value proxy). Volume × open price is only a daily dollar-volume approximation; this is not order-book impact or a guaranteed fill model.")
            st.caption("No live broker, exchange, API-key or real-money routing. Orders are paper records; returns are historical simulation, not a forecast.")
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(str(exc))

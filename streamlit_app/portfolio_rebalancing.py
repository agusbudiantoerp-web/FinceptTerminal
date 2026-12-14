from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def calculate_rebalance(holdings: pd.DataFrame, transaction_cost_bps: float = 10.0,
                        min_trade_value: float = 0.0, drift_threshold_pct: float = 0.0,
                        cash_reserve_pct: float = 0.0) -> dict:
    required = {"Ticker", "Current Value", "Target Weight"}
    if not isinstance(holdings, pd.DataFrame):
        raise ValueError("Required input: a DataFrame with Ticker, Current Value, Target Weight.")
    if holdings.columns.has_duplicates:
        raise ValueError("Portfolio input columns must be unique.")
    if not required.issubset(holdings.columns):
        raise ValueError("Required input: a DataFrame with Ticker, Current Value, Target Weight.")
    if holdings.empty:
        raise ValueError("Portfolio holdings cannot be empty.")
    frame = holdings.copy()
    if frame["Ticker"].isna().any():
        raise ValueError("Ticker values must be non-empty and unique.")
    frame["Ticker"] = frame["Ticker"].astype(str).str.strip().str.upper()
    if (frame["Ticker"] == "").any() or frame["Ticker"].duplicated().any():
        raise ValueError("Ticker values must be non-empty and unique.")
    for col in ("Current Value", "Target Weight"):
        if frame[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{col} cannot contain boolean values.")
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[["Current Value", "Target Weight"]].isna().any().any():
        raise ValueError("Current Value and Target Weight must be numeric.")
    values = frame["Current Value"].to_numpy(dtype=float)
    weights = frame["Target Weight"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise ValueError("Inputs must be finite.")
    if (values < 0).any() or (weights < 0).any():
        raise ValueError("This rebalancer supports long-only holdings and target weights.")
    scalar_inputs = {
        "transaction_cost_bps": transaction_cost_bps,
        "min_trade_value": min_trade_value,
        "drift_threshold_pct": drift_threshold_pct,
        "cash_reserve_pct": cash_reserve_pct,
    }
    if any(isinstance(value, (bool, np.bool_)) for value in scalar_inputs.values()):
        raise ValueError("Rebalancing parameters must be numeric, not boolean.")
    try:
        transaction_cost_bps, min_trade_value, drift_threshold_pct, cash_reserve_pct = (
            float(transaction_cost_bps), float(min_trade_value),
            float(drift_threshold_pct), float(cash_reserve_pct)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Rebalancing parameters must be numeric.") from exc
    if not np.isfinite(transaction_cost_bps) or transaction_cost_bps < 0 or transaction_cost_bps > 5000:
        raise ValueError("Transaction cost must be between 0 and 5,000 bps.")
    if not np.isfinite(min_trade_value) or not np.isfinite(drift_threshold_pct) or min_trade_value < 0 or drift_threshold_pct < 0:
        raise ValueError("Trade minimum and drift threshold must be finite and non-negative.")
    if not np.isfinite(cash_reserve_pct) or cash_reserve_pct < 0 or cash_reserve_pct >= 100:
        raise ValueError("Cash reserve must be finite and between 0% (inclusive) and 100% (exclusive).")
    with np.errstate(over="ignore", invalid="ignore"):
        total = float(values.sum())
        target_sum = float(weights.sum())
    if not np.isfinite([total, target_sum]).all():
        raise ValueError("Portfolio value and target weight totals must remain finite.")
    if total <= 0:
        raise ValueError("Current portfolio value must be positive.")
    if not np.isclose(target_sum, 1.0, atol=1e-5):
        raise ValueError(f"Target weights must sum to 100%; currently {target_sum*100:.4f}%.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        frame["Current Weight"] = values / total
        investable_value = total * (1.0 - cash_reserve_pct / 100.0)
        frame["Target Value"] = investable_value * weights
        frame["Trade Value"] = frame["Target Value"] - values
        frame["Weight Drift (pp)"] = (weights - frame["Current Weight"]) * 100
    derived = frame[["Current Weight", "Target Value", "Trade Value", "Weight Drift (pp)"]].to_numpy(dtype=float)
    if not np.isfinite(derived).all() or not np.isfinite(investable_value):
        raise ValueError("Rebalancing allocation produced non-finite or overflowed values.")
    frame["Action"] = np.where(frame["Trade Value"] > 0.005, "BUY",
                        np.where(frame["Trade Value"] < -0.005, "SELL", "HOLD"))
    eligible = (frame["Trade Value"].abs() >= float(min_trade_value)) & (frame["Weight Drift (pp)"].abs() >= float(drift_threshold_pct))
    frame.loc[~eligible, ["Trade Value", "Action"]] = [0.0, "HOLD"]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        buys = float(frame.loc[frame["Trade Value"] > 0, "Trade Value"].sum())
        sells = float(-frame.loc[frame["Trade Value"] < 0, "Trade Value"].sum())
        gross_traded = buys + sells
        turnover = gross_traded / (2 * total)
        cost = gross_traded * transaction_cost_bps / 10000
        frame["Estimated Cost"] = frame["Trade Value"].abs() * transaction_cost_bps / 10000
        frame["Net Trade Value"] = frame["Trade Value"] - np.sign(frame["Trade Value"]) * frame["Estimated Cost"]
    if not np.isfinite([buys, sells, gross_traded, turnover, cost]).all() or not np.isfinite(frame[["Estimated Cost", "Net Trade Value"]].to_numpy(dtype=float)).all():
        raise ValueError("Rebalancing trade and transaction-cost aggregation overflowed.");
    cash_reserve = total - investable_value
    if not np.isfinite(cash_reserve):
        raise ValueError("Cash reserve calculation produced a non-finite value.")
    summary = {"portfolio_value": total, "investable_value": investable_value,
               "cash_reserve": cash_reserve, "cash_reserve_pct": float(cash_reserve_pct),
               "buys": buys, "sells": sells, "gross_traded": gross_traded,
               "one_way_turnover": turnover, "estimated_cost": cost,
               "post_cost_value": total-cost, "target_weight_sum": target_sum}
    return {"trades": frame.sort_values("Trade Value", key=lambda s: s.abs(), ascending=False).reset_index(drop=True),
            "summary": summary}



def build_optimizer_rebalance_input(target_weights: dict, current_values: dict) -> pd.DataFrame:
    """Join optimizer target weights with user-confirmed current market values."""
    if not isinstance(target_weights, dict) or not target_weights:
        raise ValueError("Optimizer target weights must be a non-empty mapping.")
    if not isinstance(current_values, dict):
        raise ValueError("Current market values must be supplied as a mapping.")
    normalized = {}
    for symbol, weight in target_weights.items():
        ticker = str(symbol).strip().upper()
        if not ticker or ticker in normalized:
            raise ValueError("Optimizer symbols must be non-empty and unique.")
        if isinstance(weight, (bool, np.bool_)):
            raise ValueError("Optimizer weights cannot be boolean.")
        try:
            numeric_weight = float(weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Optimizer weights must be numeric.") from exc
        if not np.isfinite(numeric_weight) or numeric_weight < 0:
            raise ValueError("Optimizer weights must be finite and non-negative.")
        normalized[ticker] = numeric_weight
    if set(str(k).strip().upper() for k in current_values) != set(normalized):
        raise ValueError("Current market values must match the optimizer symbols exactly.")
    rows = []
    for ticker, weight in normalized.items():
        raw_value = current_values.get(ticker, current_values.get(next(
            (key for key in current_values if str(key).strip().upper() == ticker), None
        )))
        if isinstance(raw_value, (bool, np.bool_)):
            raise ValueError("Current market values cannot be boolean.")
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Current market values must be numeric.") from exc
        if not np.isfinite(value) or value < 0:
            raise ValueError("Current market values must be finite and non-negative.")
        rows.append({"Ticker": ticker, "Current Value": value, "Target Weight": weight})
    frame = pd.DataFrame(rows)
    if not np.isclose(float(frame["Target Weight"].sum()), 1.0, atol=1e-5):
        raise ValueError("Optimizer target weights must sum to 100%.")
    if float(frame["Current Value"].sum()) <= 0:
        raise ValueError("Current portfolio value must be positive.")
    return frame


def build_execution_plan(trades: pd.DataFrame, execution_inputs: pd.DataFrame,
                         cash_available: float = 0.0, allow_fractional: bool = False,
                         capital_gains_tax_rate: float = 0.0) -> dict:
    """Size paper orders and optionally estimate positive realized gains tax from supplied average cost basis."""
    if (not isinstance(trades, pd.DataFrame) or trades.columns.has_duplicates
            or not {"Ticker", "Trade Value", "Estimated Cost"}.issubset(trades.columns)):
        raise ValueError("Trades must include unique Ticker, Trade Value and Estimated Cost columns.")
    if trades.empty or trades["Ticker"].isna().any():
        raise ValueError("Trades must contain non-empty, valid ticker rows.")
    trades = trades.copy()
    trades["Ticker"] = trades["Ticker"].astype(str).str.strip().str.upper()
    if trades["Ticker"].eq("").any() or trades["Ticker"].duplicated().any():
        raise ValueError("Trade tickers must be non-empty and unique.")
    for column in ("Trade Value", "Estimated Cost"):
        if trades[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} cannot contain boolean values.")
        trades[column] = pd.to_numeric(trades[column], errors="coerce")
    trade_values = trades[["Trade Value", "Estimated Cost"]].to_numpy(dtype=float)
    if not np.isfinite(trade_values).all() or (trades["Estimated Cost"] < 0).any():
        raise ValueError("Trade values and estimated costs must be finite; costs cannot be negative.")
    if (trades["Estimated Cost"] - trades["Trade Value"].abs() > 1e-8).any():
        raise ValueError("Estimated transaction costs cannot exceed the absolute trade value.")
    if not isinstance(execution_inputs, pd.DataFrame) or execution_inputs.columns.has_duplicates:
        raise ValueError("Execution inputs must be a DataFrame with unique columns.")
    required = {"Ticker", "Market Price", "Current Quantity"}
    if not required.issubset(execution_inputs.columns):
        raise ValueError("Execution inputs require Ticker, Market Price and Current Quantity.")
    if trades["Ticker"].astype(str).str.strip().str.upper().duplicated().any():
        raise ValueError("Trade tickers must be unique.")
    inputs = execution_inputs.copy()
    if inputs["Ticker"].isna().any():
        raise ValueError("Execution input tickers must be non-empty and unique.")
    inputs["Ticker"] = inputs["Ticker"].astype(str).str.strip().str.upper()
    if inputs["Ticker"].eq("").any() or inputs["Ticker"].duplicated().any():
        raise ValueError("Execution input tickers must be non-empty and unique.")
    if set(inputs["Ticker"]) != set(trades["Ticker"].astype(str).str.strip().str.upper()):
        raise ValueError("Execution input symbols must match rebalance trade symbols exactly.")
    for col in ("Market Price", "Current Quantity"):
        if inputs[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{col} cannot contain boolean values.")
        inputs[col] = pd.to_numeric(inputs[col], errors="coerce")
    if inputs[["Market Price", "Current Quantity"]].isna().any().any():
        raise ValueError("Market prices and current quantities must be numeric.")
    if not np.isfinite(inputs[["Market Price", "Current Quantity"]].to_numpy(dtype=float)).all():
        raise ValueError("Market prices and current quantities must be finite.")
    if (inputs["Market Price"] <= 0).any() or (inputs["Current Quantity"] < 0).any():
        raise ValueError("Market prices must be positive and quantities non-negative.")
    if "Lot Size" not in inputs:
        inputs["Lot Size"] = 1.0
    if inputs["Lot Size"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Lot sizes cannot be boolean.")
    inputs["Lot Size"] = pd.to_numeric(inputs["Lot Size"], errors="coerce")
    if inputs["Lot Size"].isna().any() or not np.isfinite(inputs["Lot Size"].to_numpy(dtype=float)).all() or (inputs["Lot Size"] <= 0).any():
        raise ValueError("Lot sizes must be finite and positive.")
    if "Cost Basis" in inputs:
        if inputs["Cost Basis"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError("Cost basis cannot be boolean.")
        raw_basis = inputs["Cost Basis"].copy()
        inputs["Cost Basis"] = pd.to_numeric(raw_basis, errors="coerce")
        invalid_basis = raw_basis.notna() & inputs["Cost Basis"].isna()
        if invalid_basis.any():
            raise ValueError("Cost basis must be numeric when supplied.")
        valid_basis = inputs["Cost Basis"].dropna().to_numpy(dtype=float)
        if not np.isfinite(valid_basis).all() or (valid_basis <= 0).any():
            raise ValueError("Supplied cost basis values must be finite and positive.")
    else:
        inputs["Cost Basis"] = np.nan
    if isinstance(capital_gains_tax_rate, (bool, np.bool_)):
        raise ValueError("Capital gains tax rate cannot be boolean.")
    try:
        capital_gains_tax_rate = float(capital_gains_tax_rate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Capital gains tax rate must be numeric.") from exc
    if not np.isfinite(capital_gains_tax_rate) or not 0 <= capital_gains_tax_rate <= 1:
        raise ValueError("Capital gains tax rate must be between 0 and 1.")
    if isinstance(cash_available, (bool, np.bool_)):
        raise ValueError("Available cash cannot be boolean.")
    try:
        cash_available = float(cash_available)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Available cash must be numeric.") from exc
    if not np.isfinite(cash_available) or cash_available < 0:
        raise ValueError("Available cash must be finite and non-negative.")
    if not isinstance(allow_fractional, (bool, np.bool_)):
        raise ValueError("Fractional-share setting must be boolean.")

    plan = trades.copy()
    plan = plan.merge(inputs, on="Ticker", how="left", validate="one_to_one")
    plan["Planned Quantity"] = 0.0
    plan["Signed Quantity"] = 0.0
    plan["Executable Trade Value"] = 0.0
    plan["Residual Trade Value"] = pd.to_numeric(plan["Trade Value"], errors="coerce")
    plan["Estimated Realized Gain"] = np.nan
    plan["Estimated Capital Gains Tax"] = 0.0
    plan["Execution Status"] = "HOLD"
    # Sells are sized first; their net proceeds can fund subsequent buys.
    def units_for(value, price, lot):
        raw = abs(float(value)) / float(price)
        if allow_fractional:
            return raw
        return np.floor((raw + 1e-12) / float(lot)) * float(lot)

    cash = cash_available
    for idx, row in plan[plan["Trade Value"] < -0.005].iterrows():
        desired = units_for(row["Trade Value"], row["Market Price"], row["Lot Size"])
        qty = min(desired, float(row["Current Quantity"]))
        if not allow_fractional:
            qty = np.floor((qty + 1e-12) / float(row["Lot Size"])) * float(row["Lot Size"])
        value = qty * float(row["Market Price"])
        cost_rate = float(row["Estimated Cost"]) / abs(float(row["Trade Value"])) if abs(float(row["Trade Value"])) > 0 else 0.0
        fee = value * cost_rate
        realized_gain = np.nan
        tax = 0.0
        if qty > 0 and pd.notna(row["Cost Basis"]):
            realized_gain = (float(row["Market Price"]) - float(row["Cost Basis"])) * qty
            tax = max(realized_gain, 0.0) * capital_gains_tax_rate
        cash += value - fee - tax
        plan.loc[idx, ["Planned Quantity", "Signed Quantity", "Executable Trade Value", "Residual Trade Value", "Estimated Realized Gain", "Estimated Capital Gains Tax", "Execution Status"]] = [qty, -qty, -value, float(row["Trade Value"]) + value, realized_gain, tax, "READY" if qty > 0 else "NO EXECUTABLE LOT"]
    for idx, row in plan[plan["Trade Value"] > 0.005].iterrows():
        cost_rate = float(row["Estimated Cost"]) / abs(float(row["Trade Value"])) if abs(float(row["Trade Value"])) > 0 else 0.0
        unit_cost = float(row["Market Price"]) * (1.0 + cost_rate)
        affordable = cash / unit_cost if unit_cost > 0 else 0.0
        desired = units_for(row["Trade Value"], row["Market Price"], row["Lot Size"])
        qty = min(desired, affordable / float(row["Lot Size"]) * float(row["Lot Size"]) if not allow_fractional else affordable)
        if not allow_fractional:
            qty = np.floor((qty + 1e-12) / float(row["Lot Size"])) * float(row["Lot Size"])
        value = qty * float(row["Market Price"])
        fee = value * cost_rate
        cash -= value + fee
        plan.loc[idx, ["Planned Quantity", "Signed Quantity", "Executable Trade Value", "Residual Trade Value", "Execution Status"]] = [qty, qty, value, float(row["Trade Value"]) - value, "READY" if qty > 0 else "CASH / LOT CONSTRAINT"]
    if not np.isfinite(plan[["Planned Quantity", "Signed Quantity", "Executable Trade Value", "Residual Trade Value", "Estimated Capital Gains Tax"]].to_numpy(dtype=float)).all() or not np.isfinite(plan["Estimated Realized Gain"].dropna().to_numpy(dtype=float)).all() or not np.isfinite(cash):
        raise ValueError("Execution sizing produced non-finite values.")
    return {"orders": plan.sort_values("Trade Value", key=lambda s: s.abs(), ascending=False).reset_index(drop=True),
            "summary": {"starting_cash": cash_available, "ending_cash": cash,
                        "buy_value": float(plan.loc[plan["Signed Quantity"] > 0, "Executable Trade Value"].sum()),
                        "sell_value": float(-plan.loc[plan["Signed Quantity"] < 0, "Executable Trade Value"].sum()),
                        "unfilled_trade_value": float(plan["Residual Trade Value"].abs().sum()),
                        "estimated_capital_gains_tax": float(plan["Estimated Capital Gains Tax"].sum()),
                        "capital_gains_tax_rate": float(capital_gains_tax_rate),
                        "cost_basis_coverage": int(plan.loc[plan["Signed Quantity"] < 0, "Cost Basis"].notna().sum()),
                        "sell_orders_with_cost_basis": int(((plan["Signed Quantity"] < 0) & plan["Cost Basis"].notna()).sum()),
                        "ready_orders": int((plan["Execution Status"] == "READY").sum()),
                        "total_orders": int(len(plan)), "fractional_shares": bool(allow_fractional)}}


def portfolio_rebalancing_page():
    st.title("PORTFOLIO REBALANCING ENGINE")
    st.caption("Target-weight rebalancing, trade sizing, turnover, estimated transaction costs and explicit cash reserve. Long-only planning model; no broker execution.")
    template = pd.DataFrame({"Ticker":["BBCA.JK","TLKM.JK","ASII.JK","SPY"],
                             "Current Value":[40000000,25000000,20000000,15000000],
                             "Target Weight":[0.35,0.25,0.20,0.20]})
    optimizer_weights = st.session_state.get("ulil_optimizer_handoff_weights")
    optimizer_strategy = st.session_state.get("ulil_optimizer_handoff_strategy", "Selected optimizer strategy")
    if isinstance(optimizer_weights, dict) and optimizer_weights:
        with st.expander("DIRECT HANDOFF FROM INSTITUTIONAL PORTFOLIO OPTIMIZER", expanded=True):
            st.caption(f"Target allocation source: {optimizer_strategy}. Enter the current market value for each optimizer asset; the target weights are transferred automatically.")
            current_values = {}
            symbols = list(optimizer_weights)
            cols = st.columns(min(3, len(symbols)))
            for index, symbol in enumerate(symbols):
                with cols[index % len(cols)]:
                    current_values[symbol] = st.number_input(
                        f"{symbol} current value", min_value=0.0, value=0.0,
                        step=100000.0, key=f"ulil_optimizer_rebalance_value_{symbol}"
                    )
            if st.button("LOAD OPTIMIZER TARGET INTO REBALANCER", type="primary", use_container_width=True):
                try:
                    st.session_state["ulil_rebalance_optimizer_input"] = build_optimizer_rebalance_input(
                        optimizer_weights, current_values
                    )
                    st.session_state.pop("ulil_rebalance_result", None)
                    st.success("Optimizer target weights loaded. Review the holdings table and calculate the rebalance.")
                except (ValueError, TypeError) as exc:
                    st.error(str(exc))
    optimizer_frame = st.session_state.get("ulil_rebalance_optimizer_input")
    default_frame = optimizer_frame.copy() if isinstance(optimizer_frame, pd.DataFrame) else template
    st.download_button("DOWNLOAD HOLDINGS TEMPLATE", default_frame.to_csv(index=False).encode(),
                       "ulil_rebalancing_template.csv", "text/csv")
    upload = st.file_uploader("Upload portfolio holdings CSV (optional; overrides optimizer handoff)", type=["csv"], key="ulil_rebalance_csv")
    if upload is None:
        if optimizer_frame is not None:
            st.info("Using the optimizer allocation transferred in this session. Upload a CSV only if you want to override it.")
        else:
            st.info("CSV must contain Ticker, Current Value, Target Weight. Target Weight can be decimal (0.25) and must total 1.00.")
        frame = default_frame
    else:
        try:
            frame = pd.read_csv(upload)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            return
    with st.form("ulil_rebalance_form"):
        a,b,c = st.columns(3)
        with a: costs = st.number_input("Transaction cost (bps)", min_value=0.0, max_value=5000.0, value=10.0, step=1.0)
        with b: min_trade = st.number_input("Minimum trade value", min_value=0.0, value=0.0, step=100000.0)
        with c: drift = st.number_input("Minimum weight drift (percentage points)", min_value=0.0, max_value=100.0, value=0.0, step=0.25)
        cash_reserve = st.number_input("Cash reserve (% of portfolio)", min_value=0.0, max_value=99.0, value=0.0, step=1.0)
        submitted = st.form_submit_button("CALCULATE REBALANCING", type="primary", use_container_width=True)
    if submitted:
        try:
            st.session_state["ulil_rebalance_result"] = calculate_rebalance(frame, costs, min_trade, drift, cash_reserve)
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
    result = st.session_state.get("ulil_rebalance_result")
    if result:
        s = result["summary"]
        cols = st.columns(5)
        for col, (label, val) in zip(cols, [
            ("PORTFOLIO VALUE", f'{s["portfolio_value"]:,.0f}'),
            ("BUY ORDERS", f'{s["buys"]:,.0f}'),
            ("SELL ORDERS", f'{s["sells"]:,.0f}'),
            ("ONE-WAY TURNOVER", f'{s["one_way_turnover"]*100:.2f}%'),
            ("EST. COST", f'{s["estimated_cost"]:,.0f}')
        ]):
            col.metric(label, val)
        st.info(f"Investable target: {s['investable_value']:,.0f} | Reserved cash: {s['cash_reserve']:,.0f} ({s['cash_reserve_pct']:.1f}%) | Estimated post-cost portfolio value: {s['post_cost_value']:,.0f}")
        table = result["trades"]
        st.subheader("Target vs current allocation")
        st.dataframe(table, use_container_width=True, hide_index=True)
        chart = table.melt(id_vars="Ticker", value_vars=["Current Weight","Target Weight"], var_name="Allocation", value_name="Weight")
        st.plotly_chart(px.bar(chart, x="Ticker", y="Weight", color="Allocation", barmode="group",
                               title="Current and target weights", labels={"Weight":"Portfolio weight"}), use_container_width=True)
        st.download_button("EXPORT REBALANCING ORDERS CSV", table.to_csv(index=False).encode(),
                           "ulil_rebalancing_orders.csv", "text/csv")

        st.subheader("Lot-aware paper execution sizing")
        st.caption("Upload current market prices and held quantities to size units, enforce lot sizes and constrain buys to available cash. Optional Cost Basis is average cost per unit; a user-entered tax assumption estimates tax only on positive realized gains. This creates a paper plan, not a tax filing or order.")
        exec_upload = st.file_uploader("Execution inputs CSV", type=["csv"], key="ulil_rebalance_execution_csv")
        if exec_upload is not None:
            try:
                exec_inputs = pd.read_csv(exec_upload)
                with st.form("ulil_rebalance_execution_form"):
                    available_cash = st.number_input("Additional available cash", min_value=0.0, value=0.0, step=100000.0)
                    fractional = st.checkbox("Allow fractional units", value=False)
                    tax_rate_pct = st.number_input("Estimated capital-gains tax rate (%)", min_value=0.0, max_value=100.0, value=0.0, step=1.0,
                                                   help="Applied only to positive realized gains for sell quantities with supplied Cost Basis.")
                    size_submitted = st.form_submit_button("BUILD PAPER EXECUTION PLAN", type="primary")
                if size_submitted:
                    try:
                        sized = build_execution_plan(table, exec_inputs, available_cash, fractional, tax_rate_pct / 100.0)
                        st.session_state["ulil_rebalance_execution_plan"] = sized
                    except (ValueError, TypeError) as exc:
                        st.error(str(exc))
                sized = st.session_state.get("ulil_rebalance_execution_plan")
                if sized:
                    summary = sized["summary"]
                    k = st.columns(4)
                    k[0].metric("READY ORDERS", f'{summary["ready_orders"]}/{summary["total_orders"]}')
                    k[1].metric("UNFILLED VALUE", f'{summary["unfilled_trade_value"]:,.2f}')
                    k[2].metric("ENDING CASH", f'{summary["ending_cash"]:,.2f}')
                    k[3].metric("EST. GAINS TAX", f'{summary["estimated_capital_gains_tax"]:,.2f}')
                    st.caption(f'Cost-basis coverage: {summary["sell_orders_with_cost_basis"]} sell orders. Tax is an estimate on positive realized gains only; missing cost basis is not imputed.')
                    st.dataframe(sized["orders"], use_container_width=True, hide_index=True)
                    st.download_button("EXPORT PAPER EXECUTION PLAN CSV", sized["orders"].to_csv(index=False).encode("utf-8"),
                                       "ulil_paper_execution_plan.csv", "text/csv")
            except Exception as exc:
                st.error(f"Could not read execution inputs: {exc}")

        st.caption("Trade values are target minus current market values before estimated costs. Cash reserve is carved out of total current portfolio value before distributing target weights across listed assets. Minimum trade/drift filters can leave the final portfolio away from target. Costs are a flat user assumption; no taxes, market impact, FX, fractional-share constraints, cash reserve, settlement, lot sizes or broker routing are modeled. This does not place orders.")

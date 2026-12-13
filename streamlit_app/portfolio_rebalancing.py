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


def portfolio_rebalancing_page():
    st.title("PORTFOLIO REBALANCING ENGINE")
    st.caption("Target-weight rebalancing, trade sizing, turnover, estimated transaction costs and explicit cash reserve. Long-only planning model; no broker execution.")
    template = pd.DataFrame({"Ticker":["BBCA.JK","TLKM.JK","ASII.JK","SPY"],
                             "Current Value":[40000000,25000000,20000000,15000000],
                             "Target Weight":[0.35,0.25,0.20,0.20]})
    st.download_button("DOWNLOAD HOLDINGS TEMPLATE", template.to_csv(index=False).encode(),
                       "ulil_rebalancing_template.csv", "text/csv")
    upload = st.file_uploader("Upload portfolio holdings CSV", type=["csv"], key="ulil_rebalance_csv")
    if upload is None:
        st.info("CSV must contain Ticker, Current Value, Target Weight. Target Weight can be decimal (0.25) and must total 1.00.")
        frame = template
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
        st.caption("Trade values are target minus current market values before estimated costs. Cash reserve is carved out of total current portfolio value before distributing target weights across listed assets. Minimum trade/drift filters can leave the final portfolio away from target. Costs are a flat user assumption; no taxes, market impact, FX, fractional-share constraints, cash reserve, settlement, lot sizes or broker routing are modeled. This does not place orders.")

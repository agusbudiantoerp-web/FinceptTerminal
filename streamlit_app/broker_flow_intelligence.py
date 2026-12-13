from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


REQUIRED = ["Date", "Ticker", "Broker", "Buy Value", "Sell Value"]


def normalize_broker_flow(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize broker-flow CSV data without fabricating unavailable flow."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Broker-flow file must be a non-empty DataFrame.")
    data = frame.copy()
    data.columns = [str(c).strip() for c in data.columns]
    if data.columns.has_duplicates:
        raise ValueError("Broker-flow columns must be unique after trimming.")
    missing = [name for name in REQUIRED if name not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if data[["Ticker", "Broker"]].isna().any().any():
        raise ValueError("Ticker and Broker must be populated.")
    for col in ["Buy Value", "Sell Value"]:
        if data[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{col} must not contain boolean values.")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Ticker"] = data["Ticker"].astype(str).str.strip().str.upper()
    data["Broker"] = data["Broker"].astype(str).str.strip().str.upper()
    if data["Ticker"].eq("").any() or data["Broker"].eq("").any():
        raise ValueError("Ticker and Broker must be non-empty.")
    for col in ["Buy Value", "Sell Value"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if "Foreign Buy Value" not in data:
        data["Foreign Buy Value"] = np.nan
    if "Foreign Sell Value" not in data:
        data["Foreign Sell Value"] = np.nan
    for col in ["Foreign Buy Value", "Foreign Sell Value"]:
        if data[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{col} must not contain boolean values.")
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data[["Date", "Ticker", "Broker", "Buy Value", "Sell Value"]].isna().any().any():
        raise ValueError("Date, Ticker, Broker, Buy Value and Sell Value must be valid and non-empty.")
    if (data[["Buy Value", "Sell Value"]] < 0).any().any():
        raise ValueError("Buy and sell values cannot be negative.")
    if not np.isfinite(data[["Buy Value", "Sell Value"]].to_numpy(dtype=float)).all():
        raise ValueError("Buy and sell values must be finite.")
    foreign_values = data[["Foreign Buy Value", "Foreign Sell Value"]].to_numpy(dtype=float)
    if np.isinf(foreign_values).any():
        raise ValueError("Foreign buy and sell values must be finite when supplied.")
    foreign_pair = data[["Foreign Buy Value", "Foreign Sell Value"]]
    one_sided_foreign = foreign_pair.notna().any(axis=1) & ~foreign_pair.notna().all(axis=1)
    if one_sided_foreign.any():
        raise ValueError("Foreign buy and sell values must be supplied together for each record.")
    if (foreign_pair.dropna() < 0).any().any():
        raise ValueError("Foreign buy and sell values cannot be negative.")
    data["Net Value"] = data["Buy Value"] - data["Sell Value"]
    data["Foreign Net Value"] = data["Foreign Buy Value"] - data["Foreign Sell Value"]
    derived = data[["Net Value", "Foreign Net Value"]].to_numpy(dtype=float)
    if not np.isfinite(derived[:, 0]).all() or np.isinf(derived[:, 1]).any():
        raise ValueError("Broker-flow net value calculation overflowed.")
    data["Date"] = data["Date"].dt.normalize()
    return data.sort_values(["Date", "Ticker", "Broker"]).reset_index(drop=True)


def summarize_broker_flow(data: pd.DataFrame, group: str) -> pd.DataFrame:
    if group not in {"Ticker", "Broker", "Date"}:
        raise ValueError("Unsupported broker-flow grouping.")
    required = {group, "Buy Value", "Sell Value", "Net Value",
                "Foreign Buy Value", "Foreign Sell Value", "Foreign Net Value"}
    if not isinstance(data, pd.DataFrame) or data.empty or data.columns.has_duplicates:
        raise ValueError("Broker-flow summary requires a non-empty DataFrame with unique columns.")
    if not required.issubset(data.columns):
        raise ValueError("Broker-flow summary is missing required normalized fields.")
    numeric = ["Buy Value", "Sell Value", "Net Value", "Foreign Buy Value",
               "Foreign Sell Value", "Foreign Net Value"]
    if data[numeric].apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_)))).any().any():
        raise ValueError("Broker-flow summary numeric fields must not be boolean.")
    numeric_data = data[numeric].apply(pd.to_numeric, errors="coerce")
    required_numeric = ["Buy Value", "Sell Value", "Net Value"]
    if numeric_data[required_numeric].isna().any().any():
        raise ValueError("Broker-flow summary contains missing or non-numeric required values.")
    required_values = numeric_data[required_numeric].to_numpy(dtype=float)
    if not np.isfinite(required_values).all():
        raise ValueError("Broker-flow summary required values must be finite.")
    if (numeric_data[["Buy Value", "Sell Value"]] < 0).any().any():
        raise ValueError("Broker-flow summary buy and sell values cannot be negative.")
    foreign_values = numeric_data[["Foreign Buy Value", "Foreign Sell Value", "Foreign Net Value"]].to_numpy(dtype=float)
    if np.isinf(foreign_values).any():
        raise ValueError("Broker-flow summary foreign values must be finite when supplied.")
    if not np.allclose(
        numeric_data["Net Value"].to_numpy(dtype=float),
        (numeric_data["Buy Value"] - numeric_data["Sell Value"]).to_numpy(dtype=float),
        rtol=1e-9, atol=1e-8,
    ):
        raise ValueError("Broker-flow summary net values do not reconcile to buy minus sell.")
    foreign_pair = numeric_data[["Foreign Buy Value", "Foreign Sell Value"]]
    pair_present = foreign_pair.notna().all(axis=1)
    pair_absent = foreign_pair.isna().all(axis=1)
    if not (pair_present | pair_absent).all():
        raise ValueError("Broker-flow summary foreign buy and sell values must be supplied together.")
    expected_foreign_net = foreign_pair["Foreign Buy Value"] - foreign_pair["Foreign Sell Value"]
    actual_foreign_net = numeric_data["Foreign Net Value"]
    if not np.allclose(
        actual_foreign_net[pair_present].to_numpy(dtype=float),
        expected_foreign_net[pair_present].to_numpy(dtype=float),
        rtol=1e-9, atol=1e-8,
    ) or actual_foreign_net[pair_absent].notna().any():
        raise ValueError("Broker-flow summary foreign net values do not reconcile.")
    clean_data = data.copy()
    clean_data[numeric] = numeric_data
    grouped = clean_data.groupby(group, dropna=False)
    result = grouped.agg(
        Buy_Value=("Buy Value", "sum"),
        Sell_Value=("Sell Value", "sum"),
        Net_Value=("Net Value", "sum"),
        Records=("Net Value", "size"),
    ).reset_index()
    # Preserve unavailable foreign-flow coverage: pandas' default sum turns an
    # all-NaN group into zero, which would falsely imply reported zero activity.
    foreign = grouped.agg(
        Foreign_Buy_Value=("Foreign Buy Value", lambda values: values.sum(min_count=1)),
        Foreign_Sell_Value=("Foreign Sell Value", lambda values: values.sum(min_count=1)),
        Foreign_Net_Value=("Foreign Net Value", lambda values: values.sum(min_count=1)),
        Foreign_Records=("Foreign Buy Value", "count"),
    ).reset_index()
    result = result.merge(foreign, on=group, how="left", validate="one_to_one")
    result["Foreign_Coverage_%"] = result["Foreign_Records"] / result["Records"] * 100.0
    aggregate_values = result[["Buy_Value", "Sell_Value", "Net_Value", "Foreign_Buy_Value",
                               "Foreign_Sell_Value", "Foreign_Net_Value"]].to_numpy(dtype=float)
    if not np.isfinite(aggregate_values[:, :3]).all() or np.isinf(aggregate_values[:, 3:]).any():
        raise ValueError("Broker-flow aggregation overflowed.")
    return result.sort_values("Net_Value", ascending=False).reset_index(drop=True)


def broker_flow_intelligence_page() -> None:
    st.title("BROKER & FOREIGN FLOW INTELLIGENCE")
    st.caption("Analyze broker-summary CSV exports from a trusted exchange, broker or data vendor. No broker flow feed is assumed to be connected.")
    st.download_button("DOWNLOAD CSV TEMPLATE",
        "Date,Ticker,Broker,Buy Value,Sell Value,Foreign Buy Value,Foreign Sell Value\n2026-12-01,BBCA,YP,1250000000,950000000,500000000,300000000\n".encode(),
        "ulil_broker_flow_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload broker summary CSV", type=["csv"], key="broker_flow_upload")
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            normalized = normalize_broker_flow(raw)
            st.session_state["ulil_broker_flow_data"] = normalized
            st.success(f"Validated {len(normalized):,} broker-flow records.")
        except Exception as exc:
            st.error(f"CSV validation failed: {exc}")
    data = st.session_state.get("ulil_broker_flow_data", pd.DataFrame())
    if data.empty:
        st.info("Upload a broker-summary CSV to calculate net buy/sell, broker concentration and reported foreign flow.")
        return
    start = st.date_input("Start date", data["Date"].min().date(), key="broker_flow_start")
    end = st.date_input("End date", data["Date"].max().date(), key="broker_flow_end")
    tickers = sorted(data["Ticker"].unique())
    chosen = st.multiselect("Ticker filter", tickers, default=tickers, key="broker_flow_tickers")
    view = data[(data["Date"].dt.date >= start) & (data["Date"].dt.date <= end) & data["Ticker"].isin(chosen)]
    if view.empty:
        st.warning("No records match the selected filters.")
        return
    net = float(view["Net Value"].sum())
    foreign = view["Foreign Net Value"].sum(min_count=1)
    a, b, c, d = st.columns(4)
    a.metric("NET BUY / SELL", f"{net:,.0f}")
    a.caption("Provider file currency / unit")
    b.metric("FOREIGN NET FLOW", f"{foreign:,.0f}" if pd.notna(foreign) else "Not supplied")
    c.metric("BROKERS", view["Broker"].nunique())
    d.metric("RECORDS", len(view))
    st.subheader("Issuer flow ranking")
    issuer = summarize_broker_flow(view, "Ticker")
    st.dataframe(issuer, use_container_width=True, hide_index=True)
    st.subheader("Broker accumulation / distribution")
    broker = summarize_broker_flow(view, "Broker")
    st.dataframe(broker, use_container_width=True, hide_index=True)
    st.subheader("Daily net flow")
    daily = summarize_broker_flow(view, "Date")
    st.line_chart(daily.set_index("Date")[["Net_Value", "Foreign_Net_Value"]])
    st.download_button("EXPORT FILTERED BROKER FLOW CSV", view.to_csv(index=False).encode("utf-8"),
                       "ulil_broker_foreign_flow.csv", "text/csv")
    st.warning("Net broker flow is a summary of uploaded records, not proof of beneficial ownership or investor intent. Foreign flow is calculated only when both foreign buy and sell values are supplied. Validate broker-code definitions, value units, currency, corrections, and source coverage before interpretation.")

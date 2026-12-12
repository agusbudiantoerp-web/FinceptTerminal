from __future__ import annotations

import pandas as pd
import streamlit as st

REQUIRED = ["Order ID", "Symbol", "Side", "Quantity", "Price"]


def normalize_trades(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{source}: kolom wajib tidak tersedia: {', '.join(missing)}")
    data = frame.copy()
    data["Order ID"] = data["Order ID"].astype(str).str.strip()
    data["Symbol"] = data["Symbol"].astype(str).str.strip().str.upper()
    data["Side"] = data["Side"].astype(str).str.strip().str.upper()
    for col in ["Quantity", "Price"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data[["Order ID", "Symbol", "Side", "Quantity", "Price"]].isna().any().any():
        raise ValueError(f"{source}: terdapat nilai kosong atau numerik tidak valid.")
    if (data["Order ID"].eq("") | data["Symbol"].eq("")).any():
        raise ValueError(f"{source}: Order ID dan Symbol tidak boleh kosong.")
    if not data["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError(f"{source}: Side hanya boleh BUY atau SELL.")
    numeric = data[["Quantity", "Price"]].to_numpy(dtype=float)
    import numpy as np
    if not np.isfinite(numeric).all():
        raise ValueError(f"{source}: Quantity dan Price harus finite.")
    if (data[["Quantity", "Price"]] <= 0).any().any():
        raise ValueError(f"{source}: Quantity dan Price harus positif.")
    data["Notional"] = data["Quantity"] * data["Price"]
    if not np.isfinite(data["Notional"].to_numpy(dtype=float)).all():
        raise ValueError(f"{source}: nilai notional overflow atau tidak finite.")
    return data


def aggregate_trades(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    data = normalize_trades(frame, source)
    grouped = data.groupby(["Order ID", "Symbol", "Side"], as_index=False).agg(**{
        "Quantity": ("Quantity", "sum"),
        "Notional": ("Notional", "sum"),
        "Fill Count": ("Quantity", "size"),
    })
    import numpy as np
    grouped["Average Price"] = grouped["Notional"] / grouped["Quantity"]
    if not np.isfinite(grouped[["Quantity", "Notional", "Average Price"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{source}: agregasi transaksi menghasilkan nilai tidak finite.")
    return grouped


def reconcile_trades(broker: pd.DataFrame, ledger: pd.DataFrame,
                     quantity_tolerance: float = 1e-6,
                     price_tolerance_bps: float = 5.0) -> pd.DataFrame:
    import numpy as np
    try:
        quantity_tolerance = float(quantity_tolerance)
        price_tolerance_bps = float(price_tolerance_bps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Tolerance harus numerik dan finite.") from exc
    if (not np.isfinite(quantity_tolerance) or not np.isfinite(price_tolerance_bps)
            or quantity_tolerance < 0 or price_tolerance_bps < 0):
        raise ValueError("Tolerance harus finite dan tidak boleh negatif.")
    b = aggregate_trades(broker, "Broker")
    l = aggregate_trades(ledger, "Portfolio ledger")
    keys = ["Order ID", "Symbol", "Side"]
    merged = b.merge(l, on=keys, how="outer", suffixes=(" Broker", " Ledger"), indicator=True)
    rows = []
    for _, row in merged.iterrows():
        broker_qty = float(row["Quantity Broker"]) if pd.notna(row.get("Quantity Broker")) else 0.0
        ledger_qty = float(row["Quantity Ledger"]) if pd.notna(row.get("Quantity Ledger")) else 0.0
        broker_price = float(row["Average Price Broker"]) if pd.notna(row.get("Average Price Broker")) else None
        ledger_price = float(row["Average Price Ledger"]) if pd.notna(row.get("Average Price Ledger")) else None
        if row["_merge"] == "left_only":
            status = "BROKER_ONLY"
        elif row["_merge"] == "right_only":
            status = "LEDGER_ONLY"
        elif abs(broker_qty - ledger_qty) > quantity_tolerance:
            status = "QTY_MISMATCH"
        else:
            denominator = max(abs(ledger_price or 0), 1e-12)
            divergence_bps = abs((broker_price or 0) - (ledger_price or 0)) / denominator * 10000
            status = "PRICE_MISMATCH" if divergence_bps > price_tolerance_bps else "MATCHED"
        divergence = None
        if broker_price is not None and ledger_price is not None and ledger_price:
            divergence = (broker_price - ledger_price) / ledger_price * 10000
        rows.append({
            "Order ID": row["Order ID"], "Symbol": row["Symbol"], "Side": row["Side"],
            "Broker Qty": broker_qty, "Ledger Qty": ledger_qty,
            "Qty Difference": broker_qty - ledger_qty,
            "Broker Avg Price": broker_price, "Ledger Avg Price": ledger_price,
            "Price Difference (bps)": divergence, "Status": status,
        })
    return pd.DataFrame(rows).sort_values(["Status", "Order ID"]).reset_index(drop=True)


def trade_reconciliation_page() -> None:
    try:
        from .portfolio_ledger import account_snapshot, list_accounts
    except ImportError:
        from portfolio_ledger import account_snapshot, list_accounts
    st.title("TRADE RECONCILIATION")
    st.caption("Match imported broker executions against the selected Ulil paper portfolio ledger; exceptions are surfaced, not silently adjusted.")
    accounts = list_accounts()
    selected = st.selectbox("Portfolio account", [a["account_id"] for a in accounts],
        format_func=lambda x: next((f'{a["account_id"]} · {a["account_name"]}' for a in accounts if a["account_id"] == x), x))
    snap = account_snapshot(selected)
    ledger = pd.DataFrame(snap["transactions"])
    if not ledger.empty:
        ledger = ledger[ledger["side"].isin(["BUY", "SELL"])].copy()
        ledger = ledger.rename(columns={"order_id":"Order ID","symbol":"Symbol","side":"Side",
                                        "quantity":"Quantity","price":"Price"})
    st.download_button("DOWNLOAD LEDGER RECON TEMPLATE",
        pd.DataFrame(columns=REQUIRED).to_csv(index=False).encode(),
        "broker_execution_reconciliation_template.csv","text/csv")
    upload = st.file_uploader("Broker execution CSV", type=["csv"], key="ulil_broker_recon_upload")
    if upload is not None:
        try:
            broker = pd.read_csv(upload)
            if ledger.empty:
                st.warning("Belum ada transaksi pada portfolio account ini.")
            else:
                result = reconcile_trades(broker, ledger)
                counts = result["Status"].value_counts()
                a,b,c = st.columns(3)
                a.metric("Matched", int(counts.get("MATCHED",0)))
                b.metric("Exceptions", int((result["Status"]!="MATCHED").sum()))
                c.metric("Rows checked", len(result))
                st.dataframe(result,use_container_width=True,hide_index=True)
                st.download_button("EXPORT RECONCILIATION CSV",result.to_csv(index=False).encode(),
                                   "ulil_trade_reconciliation.csv","text/csv")
        except (ValueError, KeyError, pd.errors.ParserError) as exc:
            st.error(str(exc))
    st.caption("Reconciliation is a comparison of supplied CSV data and local paper records, not confirmation from a custodian, exchange or broker.")

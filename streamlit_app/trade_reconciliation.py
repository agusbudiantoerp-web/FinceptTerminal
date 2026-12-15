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
            "Broker Notional": float(row["Notional Broker"]) if pd.notna(row.get("Notional Broker")) else 0.0,
            "Ledger Notional": float(row["Notional Ledger"]) if pd.notna(row.get("Notional Ledger")) else 0.0,
            "Notional Difference": (float(row["Notional Broker"]) if pd.notna(row.get("Notional Broker")) else 0.0) - (float(row["Notional Ledger"]) if pd.notna(row.get("Notional Ledger")) else 0.0),
            "Broker Avg Price": broker_price, "Ledger Avg Price": ledger_price,
            "Price Difference (bps)": divergence, "Status": status,
        })
    return pd.DataFrame(rows).sort_values(["Status", "Order ID"]).reset_index(drop=True)



def summarize_reconciliation(result: pd.DataFrame) -> dict[str, float | int]:
    """Return additive, currency-preserving reconciliation control totals."""
    required = {"Status", "Broker Notional", "Ledger Notional", "Qty Difference"}
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"Hasil rekonsiliasi tidak memiliki kolom: {', '.join(missing)}")
    if result.empty:
        return {
            "rows_checked": 0, "matched": 0, "exceptions": 0,
            "match_rate_pct": 0.0, "broker_notional": 0.0,
            "ledger_notional": 0.0, "absolute_notional_difference": 0.0,
            "absolute_quantity_difference": 0.0, "exception_notional": 0.0,
        }
    import numpy as np
    numeric = result[["Broker Notional", "Ledger Notional", "Qty Difference"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Control total rekonsiliasi harus finite.")
    matched = int(result["Status"].eq("MATCHED").sum())
    exceptions = int(len(result) - matched)
    broker_total = float(result["Broker Notional"].sum())
    ledger_total = float(result["Ledger Notional"].sum())
    exception_notional = float(result.loc[result["Status"].ne("MATCHED"), ["Broker Notional", "Ledger Notional"]].sum().sum())
    values = [broker_total, ledger_total, exception_notional]
    if not np.isfinite(values).all():
        raise ValueError("Agregasi control total menghasilkan nilai tidak finite.")
    return {
        "rows_checked": int(len(result)), "matched": matched,
        "exceptions": exceptions, "match_rate_pct": matched / len(result) * 100.0,
        "broker_notional": broker_total, "ledger_notional": ledger_total,
        "absolute_notional_difference": abs(broker_total - ledger_total),
        "absolute_quantity_difference": float(result["Qty Difference"].abs().sum()),
        "exception_notional": exception_notional,
    }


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
                summary = summarize_reconciliation(result)
                a,b,c,d = st.columns(4)
                a.metric("Matched", summary["matched"])
                b.metric("Exceptions", summary["exceptions"])
                c.metric("Match rate", f"{summary['match_rate_pct']:.1f}%")
                d.metric("Exception notional", f"{summary['exception_notional']:,.2f}")
                st.caption(f"Broker notional: {summary['broker_notional']:,.2f} · Ledger notional: {summary['ledger_notional']:,.2f} · Absolute net notional difference: {summary['absolute_notional_difference']:,.2f}")
                st.dataframe(result,use_container_width=True,hide_index=True)
                st.download_button("EXPORT RECONCILIATION CSV",result.to_csv(index=False).encode(),
                                   "ulil_trade_reconciliation.csv","text/csv")
        except (ValueError, KeyError, pd.errors.ParserError) as exc:
            st.error(str(exc))
    st.caption("Reconciliation is a comparison of supplied CSV data and local paper records, not confirmation from a custodian, exchange or broker.")

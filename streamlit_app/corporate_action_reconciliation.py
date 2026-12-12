from __future__ import annotations

import math
import pandas as pd
import streamlit as st

REQUIRED = ["Reference", "Symbol", "Expected Quantity Delta", "Expected Cash Delta"]
SIDE_SIGN = {
    "BUY": 1.0, "SELL": -1.0, "MERGER_IN": 1.0, "MERGER_OUT": -1.0,
    "SPIN_OFF_IN": 1.0, "SPIN_OFF_OUT": -1.0, "RIGHTS_SUBSCRIPTION": 1.0,
}


def normalize_register(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"Kolom register wajib hilang: {', '.join(missing)}")
    data = frame[REQUIRED].copy()
    data["Reference"] = data["Reference"].astype(str).str.strip()
    data["Symbol"] = data["Symbol"].astype(str).str.strip().str.upper()
    for col in ["Expected Quantity Delta", "Expected Cash Delta"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any() or not data[col].map(math.isfinite).all():
            raise ValueError(f"{col} harus numerik dan finite.")
    if data["Reference"].eq("").any() or data["Symbol"].eq("").any():
        raise ValueError("Reference dan Symbol tidak boleh kosong.")
    if data.duplicated(["Reference", "Symbol"]).any():
        raise ValueError("Setiap kombinasi Reference + Symbol hanya boleh satu baris; gabungkan baris terlebih dahulu.")
    return data


def reconcile_corporate_actions(register: pd.DataFrame, transactions: pd.DataFrame,
                                quantity_tolerance: float = 1e-6,
                                cash_tolerance: float = 0.01) -> pd.DataFrame:
    if quantity_tolerance < 0 or cash_tolerance < 0:
        raise ValueError("Tolerance tidak boleh negatif.")
    expected = normalize_register(register)
    tx = transactions.copy()
    needed = {"order_id", "symbol", "side", "quantity", "cash_delta"}
    if not needed.issubset(tx.columns):
        raise ValueError(f"Ledger transactions harus memiliki kolom: {', '.join(sorted(needed))}.")
    tx["order_id"] = tx["order_id"].astype(str).str.strip()
    tx["symbol"] = tx["symbol"].astype(str).str.strip().str.upper()
    tx["side"] = tx["side"].astype(str).str.upper()
    tx["quantity"] = pd.to_numeric(tx["quantity"], errors="coerce").fillna(0.0)
    tx["cash_delta"] = pd.to_numeric(tx["cash_delta"], errors="coerce").fillna(0.0)
    tx["Signed Quantity"] = tx.apply(
        lambda r: r["quantity"] * SIDE_SIGN.get(r["side"], 0.0), axis=1
    )
    actual = tx.groupby(["order_id", "symbol"], as_index=False).agg(
        **{"Actual Quantity Delta": ("Signed Quantity", "sum"),
           "Actual Cash Delta": ("cash_delta", "sum"),
           "Ledger Rows": ("side", "size")}
    )
    merged = expected.merge(actual, left_on=["Reference", "Symbol"],
                            right_on=["order_id", "symbol"], how="outer", indicator=True)
    rows = []
    for _, r in merged.iterrows():
        ref = r.get("Reference") if pd.notna(r.get("Reference")) else r.get("order_id")
        symbol = r.get("Symbol") if pd.notna(r.get("Symbol")) else r.get("symbol")
        eq = float(r["Expected Quantity Delta"]) if pd.notna(r.get("Expected Quantity Delta")) else 0.0
        ec = float(r["Expected Cash Delta"]) if pd.notna(r.get("Expected Cash Delta")) else 0.0
        aq = float(r["Actual Quantity Delta"]) if pd.notna(r.get("Actual Quantity Delta")) else 0.0
        ac = float(r["Actual Cash Delta"]) if pd.notna(r.get("Actual Cash Delta")) else 0.0
        if r["_merge"] == "left_only":
            status = "MISSING_LEDGER_EVENT"
        elif r["_merge"] == "right_only":
            status = "UNREGISTERED_LEDGER_EVENT"
        elif abs(eq-aq) > quantity_tolerance or abs(ec-ac) > cash_tolerance:
            status = "QUANTITY_OR_CASH_MISMATCH"
        else:
            status = "MATCHED"
        rows.append({
            "Reference": ref, "Symbol": symbol,
            "Expected Quantity Delta": eq, "Actual Quantity Delta": aq,
            "Quantity Difference": aq-eq,
            "Expected Cash Delta": ec, "Actual Cash Delta": ac,
            "Cash Difference": ac-ec,
            "Ledger Rows": int(r["Ledger Rows"]) if pd.notna(r.get("Ledger Rows")) else 0,
            "Status": status,
        })
    if not rows:
        return pd.DataFrame(columns=["Reference", "Symbol", "Expected Quantity Delta",
            "Actual Quantity Delta", "Quantity Difference", "Expected Cash Delta",
            "Actual Cash Delta", "Cash Difference", "Ledger Rows", "Status"])
    return pd.DataFrame(rows).sort_values(["Status", "Reference", "Symbol"]).reset_index(drop=True)


def corporate_action_reconciliation_page() -> None:
    from portfolio_ledger import account_snapshot, list_accounts
    st.title("CORPORATE ACTION RECONCILIATION ENGINE")
    st.caption("Reconcile an independently maintained corporate-action register against posted portfolio-ledger event transactions.")
    accounts = list_accounts()
    selected = st.selectbox("Portfolio account", [a["account_id"] for a in accounts],
        format_func=lambda x: next((f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}'
                                   for a in accounts if a["account_id"] == x), x))
    snapshot = account_snapshot(selected)
    template = pd.DataFrame(columns=REQUIRED)
    st.download_button("DOWNLOAD CORPORATE ACTION REGISTER TEMPLATE",
        template.to_csv(index=False).encode(), "ulil_corporate_action_register_template.csv", "text/csv")
    upload = st.file_uploader("Official corporate-action register CSV", type=["csv"],
                              key="ulil_ca_recon_upload")
    if upload is not None:
        try:
            register = pd.read_csv(upload)
            result = reconcile_corporate_actions(register, pd.DataFrame(snapshot["transactions"]))
            counts = result["Status"].value_counts() if not result.empty else {}
            a, b, c, d = st.columns(4)
            a.metric("Matched", int(counts.get("MATCHED", 0)))
            b.metric("Exceptions", int(len(result)-counts.get("MATCHED", 0)))
            c.metric("Missing ledger", int(counts.get("MISSING_LEDGER_EVENT", 0)))
            d.metric("Unregistered ledger", int(counts.get("UNREGISTERED_LEDGER_EVENT", 0)))
            st.dataframe(result, use_container_width=True, hide_index=True)
            st.download_button("EXPORT CORPORATE ACTION RECONCILIATION",
                result.to_csv(index=False).encode(), "ulil_corporate_action_reconciliation.csv", "text/csv")
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(str(exc))
    else:
        st.info("Upload register resmi berisi reference event, symbol, perubahan jumlah saham, dan perubahan cash.")
    st.caption("Reconciliation is read-only. Quantity signs are derived only for recognized ledger sides; unknown side types contribute zero quantity. Match references to ledger order_id. This does not verify issuer announcements, entitlement, tax, FX or settlement.")

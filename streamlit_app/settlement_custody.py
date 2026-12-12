from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

TRADE_FIELDS = ["Trade Ref", "Account", "Settle Date", "Symbol", "Side", "Quantity", "Price", "Currency", "Net Amount"]
CUSTODY_FIELDS = ["Trade Ref", "Account", "Settle Date", "Symbol", "Side", "Quantity", "Price", "Currency", "Net Amount", "Settlement Status"]
POSITION_FIELDS = ["Account", "Custodian", "Symbol", "Currency", "Quantity", "Market Value"]


def _normalize(frame: pd.DataFrame, required: list[str], label: str) -> pd.DataFrame:
    if frame is None or not set(required).issubset(frame.columns):
        raise ValueError(f"{label} wajib memiliki kolom: {', '.join(required)}.")
    data = frame[required].copy()
    for col in ["Trade Ref", "Account", "Symbol", "Side", "Currency"]:
        if col in data:
            data[col] = data[col].astype(str).str.strip().str.upper()
    if "Settle Date" in data:
        data["Settle Date"] = pd.to_datetime(data["Settle Date"], errors="coerce").dt.normalize()
    for col in ["Quantity", "Price", "Net Amount", "Market Value"]:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    if data.isna().any().any():
        raise ValueError(f"{label}: terdapat nilai kosong atau format tanggal/angka tidak valid.")
    for col in ["Quantity", "Price", "Net Amount", "Market Value"]:
        if col in data and not np.isfinite(data[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: {col} harus finite.")
    return data


def reconcile_settlements(internal: pd.DataFrame, custodian: pd.DataFrame,
                          quantity_tolerance: float = 1e-6,
                          amount_tolerance: float = 1.0) -> pd.DataFrame:
    left = _normalize(internal, TRADE_FIELDS, "Internal trade blotter")
    right = _normalize(custodian, CUSTODY_FIELDS, "Custodian settlement file")
    if left["Trade Ref"].duplicated().any() or right["Trade Ref"].duplicated().any():
        raise ValueError("Trade Ref harus unik pada masing-masing file.")
    if quantity_tolerance < 0 or amount_tolerance < 0:
        raise ValueError("Toleransi tidak boleh negatif.")
    merged = left.merge(right, on="Trade Ref", how="outer", suffixes=("_Internal", "_Custodian"), indicator=True)
    rows = []
    for _, r in merged.iterrows():
        if r["_merge"] == "left_only":
            status, reason = "MISSING_AT_CUSTODIAN", "Trade internal tidak ditemukan pada custodian."
        elif r["_merge"] == "right_only":
            status, reason = "UNMATCHED_CUSTODIAN", "Settlement custodian tidak memiliki trade internal."
        else:
            checks = []
            for field in ["Account", "Settle Date", "Symbol", "Side", "Currency"]:
                if r[f"{field}_Internal"] != r[f"{field}_Custodian"]:
                    checks.append(field)
            if abs(r["Quantity_Internal"] - r["Quantity_Custodian"]) > quantity_tolerance:
                checks.append("Quantity")
            if abs(r["Net Amount_Internal"] - r["Net Amount_Custodian"]) > amount_tolerance:
                checks.append("Net Amount")
            if abs(r["Price_Internal"] - r["Price_Custodian"]) > 1e-8:
                checks.append("Price")
            settlement_status = str(r["Settlement Status_Custodian"]).upper()
            if checks:
                status, reason = "BREAK", "Mismatch: " + ", ".join(checks)
            elif settlement_status not in {"SETTLED", "COMPLETED"}:
                status, reason = "PENDING_OR_FAILED", f"Custodian status: {settlement_status}"
            else:
                status, reason = "MATCHED_SETTLED", "Trade and custodian settlement matched."
        rows.append({"Trade Ref": r["Trade Ref"], "Reconciliation Status": status, "Exception": reason,
                     "Custodian Status": r.get("Settlement Status_Custodian", "NOT_RECEIVED"),
                     "Account": r.get("Account_Internal", r.get("Account_Custodian")),
                     "Symbol": r.get("Symbol_Internal", r.get("Symbol_Custodian")),
                     "Settle Date": r.get("Settle Date_Internal", r.get("Settle Date_Custodian")),
                     "Internal Net Amount": r.get("Net Amount_Internal"),
                     "Custodian Net Amount": r.get("Net Amount_Custodian")})
    return pd.DataFrame(rows)


def reconcile_custody_positions(internal: pd.DataFrame, statement: pd.DataFrame,
                                quantity_tolerance: float = 1e-6,
                                value_tolerance: float = 1.0) -> pd.DataFrame:
    left = _normalize(internal, POSITION_FIELDS, "Internal custody ledger")
    right = _normalize(statement, POSITION_FIELDS, "Custody statement")
    keys = ["Account", "Custodian", "Symbol", "Currency"]
    left = left.groupby(keys, as_index=False)[["Quantity", "Market Value"]].sum()
    right = right.groupby(keys, as_index=False)[["Quantity", "Market Value"]].sum()
    merged = left.merge(right, on=keys, how="outer", suffixes=("_Internal", "_Custodian"), indicator=True).fillna({"Quantity_Internal":0,"Quantity_Custodian":0,"Market Value_Internal":0,"Market Value_Custodian":0})
    merged["Quantity Difference"] = merged["Quantity_Internal"] - merged["Quantity_Custodian"]
    merged["Market Value Difference"] = merged["Market Value_Internal"] - merged["Market Value_Custodian"]
    merged["Reconciliation Status"] = np.select(
        [merged["_merge"].eq("left_only"), merged["_merge"].eq("right_only"),
         merged["Quantity Difference"].abs().gt(quantity_tolerance),
         merged["Market Value Difference"].abs().gt(value_tolerance)],
        ["MISSING_AT_CUSTODIAN","UNRECOGNIZED_CUSTODIAN_POSITION","QUANTITY_BREAK","VALUATION_BREAK"],
        default="MATCHED")
    return merged.drop(columns=["_merge"])


def settlement_custody_page() -> None:
    st.title("Settlement & Custody Operations")
    st.caption("Trade settlement matching, failed-settlement monitoring and independent custody position reconciliation.")
    st.info("Upload internal and custodian records. This is a read-only control workflow: it does not send settlement instructions, move cash/securities or amend the portfolio ledger.")
    st.subheader("1 · Trade settlement reconciliation")
    a,b=st.columns(2)
    with a:
        internal_file=st.file_uploader("Internal trade blotter CSV",type=["csv"],key="settle_internal")
    with b:
        custodian_file=st.file_uploader("Custodian settlement status CSV",type=["csv"],key="settle_custodian")
    internal_template=pd.DataFrame(columns=TRADE_FIELDS)
    custodian_template=pd.DataFrame(columns=CUSTODY_FIELDS)
    st.download_button("Internal trade template",internal_template.to_csv(index=False).encode(),"ulil_internal_settlement_template.csv","text/csv")
    st.download_button("Custodian status template",custodian_template.to_csv(index=False).encode(),"ulil_custodian_settlement_template.csv","text/csv")
    if internal_file and custodian_file:
        try:
            result=reconcile_settlements(pd.read_csv(internal_file),pd.read_csv(custodian_file))
            metrics=st.columns(4)
            metrics[0].metric("TOTAL TRADES",len(result))
            metrics[1].metric("MATCHED & SETTLED",int(result["Reconciliation Status"].eq("MATCHED_SETTLED").sum()))
            metrics[2].metric("PENDING / FAILED",int(result["Reconciliation Status"].eq("PENDING_OR_FAILED").sum()))
            metrics[3].metric("BREAKS / MISSING",int((~result["Reconciliation Status"].isin(["MATCHED_SETTLED","PENDING_OR_FAILED"])).sum()))
            st.dataframe(result,use_container_width=True,hide_index=True)
            st.download_button("Export settlement exceptions",result.to_csv(index=False).encode(),"ulil_settlement_reconciliation.csv","text/csv")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
    st.divider()
    st.subheader("2 · Custody position reconciliation")
    c,d=st.columns(2)
    with c:
        ledger_file=st.file_uploader("Internal positions CSV",type=["csv"],key="custody_internal")
    with d:
        statement_file=st.file_uploader("Custodian holdings statement CSV",type=["csv"],key="custody_statement")
    position_template=pd.DataFrame(columns=POSITION_FIELDS)
    st.download_button("Custody positions template",position_template.to_csv(index=False).encode(),"ulil_custody_positions_template.csv","text/csv")
    if ledger_file and statement_file:
        try:
            positions=reconcile_custody_positions(pd.read_csv(ledger_file),pd.read_csv(statement_file))
            st.dataframe(positions,use_container_width=True,hide_index=True)
            st.download_button("Export custody reconciliation",positions.to_csv(index=False).encode(),"ulil_custody_reconciliation.csv","text/csv")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
    st.caption("Settlement calendars, market cut-offs, local holidays, CSD/CCP connectivity, corporate-action entitlement and actual cash/securities movement are outside this module. Confirm contractual settlement date and custodian status with authoritative sources.")

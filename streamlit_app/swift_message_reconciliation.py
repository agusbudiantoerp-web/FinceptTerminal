from __future__ import annotations

import pandas as pd
import streamlit as st

EXPECTED_FIELDS = ["Original Message ID", "Original Transaction ID", "EndToEnd ID", "Instruction ID", "Entity", "Currency", "Counterparty", "Amount", "Message Type", "Created At"]
STATUS_FIELDS = ["Status Message ID", "Original Message ID", "Original Transaction ID", "EndToEnd ID", "Transaction Status", "Status Reason Code", "Additional Info", "Status At", "Agent BIC"]
RETURN_FIELDS = ["Return Message ID", "Original Message ID", "Original Transaction ID", "Return ID", "Return Reason Code", "Additional Info", "Returned Amount", "Currency", "Return At", "Instructing Agent", "Instructed Agent"]


def _frame(rows, fields, label):
    df = pd.DataFrame(rows or [])
    missing = [x for x in fields if x not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {', '.join(missing)}")
    return df[fields].copy()


def _valid_amount(value, field):
    amount = pd.to_numeric(value, errors="coerce")
    if pd.isna(amount) or not float("-inf") < float(amount) < float("inf") or float(amount) < 0:
        raise ValueError(f"{field} must be a finite non-negative number.")
    return float(amount)


def reconcile_swift_messages(expected, statuses, returns=None, amount_tolerance=0.01):
    """Reconcile original payment instructions with normalized status and return records."""
    if amount_tolerance < 0:
        raise ValueError("Amount tolerance cannot be negative.")
    exp = _frame(expected, EXPECTED_FIELDS, "Expected payment register")
    sts = _frame(statuses, STATUS_FIELDS, "Status report register")
    ret = _frame(returns or [], RETURN_FIELDS, "Return register") if returns is not None else pd.DataFrame(columns=RETURN_FIELDS)
    for df, col, label in [(exp, "Original Message ID", "Original Message ID"), (exp, "Original Transaction ID", "Original Transaction ID"), (sts, "Status Message ID", "Status Message ID"), (ret, "Return Message ID", "Return Message ID")]:
        values = df[col].fillna("").astype(str).str.strip()
        if (values == "").any():
            raise ValueError(f"{label} cannot be blank.")
        if values.duplicated().any():
            raise ValueError(f"{label} values must be unique; duplicates are not allowed.")
    for df, col in [(exp, "Original Message ID"), (exp, "Original Transaction ID"), (sts, "Original Message ID"), (sts, "Original Transaction ID"), (ret, "Original Message ID"), (ret, "Original Transaction ID")]:
        df[col] = df[col].fillna("").astype(str).str.strip()
    if exp["Original Message ID"].duplicated().any() or exp["Original Transaction ID"].duplicated().any():
        raise ValueError("Expected register requires unique original message and transaction references.")
    if sts.duplicated(["Original Message ID", "Original Transaction ID", "Transaction Status"]).any():
        raise ValueError("Duplicate status report reference and status combination.")
    if ret["Return ID"].fillna("").astype(str).str.strip().duplicated().any() or (ret["Return ID"].fillna("").astype(str).str.strip() == "").any():
        raise ValueError("Return ID must be present and unique.")
    if sts["Transaction Status"].fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("Transaction Status cannot be blank.")
    exp["_amount"] = [_valid_amount(v, "Expected Amount") for v in exp["Amount"]]
    sts["_key"] = list(zip(sts["Original Message ID"], sts["Original Transaction ID"]))
    ret["_key"] = list(zip(ret["Original Message ID"], ret["Original Transaction ID"]))
    expected_keys = set(zip(exp["Original Message ID"], exp["Original Transaction ID"]))
    results = []
    for _, row in exp.iterrows():
        key = (row["Original Message ID"], row["Original Transaction ID"])
        matched = sts[sts["_key"].map(lambda value: value == key)]
        returned = ret[ret["_key"].map(lambda value: value == key)]
        if matched.empty:
            status, latest, reason = "MISSING_STATUS_REPORT", "", ""
        else:
            matched = matched.copy()
            matched["_sort"] = pd.to_datetime(matched["Status At"], errors="coerce", utc=True)
            matched = matched.sort_values("_sort", kind="stable")
            last = matched.iloc[-1]
            latest = str(last["Transaction Status"]).strip().upper()
            reason = str(last["Status Reason Code"] or "").strip()
            status = {"ACCP": "ACCEPTED", "ACSC": "SETTLED", "ACSP": "IN_PROCESS", "ACTC": "TECHNICALLY_ACCEPTED", "RJCT": "REJECTED", "PDNG": "PENDING", "RCVD": "RECEIVED"}.get(latest, "STATUS_REVIEW")
        ret_amount = sum(_valid_amount(v, "Returned Amount") for v in returned["Returned Amount"]) if not returned.empty else 0.0
        ret_currency = set(returned["Currency"].fillna("").astype(str).str.upper().str.strip()) if not returned.empty else set()
        currency = str(row["Currency"]).strip().upper()
        if not matched.empty and latest == "RJCT":
            status = "REJECTED"
        elif not returned.empty:
            if ret_currency != {currency}:
                status = "RETURN_CURRENCY_BREAK"
            elif ret_amount - float(row["_amount"]) > amount_tolerance:
                status = "RETURN_AMOUNT_BREAK"
            else:
                status = "RETURNED"
        results.append({
            "Original Message ID": key[0], "Original Transaction ID": key[1],
            "Entity": str(row["Entity"]).strip(), "Currency": currency,
            "Counterparty": str(row["Counterparty"]).strip(), "Expected Amount": float(row["_amount"]),
            "Latest Raw Status": latest if not matched.empty else "", "Status Reason Code": reason,
            "Return Count": int(len(returned)), "Returned Amount": float(ret_amount),
            "Reconciliation Status": status, "Status Report Count": int(len(matched)),
        })
    unexpected_status = sts[~sts["_key"].isin(expected_keys)].copy()
    unexpected_returns = ret[~ret["_key"].isin(expected_keys)].copy()
    reason_rows = []
    if not sts.empty:
        for _, r in sts[sts["Status Reason Code"].fillna("").astype(str).str.strip().ne("")].iterrows():
            reason_rows.append({"Record Type": "STATUS", "Reason Code": str(r["Status Reason Code"]).strip(), "Original Message ID": r["Original Message ID"], "Original Transaction ID": r["Original Transaction ID"], "Agent": str(r["Agent BIC"]), "Additional Info": str(r["Additional Info"])})
    if not ret.empty:
        for _, r in ret[ret["Return Reason Code"].fillna("").astype(str).str.strip().ne("")].iterrows():
            reason_rows.append({"Record Type": "RETURN", "Reason Code": str(r["Return Reason Code"]).strip(), "Original Message ID": r["Original Message ID"], "Original Transaction ID": r["Original Transaction ID"], "Agent": str(r["Instructing Agent"]), "Additional Info": str(r["Additional Info"])})
    result = pd.DataFrame(results)
    reason_df = pd.DataFrame(reason_rows, columns=["Record Type", "Reason Code", "Original Message ID", "Original Transaction ID", "Agent", "Additional Info"])
    return {
        "reconciliation": result,
        "unexpected_status": unexpected_status.drop(columns=["_key"], errors="ignore"),
        "unexpected_returns": unexpected_returns.drop(columns=["_key"], errors="ignore"),
        "reason_analytics": reason_df,
    }


def swift_message_reconciliation_page():
    st.title("SWIFT Message Reconciliation & Payment Status Intelligence")
    st.caption("Rekonsiliasi instruksi dengan laporan status dan pengembalian pembayaran berbasis referensi transaksi eksplisit.")
    st.warning("Analisis berbasis file yang diunggah. Tidak terhubung ke SWIFT/bank, tidak mengirim pesan, tidak mengubah status bank, dan tidak melepaskan pembayaran.")
    a, b, c = st.tabs(["Reconciliation", "Status & Return Analytics", "Templates & Controls"])
    with a:
        expected_file = st.file_uploader("Expected payment register CSV", type=["csv"], key="swift_recon_expected")
        status_file = st.file_uploader("Normalized pacs.002 status CSV", type=["csv"], key="swift_recon_status")
        return_file = st.file_uploader("Normalized pacs.004 return CSV (optional)", type=["csv"], key="swift_recon_return")
        if expected_file and status_file:
            try:
                data = reconcile_swift_messages(pd.read_csv(expected_file).to_dict("records"), pd.read_csv(status_file).to_dict("records"), pd.read_csv(return_file).to_dict("records") if return_file else None)
                rec = data["reconciliation"]
                cols = st.columns(4)
                cols[0].metric("Expected payments", len(rec))
                cols[1].metric("Settled", int((rec["Reconciliation Status"] == "SETTLED").sum()))
                cols[2].metric("Rejected", int((rec["Reconciliation Status"] == "REJECTED").sum()))
                cols[3].metric("Exceptions", int((~rec["Reconciliation Status"].isin(["SETTLED", "ACCEPTED", "IN_PROCESS", "TECHNICALLY_ACCEPTED", "RECEIVED", "PENDING", "RETURNED"])).sum()))
                st.dataframe(rec, use_container_width=True, hide_index=True)
                st.download_button("Download reconciliation CSV", rec.to_csv(index=False).encode(), "swift_payment_reconciliation.csv", "text/csv")
                for key, title in [("unexpected_status", "Unexpected status reports"), ("unexpected_returns", "Unexpected returns")]:
                    st.subheader(title)
                    st.dataframe(data[key], use_container_width=True, hide_index=True)
                    st.download_button(f"Download {key}", data[key].to_csv(index=False).encode(), f"{key}.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
    with b:
        st.info("Kode alasan ditampilkan apa adanya. Tidak ada deskripsi kode yang ditebak; gunakan kamus kode resmi yang sesuai versi pesan dan jaringan.")
        if expected_file is not None and status_file is not None:
            try:
                d = reconcile_swift_messages(pd.read_csv(expected_file).to_dict("records"), pd.read_csv(status_file).to_dict("records"), pd.read_csv(return_file).to_dict("records") if return_file else None)
                reasons = d["reason_analytics"]
                if not reasons.empty:
                    st.dataframe(reasons.groupby(["Record Type", "Reason Code"], dropna=False).size().rename("Count").reset_index().sort_values("Count", ascending=False), use_container_width=True, hide_index=True)
                    st.download_button("Download reason analytics", reasons.to_csv(index=False).encode(), "swift_reason_analytics.csv", "text/csv")
                else:
                    st.info("Belum ada reason code pada data.")
            except Exception as exc:
                st.error(str(exc))
    with c:
        st.write("Gunakan identitas asli Original Message ID + Original Transaction ID untuk mencocokkan status dan return. Nama akun tidak diperlakukan sebagai identitas counterparty.")
        st.download_button("Expected register template", pd.DataFrame(columns=EXPECTED_FIELDS).to_csv(index=False).encode(), "swift_expected_template.csv", "text/csv")
        st.download_button("Status report template", pd.DataFrame(columns=STATUS_FIELDS).to_csv(index=False).encode(), "swift_status_template.csv", "text/csv")
        st.download_button("Return register template", pd.DataFrame(columns=RETURN_FIELDS).to_csv(index=False).encode(), "swift_return_template.csv", "text/csv")

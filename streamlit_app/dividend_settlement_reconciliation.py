from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

try:
    from .dividend_income import list_events
    from .portfolio_ledger import _db, initialize_ledger, list_accounts
except ImportError:
    from dividend_income import list_events
    from portfolio_ledger import _db, initialize_ledger, list_accounts


def reconcile_dividend_settlements(
    account_id: str,
    dividend_path: str | Path | None = None,
    portfolio_path: str | Path | None = None,
) -> pd.DataFrame:
    account_id = str(account_id or "").strip().upper()
    if not account_id:
        raise ValueError("Account ID wajib diisi.")
    initialize_ledger(portfolio_path)
    with _db(portfolio_path) as conn:
        account = conn.execute("SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)).fetchone()
        if not account:
            raise ValueError(f"Akun portfolio {account_id} tidak ditemukan.")
    events = list_events(account_id, dividend_path)
    if events.empty:
        return pd.DataFrame(columns=[
            "Event ID", "Symbol", "Pay Date", "Currency", "Gross", "Withholding",
            "Net Expected", "Tax Rate %", "Event Status", "Ledger Cash", "Difference", "Reconciliation"
        ])
    rows: list[dict[str, Any]] = []
    with _db(portfolio_path) as conn:
        account = conn.execute("SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)).fetchone()
        if not account:
            raise ValueError(f"Akun portfolio {account_id} tidak ditemukan.")
        for event in events.to_dict("records"):
            event_id = int(event["event_id"])
            expected_key = f"CASH:DIVIDEND:{event_id}"
            tx = conn.execute(
                "SELECT * FROM portfolio_transactions WHERE fill_key=?",
                (expected_key,),
            ).fetchone()
            gross = float(event["gross_amount"])
            withholding = float(event["withholding"])
            net = float(event["net_amount"])
            tax_rate = withholding / gross * 100.0 if gross > 0 else 0.0
            ledger_cash = None
            difference = None
            if event["status"] == "CANCELLED":
                status = "CANCELLED"
            elif event["status"] != "RECEIVED":
                status = "EXPECTED_NOT_DUE"
            elif str(account["currency"]).upper() != str(event["currency"]).upper():
                status = "ACCOUNT_CURRENCY_MISMATCH"
            elif not tx:
                status = "RECEIVED_NOT_POSTED"
            else:
                tx = dict(tx)
                payload = json.loads(tx["payload_json"] or "{}")
                ledger_cash = float(tx["cash_delta"])
                difference = ledger_cash - net
                valid_identity = (
                    str(tx["account_id"]).upper() == account_id
                    and str(tx["symbol"]).upper() == "CASH"
                    and str(tx["side"]).upper() == "DIVIDEND"
                    and str(payload.get("description", "")).startswith(f"Dividend {event['symbol']} pay date {event['pay_date']}")
                    and str(payload.get("currency", "")).upper() == str(event["currency"]).upper()
                )
                if not valid_identity:
                    status = "LEDGER_REFERENCE_CONFLICT"
                elif str(account["currency"]).upper() != str(event["currency"]).upper():
                    status = "ACCOUNT_CURRENCY_MISMATCH"
                elif abs(difference) > max(0.01, abs(net) * 1e-8):
                    status = "AMOUNT_MISMATCH"
                else:
                    status = "MATCHED"
            rows.append({
                "Event ID": event_id,
                "Symbol": event["symbol"],
                "Ex Date": event["ex_date"],
                "Pay Date": event["pay_date"],
                "Currency": event["currency"],
                "Gross": gross,
                "Withholding": withholding,
                "Net Expected": net,
                "Tax Rate %": tax_rate,
                "Event Status": event["status"],
                "Ledger Cash": ledger_cash,
                "Difference": difference,
                "Reconciliation": status,
            })
    return pd.DataFrame(rows)


def dividend_settlement_reconciliation_page() -> None:
    st.title("DIVIDEND SETTLEMENT & WITHHOLDING RECONCILIATION")
    st.caption("Read-only matching of received dividend events, net cash, withholding and portfolio ledger postings.")
    accounts = list_accounts()
    if not accounts:
        st.warning("Buat portfolio account terlebih dahulu.")
        return
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    account_id = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x])
    try:
        result = reconcile_dividend_settlements(account_id)
    except ValueError as exc:
        st.error(str(exc))
        return
    if result.empty:
        st.info("Belum ada dividend event untuk akun ini.")
        return
    st.subheader("Settlement controls")
    counts = result["Reconciliation"].value_counts()
    a, b, c, d = st.columns(4)
    a.metric("Matched", int(counts.get("MATCHED", 0)))
    b.metric("Received not posted", int(counts.get("RECEIVED_NOT_POSTED", 0)))
    c.metric("Exceptions", int(sum(counts.get(x, 0) for x in ("AMOUNT_MISMATCH", "LEDGER_REFERENCE_CONFLICT", "ACCOUNT_CURRENCY_MISMATCH"))))
    d.metric("Events", len(result))
    st.dataframe(result, use_container_width=True, hide_index=True)
    st.download_button(
        "EXPORT DIVIDEND SETTLEMENT RECONCILIATION",
        result.to_csv(index=False).encode("utf-8"),
        f"ulil_dividend_settlement_{account_id}.csv",
        "text/csv",
    )
    st.subheader("Withholding analysis · separated by currency")
    received = result[result["Event Status"] == "RECEIVED"]
    if not received.empty:
        summary = received.groupby("Currency", as_index=False).agg(
            Received_Events=("Event ID", "count"),
            Gross=("Gross", "sum"),
            Withholding=("Withholding", "sum"),
            Net=("Net Expected", "sum"),
        )
        summary["Effective Withholding %"] = summary.apply(
            lambda r: (r["Withholding"] / r["Gross"] * 100.0) if r["Gross"] > 0 else 0.0,
            axis=1,
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)
    st.warning("Read-only control: this module never posts cash, changes event status, calculates legal tax liability, or assumes tax treaty eligibility. Confirm withholding against issuer/broker tax documents.")

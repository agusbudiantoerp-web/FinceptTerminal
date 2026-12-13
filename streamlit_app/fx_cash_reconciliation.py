from __future__ import annotations

import sqlite3
import pandas as pd
import streamlit as st

from fx_cash_ledger import database_path, list_accounts, account_snapshot


def audit_fx_cash_ledger(account_id: str, path=None, tolerance: float = 1e-7):
    account_id = str(account_id or "").strip().upper()
    if not account_id:
        raise ValueError("Account ID wajib diisi.")
    if isinstance(tolerance, bool):
        raise ValueError("Tolerance tidak boleh berupa boolean.")
    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Tolerance harus finite dan tidak negatif.") from exc
    if not pd.notna(tolerance) or tolerance in (float("inf"), float("-inf")) or tolerance < 0:
        raise ValueError("Tolerance harus finite dan tidak negatif.")
    db_path = path if path is not None else database_path()
    snap = account_snapshot(account_id, db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        journal = [dict(r) for r in conn.execute(
            "SELECT * FROM fx_cash_journal WHERE account_id=? ORDER BY journal_id",
            (account_id,)
        ).fetchall()]
    balance_map = {r["currency"]: r for r in snap["balances"]}
    journal_totals = {}
    invalid_rows = []
    for row in journal:
        cur = str(row.get("currency") or "").strip().upper()
        try:
            q_delta = float(row["quantity_delta"])
            cost_delta = float(row["base_cost_delta"])
            valid = (bool(cur) and len(cur) == 3 and cur.isalpha()
                     and pd.notna(q_delta) and pd.notna(cost_delta)
                     and q_delta not in (float("inf"), float("-inf"))
                     and cost_delta not in (float("inf"), float("-inf")))
        except (TypeError, ValueError, OverflowError, KeyError):
            valid = False
        if not valid:
            invalid_rows.append({"type": "INVALID_JOURNAL_ROW",
                "reference_key": str(row.get("reference_key") or ""),
                "currency": cur, "detail": "Currency or journal deltas are invalid/non-finite."})
            continue
        totals = journal_totals.setdefault(cur, {"quantity": 0.0, "base_cost": 0.0})
        totals["quantity"] += q_delta
        totals["base_cost"] += cost_delta
        if any(not pd.notna(v) or v in (float("inf"), float("-inf"))
               for v in totals.values()):
            invalid_rows.append({"type": "INVALID_JOURNAL_ROW",
                "reference_key": str(row.get("reference_key") or ""),
                "currency": cur, "detail": "Aggregated journal totals overflowed."})
    currencies = sorted(set(balance_map) | set(journal_totals))
    balance_rows = []
    exceptions = list(invalid_rows)
    for cur in currencies:
        actual = balance_map.get(cur, {"quantity": 0.0, "base_cost": 0.0})
        expected = journal_totals.get(cur, {"quantity": 0.0, "base_cost": 0.0})
        q_diff = float(actual["quantity"]) - expected["quantity"]
        cost_diff = float(actual["base_cost"]) - expected["base_cost"]
        ok = abs(q_diff) <= tolerance and abs(cost_diff) <= max(tolerance, abs(expected["base_cost"]) * tolerance)
        balance_rows.append({"currency": cur, "balance_quantity": actual["quantity"],
            "journal_quantity": expected["quantity"], "quantity_difference": q_diff,
            "balance_base_cost": actual["base_cost"], "journal_base_cost": expected["base_cost"],
            "base_cost_difference": cost_diff, "status": "MATCHED" if ok else "BALANCE_MISMATCH"})
        if not ok:
            exceptions.append({"type": "BALANCE_MISMATCH", "reference_key": "",
                "currency": cur, "detail": f"Quantity difference {q_diff:.10g}; base-cost difference {cost_diff:.10g}"})
    conversions = {}
    for row in journal:
        ref = row["reference_key"]
        if ref.endswith(":OUT"):
            conversions.setdefault(ref[:-4], set()).add("OUT")
        elif ref.endswith(":IN"):
            conversions.setdefault(ref[:-3], set()).add("IN")
    for ref, legs in conversions.items():
        if legs != {"OUT", "IN"}:
            exceptions.append({"type": "INCOMPLETE_CONVERSION", "reference_key": ref,
                "currency": "", "detail": "Conversion journal must contain exactly one OUT and one IN leg."})
    exception_frame = pd.DataFrame(exceptions, columns=["type", "reference_key", "currency", "detail"])
    return {"account": snap["account"], "balances": pd.DataFrame(balance_rows),
            "exceptions": exception_frame, "journal_rows": len(journal),
            "status": "PASS" if exception_frame.empty else "EXCEPTIONS"}


def fx_cash_reconciliation_page():
    st.title("FX CASH LEDGER INTEGRITY & RECONCILIATION")
    st.caption("Read-only control: independently recomputes currency balances and average-cost basis from the journal; checks conversion-pair completeness.")
    accounts = list_accounts()
    if not accounts:
        st.info("Buat FX cash account terlebih dahulu pada Multi-Currency Cash & FX Accounting.")
        return
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]}' for a in accounts}
    account_id = st.selectbox("FX cash account", list(labels), format_func=lambda x: labels[x])
    try:
        result = audit_fx_cash_ledger(account_id)
    except (sqlite3.Error, ValueError) as exc:
        st.error(f"Audit gagal: {exc}")
        return
    st.metric("LEDGER CONTROL", result["status"], f'{result["journal_rows"]} journal rows')
    if not result["balances"].empty:
        st.subheader("Balance-to-journal reconciliation")
        st.dataframe(result["balances"], use_container_width=True, hide_index=True)
    st.subheader("Exceptions")
    if result["exceptions"].empty:
        st.success("Tidak ditemukan selisih saldo/basis biaya atau pasangan konversi yang tidak lengkap.")
    else:
        st.error(f'{len(result["exceptions"])} exception(s) membutuhkan investigasi.')
        st.dataframe(result["exceptions"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT EXCEPTIONS", result["exceptions"].to_csv(index=False).encode("utf-8"),
            "ulil_fx_cash_reconciliation_exceptions.csv", "text/csv")

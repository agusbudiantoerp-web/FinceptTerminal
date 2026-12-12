from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import streamlit as st

try:
    from .portfolio_ledger import _db, _now, initialize_ledger
except ImportError:
    from portfolio_ledger import _db, _now, initialize_ledger


def apply_spin_off(
    account_id: str,
    reference_key: str,
    parent_symbol: str,
    child_symbol: str,
    child_shares_per_parent: float,
    child_basis_allocation_pct: float,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Create spin-off shares and allocate existing book basis without changing cash."""
    account_id = str(account_id or "").strip().upper()
    reference_key = str(reference_key or "").strip()
    parent_symbol = str(parent_symbol or "").strip().upper()
    child_symbol = str(child_symbol or "").strip().upper()
    ratio = float(child_shares_per_parent)
    allocation = float(child_basis_allocation_pct)
    if not all((account_id, reference_key, parent_symbol, child_symbol)):
        raise ValueError("Account, reference, parent symbol, dan child symbol wajib diisi.")
    if parent_symbol == child_symbol:
        raise ValueError("Parent dan child symbol harus berbeda.")
    if len(reference_key) > 160 or len(parent_symbol) > 32 or len(child_symbol) > 32:
        raise ValueError("Reference atau symbol terlalu panjang.")
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Rasio child shares harus positif dan finite.")
    if not math.isfinite(allocation) or not 0 < allocation < 100:
        raise ValueError("Alokasi cost basis child harus di antara 0 dan 100 persen.")
    fill_key = f"SPINOFF:{reference_key}"
    initialize_ledger(path)
    with _db(path) as conn:
        account = conn.execute(
            "SELECT 1 FROM portfolio_accounts WHERE account_id=?", (account_id,)
        ).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        existing = conn.execute(
            "SELECT * FROM portfolio_transactions WHERE fill_key=?", (fill_key,)
        ).fetchone()
        if existing:
            prior = json.loads(existing["payload_json"])
            if (prior.get("account_id") != account_id
                    or prior.get("parent_symbol") != parent_symbol
                    or prior.get("child_symbol") != child_symbol
                    or abs(float(prior.get("child_shares_per_parent", 0)) - ratio) > 1e-12
                    or abs(float(prior.get("basis_allocation_pct", 0)) - allocation) > 1e-12):
                raise ValueError("Reference spin-off sudah digunakan untuk event atau posisi berbeda.")
            return {"status": "duplicate", "fill_key": fill_key,
                    "child_quantity": float(prior["child_quantity"]),
                    "allocated_basis": float(prior["allocated_basis"])}
        parent = conn.execute(
            "SELECT * FROM portfolio_positions WHERE account_id=? AND symbol=?",
            (account_id, parent_symbol),
        ).fetchone()
        if not parent or float(parent["quantity"]) <= 0:
            raise ValueError(f"Tidak ada posisi parent {parent_symbol} pada akun {account_id}.")
        parent_qty = float(parent["quantity"])
        parent_avg = float(parent["average_cost"])
        parent_basis = parent_qty * parent_avg
        child_qty = parent_qty * ratio
        allocated_basis = parent_basis * allocation / 100.0
        retained_basis = parent_basis - allocated_basis
        child_existing = conn.execute(
            "SELECT * FROM portfolio_positions WHERE account_id=? AND symbol=?",
            (account_id, child_symbol),
        ).fetchone()
        payload = {
            "type": "SPIN_OFF", "reference_key": reference_key, "account_id": account_id,
            "parent_symbol": parent_symbol, "child_symbol": child_symbol,
            "parent_quantity": parent_qty, "child_shares_per_parent": ratio,
            "child_quantity": child_qty, "basis_allocation_pct": allocation,
            "allocated_basis": allocated_basis,
        }
        old_child_qty = float(child_existing["quantity"]) if child_existing else 0.0
        old_child_avg = float(child_existing["average_cost"]) if child_existing else 0.0
        old_child_realized = float(child_existing["realized_pnl"]) if child_existing else 0.0
        new_child_qty = old_child_qty + child_qty
        new_child_basis = old_child_qty * old_child_avg + allocated_basis
        new_child_avg = new_child_basis / new_child_qty
        retained_avg = retained_basis / parent_qty
        now = _now()
        conn.execute(
            "UPDATE portfolio_positions SET average_cost=?,updated_utc=? WHERE account_id=? AND symbol=?",
            (retained_avg, now, account_id, parent_symbol),
        )
        conn.execute(
            """INSERT INTO portfolio_positions
               (account_id,symbol,quantity,average_cost,realized_pnl,updated_utc)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(account_id,symbol) DO UPDATE SET
                 quantity=excluded.quantity,average_cost=excluded.average_cost,
                 realized_pnl=excluded.realized_pnl,updated_utc=excluded.updated_utc""",
            (account_id, child_symbol, new_child_qty, new_child_avg, old_child_realized, now),
        )
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,
                fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (fill_key, account_id, reference_key, now, parent_symbol,
             "SPIN_OFF_BASIS_ALLOCATION", 0.0, retained_avg, 0.0, 0.0, 0.0,
             json.dumps(payload, allow_nan=False)),
        )
        child_payload = {**payload, "type": "SPIN_OFF_CHILD_RECEIPT",
                         "old_child_quantity": old_child_qty,
                         "new_child_quantity": new_child_qty,
                         "new_child_average_cost": new_child_avg}
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,
                fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (f"{fill_key}:CHILD", account_id, reference_key, now, child_symbol,
             "SPIN_OFF_CHILD_RECEIPT", child_qty, new_child_avg, 0.0, 0.0, 0.0,
             json.dumps(child_payload, allow_nan=False)),
        )
    return {
        "status": "posted", "fill_key": fill_key, "parent_quantity": parent_qty,
        "child_quantity": child_qty, "allocated_basis": allocated_basis,
        "parent_average_cost": retained_avg, "child_average_cost": new_child_avg,
        "total_basis_before": parent_basis + old_child_qty * old_child_avg,
        "total_basis_after": retained_basis + new_child_basis,
    }


def spin_off_processor_page() -> None:
    try:
        from .portfolio_ledger import list_accounts, account_snapshot
    except ImportError:
        from portfolio_ledger import list_accounts, account_snapshot
    st.title("SPIN-OFF & BASIS ALLOCATION PROCESSOR")
    st.caption("Catat distribusi saham anak hasil spin-off dan alokasikan cost basis tanpa mengubah cash.")
    accounts = list_accounts()
    if not accounts:
        st.warning("Buat portfolio account terlebih dahulu.")
        return
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    account_id = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x])
    snap = account_snapshot(account_id)
    if not snap["positions"]:
        st.info("Belum ada posisi untuk diproses.")
        return
    symbols = [p["symbol"] for p in snap["positions"]]
    with st.form("ulil_spin_off_form"):
        a, b = st.columns(2)
        parent = a.selectbox("Existing parent holding", symbols)
        child = b.text_input("New child ticker", placeholder="NEWCO.JK")
        c, d, e = st.columns(3)
        ratio = c.number_input("Child shares per parent share", min_value=0.000001, value=1.0, step=0.1)
        allocation = d.number_input("Child basis allocation (%)", min_value=0.000001, max_value=99.999999, value=20.0, step=1.0)
        reference = e.text_input("Unique event reference", placeholder="SPINOFF-2026-ISSUER-01")
        confirmed = st.checkbox("Saya sudah memverifikasi rasio distribusi dan alokasi basis dari dokumen resmi.")
        submitted = st.form_submit_button("POST SPIN-OFF")
    if submitted:
        if not confirmed:
            st.error("Konfirmasi verifikasi dokumen aksi korporasi wajib dilakukan.")
        else:
            try:
                result = apply_spin_off(account_id, reference, parent, child, ratio, allocation)
                if result["status"] == "duplicate":
                    st.info("Event ini sudah tercatat; tidak ada perubahan posisi ulang.")
                else:
                    st.success(
                        f'{result["child_quantity"]:,.6f} saham {child.strip().upper()} ditambahkan. '
                        f'Basis dialokasikan {snap["account"]["currency"]} {result["allocated_basis"]:,.2f}. '
                        f'Cash tidak berubah.'
                    )
                st.rerun()
            except (ValueError, OverflowError) as exc:
                st.error(str(exc))
    st.subheader("Current positions")
    st.dataframe(__import__("pandas").DataFrame(snap["positions"]), use_container_width=True, hide_index=True)
    st.caption("Paper-ledger only. Rasio distribusi dan persentase basis harus berasal dari dokumen resmi; "
               "tidak ada entitlement historis, valuasi pajak, cash-in-lieu, atau FX otomatis.")

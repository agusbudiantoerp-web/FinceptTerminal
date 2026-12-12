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


def apply_merger_conversion(
    account_id: str, reference_key: str, source_symbol: str, target_symbol: str,
    target_shares_per_source: float, stock_basis_allocation_pct: float,
    cash_per_source_share: float, currency: str, fees: float = 0.0,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert an existing paper holding into target shares plus optional cash consideration."""
    account_id = str(account_id or "").strip().upper()
    reference_key = str(reference_key or "").strip()
    source_symbol = str(source_symbol or "").strip().upper()
    target_symbol = str(target_symbol or "").strip().upper()
    currency = str(currency or "").strip().upper()
    ratio, allocation, cash_price, fees = map(float, (
        target_shares_per_source, stock_basis_allocation_pct, cash_per_source_share, fees
    ))
    if not all((account_id, reference_key, source_symbol, target_symbol)):
        raise ValueError("Account, reference, source symbol, dan target symbol wajib diisi.")
    if len(reference_key) > 140 or len(source_symbol) > 32 or len(target_symbol) > 32:
        raise ValueError("Reference atau symbol terlalu panjang.")
    if source_symbol == target_symbol:
        raise ValueError("Source dan target symbol harus berbeda.")
    if currency not in {"IDR", "USD", "SGD", "AUD", "EUR", "GBP"}:
        raise ValueError("Currency tidak didukung.")
    if not all(math.isfinite(v) for v in (ratio, allocation, cash_price, fees)):
        raise ValueError("Rasio, alokasi basis, cash consideration, dan biaya harus finite.")
    if ratio <= 0 or not 0 <= allocation <= 100 or cash_price < 0 or fees < 0:
        raise ValueError("Rasio harus positif; alokasi 0–100%; cash dan biaya tidak boleh negatif.")
    event_key = f"MERGER:{reference_key}"
    initialize_ledger(path)
    with _db(path) as conn:
        account = conn.execute("SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        if str(account["currency"]).upper() != currency:
            raise ValueError(
                f"Currency event {currency} berbeda dari base currency akun {account['currency']}; konversi FX tidak tersedia."
            )
        source = conn.execute(
            "SELECT * FROM portfolio_positions WHERE account_id=? AND symbol=?",
            (account_id, source_symbol),
        ).fetchone()
        # Duplicate validation occurs before inspecting the now-converted source position.
        existing = conn.execute(
            "SELECT * FROM portfolio_transactions WHERE fill_key=?",
            (f"{event_key}:OUT",),
        ).fetchone()
        if existing:
            prior = json.loads(existing["payload_json"])
            expected = prior.get("event_parameters", {})
            requested = {
                "account_id": account_id, "reference_key": reference_key,
                "source_symbol": source_symbol, "target_symbol": target_symbol,
                "target_shares_per_source": ratio,
                "stock_basis_allocation_pct": allocation,
                "cash_per_source_share": cash_price, "currency": currency, "fees": fees,
            }
            if expected != requested:
                raise ValueError("Reference merger sudah digunakan dengan detail berbeda.")
            return {"status": "duplicate", "fill_key": event_key}
        if not source or float(source["quantity"]) <= 0:
            raise ValueError(f"Posisi sumber {source_symbol} tidak tersedia.")
        old_qty, old_avg = float(source["quantity"]), float(source["average_cost"])
        total_basis = old_qty * old_avg
        target_qty = old_qty * ratio
        stock_basis = total_basis * allocation / 100.0
        cash_basis = total_basis - stock_basis
        gross_cash = old_qty * cash_price
        net_cash = gross_cash - fees
        realized = net_cash - cash_basis
        if not all(math.isfinite(v) for v in (target_qty, stock_basis, cash_basis, gross_cash, net_cash, realized)):
            raise ValueError("Hasil perhitungan merger tidak finite.")
        if net_cash < -1e-9:
            raise ValueError("Biaya melebihi cash consideration.")
        target = conn.execute(
            "SELECT * FROM portfolio_positions WHERE account_id=? AND symbol=?",
            (account_id, target_symbol),
        ).fetchone()
        target_old_qty = float(target["quantity"]) if target else 0.0
        target_old_basis = target_old_qty * float(target["average_cost"]) if target else 0.0
        combined_qty = target_old_qty + target_qty
        combined_basis = target_old_basis + stock_basis
        target_avg = combined_basis / combined_qty if combined_qty > 0 else 0.0
        params = {
            "account_id": account_id, "reference_key": reference_key,
            "source_symbol": source_symbol, "target_symbol": target_symbol,
            "target_shares_per_source": ratio,
            "stock_basis_allocation_pct": allocation,
            "cash_per_source_share": cash_price, "currency": currency, "fees": fees,
        }
        payload = {
            "type": "MERGER_STOCK_CONVERSION", "event_parameters": params,
            "source_quantity": old_qty, "target_quantity": target_qty,
            "source_basis": total_basis, "stock_basis": stock_basis,
            "cash_basis": cash_basis, "gross_cash": gross_cash,
            "net_cash": net_cash, "realized_pnl": realized,
        }
        conn.execute(
            "UPDATE portfolio_positions SET quantity=0, average_cost=0, updated_utc=?, "
            "realized_pnl=realized_pnl+? WHERE account_id=? AND symbol=?",
            (_now(), realized, account_id, source_symbol),
        )
        conn.execute(
            """INSERT INTO portfolio_positions
               (account_id,symbol,quantity,average_cost,realized_pnl,updated_utc)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(account_id,symbol) DO UPDATE SET
                 quantity=excluded.quantity, average_cost=excluded.average_cost,
                 updated_utc=excluded.updated_utc""",
            (account_id, target_symbol, combined_qty, target_avg,
             float(target["realized_pnl"]) if target else 0.0, _now()),
        )
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,
                fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (f"{event_key}:OUT", account_id, reference_key, _now(), source_symbol,
             "MERGER_OUT", old_qty, cash_price, fees, net_cash, realized,
             json.dumps(payload, allow_nan=False)),
        )
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,
                fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (f"{event_key}:IN", account_id, reference_key, _now(), target_symbol,
             "MERGER_IN", target_qty, stock_basis / target_qty if target_qty else 0.0,
             0.0, 0.0, 0.0, json.dumps(payload, allow_nan=False)),
        )
    return {
        "status": "posted", "fill_key": event_key, "source_quantity": old_qty,
        "target_quantity": target_qty, "stock_basis": stock_basis,
        "cash_basis": cash_basis, "net_cash": net_cash, "realized_pnl": realized,
    }


def merger_conversion_page() -> None:
    st.title("MERGER & STOCK CONVERSION PROCESSOR")
    st.caption("Paper-ledger conversion of a source holding into target shares and optional cash consideration.")
    try:
        from .portfolio_ledger import account_snapshot, list_accounts
    except ImportError:
        from portfolio_ledger import account_snapshot, list_accounts
    accounts = list_accounts()
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    account_id = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x], key="merger_account")
    snap = account_snapshot(account_id)
    positions = {p["symbol"]: p for p in snap["positions"]}
    if not positions:
        st.info("Belum ada posisi untuk dikonversi.")
        return
    st.dataframe(snap["positions"], use_container_width=True, hide_index=True)
    with st.form("ulil_merger_conversion_form"):
        c1, c2 = st.columns(2)
        source = c1.selectbox("Source / acquired ticker", list(positions))
        target = c2.text_input("Target / surviving ticker", placeholder="NEWCO.JK").strip().upper()
        c3, c4, c5 = st.columns(3)
        ratio = c3.number_input("Target shares per source share", min_value=0.000001, value=1.0, step=0.1, format="%.6f")
        allocation = c4.number_input("Old basis allocated to stock (%)", min_value=0.0, max_value=100.0, value=100.0, step=1.0)
        cash_price = c5.number_input(f"Cash per source share ({snap['account']['currency']})", min_value=0.0, value=0.0, step=100.0)
        fees = st.number_input("Total event fees", min_value=0.0, value=0.0, step=100.0)
        reference = st.text_input("Official corporate-action reference", placeholder="MERGER-2026-001")
        confirm = st.checkbox("Saya telah memverifikasi rasio, cash consideration, dan alokasi basis dari dokumen resmi.")
        submitted = st.form_submit_button("POST MERGER CONVERSION")
    if submitted:
        if not confirm:
            st.error("Konfirmasi terms resmi diperlukan.")
        else:
            try:
                result = apply_merger_conversion(
                    account_id, reference, source, target, ratio, allocation,
                    cash_price, snap["account"]["currency"], fees,
                )
                st.success(f"Merger conversion: {result['status']}")
                st.json(result)
            except (ValueError, KeyError) as exc:
                st.error(str(exc))
    st.caption("Basis allocation and terms are user-entered assumptions. No historical record-date entitlement, tax, FX, broker confirmation or live execution.")

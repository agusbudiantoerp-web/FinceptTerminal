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


def apply_rights_subscription(
    account_id: str,
    reference_key: str,
    symbol: str,
    quantity: float,
    subscription_price: float,
    currency: str,
    fees: float = 0.0,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Atomically debit paper cash and add subscribed shares at subscription cost."""
    account_id = str(account_id or "").strip().upper()
    reference_key = str(reference_key or "").strip()
    symbol = str(symbol or "").strip().upper()
    currency = str(currency or "").strip().upper()
    quantity, subscription_price, fees = float(quantity), float(subscription_price), float(fees)
    if not account_id or not reference_key or not symbol:
        raise ValueError("Account, reference aksi, dan symbol wajib diisi.")
    if len(reference_key) > 160 or len(symbol) > 32:
        raise ValueError("Reference atau symbol terlalu panjang.")
    if currency not in {"IDR", "USD", "SGD", "AUD", "EUR", "GBP"}:
        raise ValueError("Currency tidak didukung.")
    if not all(math.isfinite(v) for v in (quantity, subscription_price, fees)):
        raise ValueError("Quantity, harga, dan biaya harus finite.")
    if quantity <= 0 or subscription_price < 0 or fees < 0:
        raise ValueError("Quantity harus positif; harga dan biaya tidak boleh negatif.")
    gross = quantity * subscription_price
    total_cost = gross + fees
    if not math.isfinite(total_cost) or total_cost <= 0:
        raise ValueError("Total subscription harus positif dan finite.")
    fill_key = f"RIGHTS:{reference_key}"
    initialize_ledger(path)
    with _db(path) as conn:
        account = conn.execute(
            "SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)
        ).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        if str(account["currency"]).upper() != currency:
            raise ValueError(
                f"Currency event {currency} berbeda dari base currency akun "
                f"{account['currency']}; konversi FX tidak tersedia."
            )
        payload = {
            "type": "RIGHTS_SUBSCRIPTION", "reference_key": reference_key,
            "account_id": account_id, "symbol": symbol, "quantity": quantity,
            "subscription_price": subscription_price, "fees": fees,
            "currency": currency, "cash_debit": total_cost,
        }
        existing = conn.execute(
            "SELECT * FROM portfolio_transactions WHERE fill_key=?", (fill_key,)
        ).fetchone()
        if existing:
            try:
                prior = json.loads(existing["payload_json"])
            except (TypeError, json.JSONDecodeError):
                prior = {}
            if prior != payload:
                raise ValueError("Reference aksi sudah digunakan dengan detail subscription berbeda.")
            return {"status": "duplicate", "fill_key": fill_key, "cash_debit": total_cost}
        cash_delta = conn.execute(
            "SELECT COALESCE(SUM(cash_delta),0) FROM portfolio_transactions WHERE account_id=?",
            (account_id,),
        ).fetchone()[0]
        available_cash = float(account["initial_cash"]) + float(cash_delta)
        if total_cost > available_cash + 1e-9:
            raise ValueError(
                f"Subscription ditolak: cash tersedia {available_cash:.2f}, "
                f"kebutuhan {total_cost:.2f}."
            )
        position = conn.execute(
            "SELECT * FROM portfolio_positions WHERE account_id=? AND symbol=?",
            (account_id, symbol),
        ).fetchone()
        old_qty = float(position["quantity"]) if position else 0.0
        old_cost = float(position["average_cost"]) if position else 0.0
        new_qty = old_qty + quantity
        new_avg = ((old_qty * old_cost) + total_cost) / new_qty
        realized = float(position["realized_pnl"]) if position else 0.0
        now = _now()
        conn.execute(
            """INSERT INTO portfolio_positions
               (account_id,symbol,quantity,average_cost,realized_pnl,updated_utc)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(account_id,symbol) DO UPDATE SET
                 quantity=excluded.quantity, average_cost=excluded.average_cost,
                 realized_pnl=excluded.realized_pnl, updated_utc=excluded.updated_utc""",
            (account_id, symbol, new_qty, new_avg, realized, now),
        )
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,
                fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (fill_key, account_id, reference_key, now, symbol, "RIGHTS_SUBSCRIPTION",
             quantity, subscription_price, fees, -total_cost, 0.0,
             json.dumps(payload, allow_nan=False)),
        )
    return {
        "status": "posted", "fill_key": fill_key, "cash_debit": total_cost,
        "new_quantity": new_qty, "new_average_cost": new_avg,
    }


def rights_subscription_page() -> None:
    try:
        from .portfolio_ledger import list_accounts, account_snapshot
    except ImportError:
        from portfolio_ledger import list_accounts, account_snapshot
    st.title("RIGHTS ISSUE & SUBSCRIPTION PROCESSOR")
    st.caption(
        "Catat pelaksanaan HMETD ke paper portfolio: cash didebit dan saham ditambahkan "
        "secara atomik dengan weighted-average cost."
    )
    accounts = list_accounts()
    if not accounts:
        st.warning("Buat portfolio account terlebih dahulu.")
        return
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    account_id = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x])
    account = next(a for a in accounts if a["account_id"] == account_id)
    snap = account_snapshot(account_id)
    st.metric("Available cash", f'{account["currency"]} {snap["cash"]:,.2f}')
    with st.form("ulil_rights_subscription_form"):
        a, b, c = st.columns(3)
        reference = a.text_input("Unique corporate-action reference", placeholder="IDX-2026-BBRI-RIGHTS-01")
        symbol = b.text_input("Ticker", placeholder="BBRI.JK")
        quantity = c.number_input("Subscribed shares", min_value=0.000001, value=1.0, step=1.0)
        d, e, f = st.columns(3)
        price = d.number_input("Subscription price", min_value=0.0, value=0.0, step=10.0)
        fees = e.number_input("Fees / levy", min_value=0.0, value=0.0, step=1.0)
        currency = f.selectbox("Event currency", ["IDR", "USD", "SGD", "AUD", "EUR", "GBP"],
                               index=["IDR", "USD", "SGD", "AUD", "EUR", "GBP"].index(account["currency"]))
        confirmed = st.checkbox("Saya sudah memverifikasi rasio, entitlement, harga tebus, dan jadwal resmi.")
        submitted = st.form_submit_button("POST RIGHTS SUBSCRIPTION", use_container_width=True)
    if submitted:
        if not confirmed:
            st.error("Konfirmasi verifikasi aksi korporasi wajib dilakukan.")
        else:
            try:
                result = apply_rights_subscription(
                    account_id, reference, symbol, quantity, price, currency, fees
                )
                if result["status"] == "duplicate":
                    st.info("Subscription ini sudah pernah dicatat; tidak ada debit atau penambahan saham ulang.")
                else:
                    st.success(
                        f"Subscription tercatat. Cash debit {currency} {result['cash_debit']:,.2f}; "
                        f"posisi {symbol.strip().upper()} menjadi {result['new_quantity']:,.4f} "
                        f"saham dengan average cost {result['new_average_cost']:,.4f}."
                    )
                st.rerun()
            except (ValueError, OverflowError) as exc:
                st.error(str(exc))
    st.subheader("Current positions")
    positions = snap["positions"]
    if positions:
        import pandas as pd
        st.dataframe(pd.DataFrame(positions), use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada posisi pada akun ini.")
    st.caption(
        "Paper-ledger only. Modul ini tidak memverifikasi entitlement di KSEI/broker, "
        "tidak menangani oversubscription, rights trading, fractional entitlements, pajak, atau FX."
    )

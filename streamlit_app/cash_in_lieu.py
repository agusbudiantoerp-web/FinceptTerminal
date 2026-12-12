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


def post_cash_in_lieu(
    account_id: str,
    reference_key: str,
    symbol: str,
    fractional_quantity: float,
    cash_price_per_share: float,
    currency: str,
    fees: float = 0.0,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Remove a fractional paper holding, credit cash, and realize its proportional basis."""
    account_id = str(account_id or "").strip().upper()
    reference_key = str(reference_key or "").strip()
    symbol = str(symbol or "").strip().upper()
    currency = str(currency or "").strip().upper()
    qty, price, fees = float(fractional_quantity), float(cash_price_per_share), float(fees)
    if not all((account_id, reference_key, symbol)):
        raise ValueError("Account, reference, dan symbol wajib diisi.")
    if len(reference_key) > 160 or len(symbol) > 32:
        raise ValueError("Reference atau symbol terlalu panjang.")
    if currency not in {"IDR", "USD", "SGD", "AUD", "EUR", "GBP"}:
        raise ValueError("Currency tidak didukung.")
    if not all(math.isfinite(v) for v in (qty, price, fees)):
        raise ValueError("Quantity, harga, dan biaya harus finite.")
    if qty <= 0 or price <= 0 or fees < 0:
        raise ValueError("Fractional quantity dan harga harus positif; biaya tidak boleh negatif.")
    proceeds = qty * price
    net_cash = proceeds - fees
    if not math.isfinite(net_cash) or net_cash <= 0:
        raise ValueError("Penerimaan bersih cash harus positif dan finite.")
    fill_key = f"CIL:{reference_key}"
    initialize_ledger(path)
    with _db(path) as conn:
        account = conn.execute("SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        if str(account["currency"]).upper() != currency:
            raise ValueError(
                f"Currency event {currency} berbeda dari base currency akun {account['currency']}; "
                "konversi FX tidak tersedia."
            )
        existing = conn.execute("SELECT * FROM portfolio_transactions WHERE fill_key=?", (fill_key,)).fetchone()
        payload = {
            "type": "CASH_IN_LIEU", "reference_key": reference_key, "account_id": account_id,
            "symbol": symbol, "fractional_quantity": qty, "cash_price_per_share": price,
            "currency": currency, "fees": fees, "gross_proceeds": proceeds,
            "net_cash": net_cash,
        }
        if existing:
            prior = json.loads(existing["payload_json"])
            if prior != payload:
                raise ValueError("Reference cash-in-lieu sudah digunakan dengan detail berbeda.")
            return {"status": "duplicate", "fill_key": fill_key, "net_cash": net_cash}
        position = conn.execute(
            "SELECT * FROM portfolio_positions WHERE account_id=? AND symbol=?",
            (account_id, symbol),
        ).fetchone()
        if not position or float(position["quantity"]) + 1e-9 < qty:
            raise ValueError(f"Fractional quantity melebihi posisi tersedia untuk {symbol}.")
        old_qty = float(position["quantity"])
        avg_cost = float(position["average_cost"])
        basis_removed = qty * avg_cost
        realized = net_cash - basis_removed
        new_qty = old_qty - qty
        now = _now()
        if new_qty <= 1e-9:
            conn.execute(
                "DELETE FROM portfolio_positions WHERE account_id=? AND symbol=?",
                (account_id, symbol),
            )
            new_qty = 0.0
        else:
            conn.execute(
                """UPDATE portfolio_positions SET quantity=?,realized_pnl=realized_pnl+?,updated_utc=?
                   WHERE account_id=? AND symbol=?""",
                (new_qty, realized, now, account_id, symbol),
            )
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,
                fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (fill_key, account_id, reference_key, now, symbol, "CASH_IN_LIEU",
             qty, price, fees, net_cash, realized, json.dumps(payload, allow_nan=False)),
        )
    return {
        "status": "posted", "fill_key": fill_key, "gross_proceeds": proceeds,
        "net_cash": net_cash, "basis_removed": basis_removed, "realized_pnl": realized,
        "remaining_quantity": new_qty,
    }


def cash_in_lieu_page() -> None:
    try:
        from .portfolio_ledger import list_accounts, account_snapshot
    except ImportError:
        from portfolio_ledger import list_accounts, account_snapshot
    st.title("CASH-IN-LIEU & FRACTIONAL SHARE PROCESSOR")
    st.caption("Settle fractional paper holdings: remove shares, credit net cash, and realize proportional cost basis.")
    accounts = list_accounts()
    if not accounts:
        st.warning("Buat portfolio account terlebih dahulu.")
        return
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    account_id = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x])
    snap = account_snapshot(account_id)
    if not snap["positions"]:
        st.info("Belum ada posisi terbuka.")
        return
    symbols = [p["symbol"] for p in snap["positions"]]
    with st.form("ulil_cash_in_lieu_form"):
        a, b = st.columns(2)
        symbol = a.selectbox("Instrument", symbols)
        reference = b.text_input("Unique event reference", placeholder="CIL-2026-ISSUER-01")
        c, d, e = st.columns(3)
        qty = c.number_input("Fractional quantity to settle", min_value=0.000001, value=0.5, step=0.1, format="%.6f")
        price = d.number_input("Official cash-in-lieu price", min_value=0.000001, value=1.0, step=0.1)
        fees = e.number_input("Fees / levy", min_value=0.0, value=0.0, step=0.1)
        currency = st.selectbox("Settlement currency", ["IDR", "USD", "SGD", "AUD", "EUR", "GBP"],
                                index=["IDR", "USD", "SGD", "AUD", "EUR", "GBP"].index(snap["account"]["currency"]))
        confirmed = st.checkbox("Saya sudah memverifikasi fractional entitlement dan harga cash-in-lieu resmi.")
        submitted = st.form_submit_button("POST CASH-IN-LIEU")
    if submitted:
        if not confirmed:
            st.error("Konfirmasi verifikasi dokumen resmi wajib dilakukan.")
        else:
            try:
                result = post_cash_in_lieu(account_id, reference, symbol, qty, price, currency, fees)
                if result["status"] == "duplicate":
                    st.info("Event ini sudah tercatat; tidak ada pengurangan posisi atau kredit cash ulang.")
                else:
                    st.success(
                        f'Net cash {currency} {result["net_cash"]:,.2f}; basis dilepas '
                        f'{currency} {result["basis_removed"]:,.2f}; realized P&L '
                        f'{currency} {result["realized_pnl"]:,.2f}.'
                    )
                st.rerun()
            except (ValueError, OverflowError) as exc:
                st.error(str(exc))
    st.subheader("Current positions")
    st.dataframe(__import__("pandas").DataFrame(snap["positions"]), use_container_width=True, hide_index=True)
    st.caption("Paper-ledger only. Gunakan hanya fractional quantity yang benar-benar dibayar tunai oleh broker/emiten; "
               "tidak ada validasi corporate action, withholding tax, atau FX otomatis.")

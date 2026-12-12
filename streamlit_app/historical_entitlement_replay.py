from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

try:
    from .portfolio_ledger import _db, initialize_ledger, list_accounts
except ImportError:
    from portfolio_ledger import _db, initialize_ledger, list_accounts


QUANTITY_SIDES = {
    "BUY": 1.0,
    "SELL": -1.0,
    "RIGHTS_SUBSCRIPTION": 1.0,
    "MERGER_IN": 1.0,
    "MERGER_OUT": -1.0,
    "SPIN_OFF_CHILD_RECEIPT": 1.0,
    "CASH_IN_LIEU": -1.0,
}
NO_QUANTITY_SIDES = {"DIVIDEND", "CASH_ADJUSTMENT", "SPIN_OFF_BASIS_ALLOCATION"}


def reconstruct_historical_position(
    account_id: str,
    symbol: str,
    as_of_date: date | str,
    path: str | Path | None = None,
) -> dict[str, Any]:
    account_id = str(account_id or "").strip().upper()
    symbol = str(symbol or "").strip().upper()
    if not account_id or not symbol:
        raise ValueError("Account dan symbol wajib diisi.")
    try:
        cutoff = date.fromisoformat(as_of_date.isoformat() if isinstance(as_of_date, date) else str(as_of_date))
    except (TypeError, ValueError) as exc:
        raise ValueError("As-of date harus tanggal ISO yang valid.") from exc

    initialize_ledger(path)
    with _db(path) as conn:
        account = conn.execute("SELECT account_id FROM portfolio_accounts WHERE account_id=?", (account_id,)).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        rows = conn.execute(
            """SELECT transaction_id,fill_key,timestamp_utc,symbol,side,quantity,price,
                      fees,cash_delta,payload_json
               FROM portfolio_transactions
               WHERE account_id=? AND symbol=? AND substr(timestamp_utc,1,10)<=?
               ORDER BY timestamp_utc,transaction_id""",
            (account_id, symbol, cutoff.isoformat()),
        ).fetchall()

    quantity = 0.0
    timeline: list[dict[str, Any]] = []
    unsupported: list[dict[str, str]] = []
    for row in rows:
        tx = dict(row)
        side = str(tx["side"]).upper()
        qty = float(tx["quantity"])
        payload = json.loads(tx["payload_json"] or "{}")
        before = quantity
        if side in QUANTITY_SIDES:
            quantity += qty * QUANTITY_SIDES[side]
        elif side in {"STOCK_SPLIT", "BONUS_ISSUE"}:
            if "new_quantity" not in payload:
                unsupported.append({"fill_key": tx["fill_key"], "side": side,
                                    "reason": "Payload tidak memiliki new_quantity."})
            else:
                quantity = float(payload["new_quantity"])
        elif side in NO_QUANTITY_SIDES:
            pass
        else:
            unsupported.append({"fill_key": tx["fill_key"], "side": side,
                                "reason": "Jenis transaksi belum didukung oleh replay."})
        if quantity < -1e-7:
            unsupported.append({"fill_key": tx["fill_key"], "side": side,
                                "reason": "Replay menghasilkan quantity negatif; audit ledger diperlukan."})
        timeline.append({
            "transaction_id": tx["transaction_id"],
            "timestamp_utc": tx["timestamp_utc"],
            "fill_key": tx["fill_key"],
            "side": side,
            "quantity_change": quantity - before,
            "quantity_after": quantity,
            "price": tx["price"],
            "cash_delta": tx["cash_delta"],
        })
    reliable = len(unsupported) == 0 and quantity >= -1e-7
    return {
        "account_id": account_id,
        "symbol": symbol,
        "as_of_date_utc": cutoff.isoformat(),
        "quantity": max(0.0, quantity) if reliable else None,
        "transaction_count": len(timeline),
        "reliable": reliable,
        "unsupported_events": unsupported,
        "timeline": timeline,
        "method": "Replay transaction ledger by UTC posting date; not an official record-date entitlement determination.",
    }


def historical_entitlement_replay_page() -> None:
    st.title("HISTORICAL ENTITLEMENT & POSITION REPLAY")
    st.caption("Reconstruct recorded paper-ledger quantity as of a UTC date, with a transaction-by-transaction audit trail.")
    accounts = list_accounts()
    if not accounts:
        st.warning("Buat portfolio account terlebih dahulu.")
        return
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    account_id = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x])
    with _db() as conn:
        symbols = [r[0] for r in conn.execute(
            "SELECT DISTINCT symbol FROM portfolio_transactions WHERE account_id=? AND symbol<>'CASH' ORDER BY symbol",
            (account_id,),
        ).fetchall()]
    if not symbols:
        st.info("Belum ada transaction history untuk akun ini.")
        return
    a, b = st.columns(2)
    symbol = a.selectbox("Instrument", symbols)
    as_of = b.date_input("Reconstruct as-of date (UTC)", value=date.today())
    if st.button("REPLAY POSITION"):
        try:
            result = reconstruct_historical_position(account_id, symbol, as_of)
            if result["reliable"]:
                st.metric("Reconstructed ledger quantity", f'{result["quantity"]:,.6f}')
                st.success(f'{result["transaction_count"]} transaksi berhasil direplay sampai {result["as_of_date_utc"]} UTC.')
            else:
                st.error("Replay belum dapat dinyatakan andal. Ada transaksi yang belum didukung atau inkonsistensi quantity.")
                st.dataframe(result["unsupported_events"], use_container_width=True, hide_index=True)
            st.dataframe(result["timeline"], use_container_width=True, hide_index=True)
            st.download_button("DOWNLOAD REPLAY CSV",
                pd.DataFrame(result["timeline"]).to_csv(index=False).encode("utf-8"),
                file_name=f"ulil_position_replay_{account_id}_{symbol}_{result['as_of_date_utc']}.csv",
                mime="text/csv")
            st.caption(result["method"])
            st.warning("Posting date bukan pengganti ex-date/record-date. Untuk entitlement resmi, cocokkan dengan corporate-action statement broker atau kustodian; replay hanya merekonstruksi ledger yang tersedia.")
        except (ValueError, KeyError) as exc:
            st.error(str(exc))

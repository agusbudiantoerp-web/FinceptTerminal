from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st


def ledger_path() -> Path:
    configured = os.environ.get("ULIL_PORTFOLIO_DB", "").strip()
    return Path(configured).expanduser() if configured else Path(".ulil_oms") / "portfolio.sqlite3"


def _db(path: str | Path | None = None) -> sqlite3.Connection:
    target = Path(path) if path is not None else ledger_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize_ledger(path: str | Path | None = None) -> None:
    with _db(path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS portfolio_accounts (
            account_id TEXT PRIMARY KEY, account_name TEXT NOT NULL,
            currency TEXT NOT NULL, initial_cash REAL NOT NULL,
            created_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS portfolio_positions (
            account_id TEXT NOT NULL, symbol TEXT NOT NULL,
            quantity REAL NOT NULL, average_cost REAL NOT NULL,
            realized_pnl REAL NOT NULL DEFAULT 0,
            updated_utc TEXT NOT NULL,
            PRIMARY KEY(account_id, symbol),
            FOREIGN KEY(account_id) REFERENCES portfolio_accounts(account_id)
        );
        CREATE TABLE IF NOT EXISTS portfolio_transactions (
            transaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            fill_key TEXT NOT NULL UNIQUE, account_id TEXT NOT NULL,
            order_id TEXT NOT NULL, timestamp_utc TEXT NOT NULL,
            symbol TEXT NOT NULL, side TEXT NOT NULL,
            quantity REAL NOT NULL, price REAL NOT NULL,
            fees REAL NOT NULL, cash_delta REAL NOT NULL,
            realized_pnl REAL NOT NULL, payload_json TEXT NOT NULL,
            FOREIGN KEY(account_id) REFERENCES portfolio_accounts(account_id)
        );
        CREATE INDEX IF NOT EXISTS idx_portfolio_tx_account
            ON portfolio_transactions(account_id, transaction_id);
        CREATE TABLE IF NOT EXISTS portfolio_execution_ids (
            account_id TEXT NOT NULL,
            execution_id TEXT NOT NULL,
            fill_key TEXT NOT NULL,
            created_utc TEXT NOT NULL,
            PRIMARY KEY(account_id, execution_id),
            FOREIGN KEY(account_id) REFERENCES portfolio_accounts(account_id),
            FOREIGN KEY(fill_key) REFERENCES portfolio_transactions(fill_key)
        );
        """)
        conn.execute(
            """INSERT OR IGNORE INTO portfolio_accounts
               (account_id, account_name, currency, initial_cash, created_utc)
               VALUES ('PAPER-DEFAULT','Default Paper Account','IDR',100000000,?)"""
        , (_now(),))


def list_accounts(path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_ledger(path)
    with _db(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM portfolio_accounts ORDER BY created_utc, account_id"
        ).fetchall()]


def create_account(account_id: str, account_name: str, initial_cash: float,
                   currency: str = "IDR", path: str | Path | None = None) -> None:
    account_id = str(account_id).strip().upper()
    account_name = str(account_name).strip()
    currency = str(currency).strip().upper()
    if not account_id or not account_name:
        raise ValueError("Account ID dan nama akun wajib diisi.")
    if len(account_id) > 40 or len(account_name) > 100:
        raise ValueError("Account ID/nama terlalu panjang.")
    if currency not in {"IDR", "USD", "SGD", "AUD", "EUR", "GBP"}:
        raise ValueError("Mata uang akun tidak didukung.")
    if isinstance(initial_cash, bool):
        raise ValueError("Initial cash boolean tidak valid; harus berupa angka finite dan non-negatif.")
    try:
        initial_cash = float(initial_cash)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Initial cash harus berupa angka finite dan non-negatif.") from exc
    if not math.isfinite(initial_cash) or initial_cash < 0:
        raise ValueError("Initial cash harus finite dan tidak boleh negatif.")
    initialize_ledger(path)
    with _db(path) as conn:
        conn.execute(
            """INSERT INTO portfolio_accounts
               (account_id, account_name, currency, initial_cash, created_utc)
               VALUES (?, ?, ?, ?, ?)""",
            (account_id, account_name, currency, initial_cash, _now()),
        )


def post_fill(account_id: str, order: dict[str, Any], event: dict[str, Any],
              fees: float = 0.0, path: str | Path | None = None,
              idempotency_key: str | None = None,
              execution_ids: list[str] | tuple[str, ...] | None = None) -> dict[str, Any]:
    account_id = str(account_id or "PAPER-DEFAULT").strip().upper()
    raw_qty = event.get("Fill Quantity")
    raw_price = event.get("Fill Price")
    if any(isinstance(value, bool) for value in (raw_qty, raw_price, fees)):
        raise ValueError("Fill quantity, price, dan fees harus numerik; boolean tidak valid.")
    try:
        qty = float(raw_qty or 0)
        price = float(raw_price or 0)
        fees = float(fees)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Fill quantity, price, dan fees harus numerik.") from exc
    side = str(order.get("Side", "")).strip().upper()
    symbol = str(order.get("Symbol", "")).strip().upper()
    order_id = str(order.get("Order ID", "")).strip()
    if (not all(math.isfinite(x) for x in (qty, price, fees)) or qty <= 0 or price <= 0
            or fees < 0 or side not in {"BUY", "SELL"} or not symbol or len(symbol) > 40
            or any(ch.isspace() for ch in symbol) or not order_id):
        raise ValueError("Fill OMS tidak valid: nilai harus finite, simbol dan identitas wajib valid.")
    gross = qty * price
    if not math.isfinite(gross) or not math.isfinite(gross + fees):
        raise ValueError("Fill notional harus finite; quantity × price overflow.");
    cumulative = float(order.get("Filled Quantity", 0))
    fill_key = str(idempotency_key or f"{order_id}:{cumulative:.10f}").strip()
    if not fill_key or len(fill_key) > 240:
        raise ValueError("Fill idempotency key must be non-empty and at most 240 characters.")
    normalized_execution_ids: list[str] = []
    if execution_ids is not None:
        if not isinstance(execution_ids, (list, tuple)) or not execution_ids:
            raise ValueError("Execution IDs must be a non-empty list for execution-level idempotency.")
        if any(value is None or isinstance(value, bool) for value in execution_ids):
            raise ValueError("Every Execution ID must be a non-null, non-boolean identifier.")
        normalized_execution_ids = [str(value).strip() for value in execution_ids]
        if any(not value or len(value) > 200 for value in normalized_execution_ids):
            raise ValueError("Every Execution ID must be non-empty and at most 200 characters.")
        if len(normalized_execution_ids) != len(set(normalized_execution_ids)):
            raise ValueError("Duplicate Execution IDs are not allowed in one posting.")
    initialize_ledger(path)
    with _db(path) as conn:
        if conn.execute("SELECT 1 FROM portfolio_transactions WHERE fill_key=?", (fill_key,)).fetchone():
            return {"status": "duplicate", "fill_key": fill_key}
        if normalized_execution_ids:
            placeholders = ",".join("?" for _ in normalized_execution_ids)
            known = conn.execute(
                f"SELECT execution_id, fill_key FROM portfolio_execution_ids WHERE account_id=? AND execution_id IN ({placeholders})",
                [account_id, *normalized_execution_ids],
            ).fetchall()
            known_ids = {str(row["execution_id"]) for row in known}
            if known_ids:
                if known_ids == set(normalized_execution_ids):
                    prior_keys = sorted({str(row["fill_key"]) for row in known})
                    return {"status": "duplicate", "fill_key": prior_keys[0] if len(prior_keys) == 1 else None,
                            "duplicate_execution_ids": sorted(known_ids)}
                raise ValueError(
                    "Incremental EMS report overlaps previously posted Execution IDs; submit only unseen executions."
                )
        account = conn.execute(
            "SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)
        ).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        pos = conn.execute(
            "SELECT * FROM portfolio_positions WHERE account_id=? AND symbol=?",
            (account_id, symbol),
        ).fetchone()
        old_qty = float(pos["quantity"]) if pos else 0.0
        avg_cost = float(pos["average_cost"]) if pos else 0.0
        realized = 0.0
        if side == "BUY":
            cash_delta = -(gross + fees)
            new_qty = old_qty + qty
            new_avg = ((old_qty * avg_cost) + gross + fees) / new_qty
            new_realized = float(pos["realized_pnl"]) if pos else 0.0
        else:
            if qty > old_qty + 1e-9:
                raise ValueError(f"SELL ditolak: posisi {symbol} hanya {old_qty:g}, order fill {qty:g}.")
            realized = (price - avg_cost) * qty - fees
            cash_delta = gross - fees
            new_qty = max(0.0, old_qty - qty)
            new_avg = avg_cost if new_qty > 1e-9 else 0.0
            new_realized = (float(pos["realized_pnl"]) if pos else 0.0) + realized
        cash = conn.execute(
            "SELECT COALESCE(SUM(cash_delta),0) FROM portfolio_transactions WHERE account_id=?",
            (account_id,),
        ).fetchone()[0]
        available_cash = float(account["initial_cash"]) + float(cash)
        if not math.isfinite(available_cash) or not all(math.isfinite(x) for x in (new_qty, new_avg, new_realized, cash_delta, realized)):
            raise ValueError("Hasil posting fill menghasilkan nilai portfolio non-finite.")
        if side == "BUY" and gross + fees > available_cash + 1e-9:
            raise ValueError(f"BUY ditolak: cash tersedia {available_cash:.2f}, kebutuhan {gross+fees:.2f}.")
        conn.execute(
            """INSERT INTO portfolio_positions
               (account_id,symbol,quantity,average_cost,realized_pnl,updated_utc)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(account_id,symbol) DO UPDATE SET
                 quantity=excluded.quantity, average_cost=excluded.average_cost,
                 realized_pnl=excluded.realized_pnl, updated_utc=excluded.updated_utc""",
            (account_id, symbol, new_qty, new_avg, new_realized, _now()),
        )
        payload = {
            "fill_key": fill_key, "account_id": account_id, "order_id": order_id,
            "symbol": symbol, "side": side, "quantity": qty, "price": price,
            "fees": fees, "cash_delta": cash_delta, "realized_pnl": realized,
        }
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,
                fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (fill_key, account_id, order_id, _now(), symbol, side, qty, price,
             fees, cash_delta, realized, json.dumps(payload, allow_nan=False)),
        )
        if normalized_execution_ids:
            conn.executemany(
                """INSERT INTO portfolio_execution_ids(account_id, execution_id, fill_key, created_utc)
                   VALUES (?, ?, ?, ?)""",
                [(account_id, execution_id, fill_key, _now()) for execution_id in normalized_execution_ids],
            )
    return {"status": "posted", "fill_key": fill_key, "realized_pnl": realized,
            "cash_delta": cash_delta, "execution_count": len(normalized_execution_ids)}



def post_cash_adjustment(account_id: str, reference_key: str, amount: float,
                         currency: str, description: str,
                         path: str | Path | None = None,
                         transaction_type: str = "CASH_ADJUSTMENT") -> dict[str, Any]:
    """Post an idempotent cash movement with an explicit, auditable event type."""
    account_id = str(account_id or "").strip().upper()
    reference_key = str(reference_key or "").strip()
    currency = str(currency or "").strip().upper()
    description = str(description or "").strip()
    transaction_type = str(transaction_type or "").strip().upper()
    if transaction_type not in {"CASH_ADJUSTMENT", "DIVIDEND"}:
        raise ValueError("Transaction type harus CASH_ADJUSTMENT atau DIVIDEND.")
    if isinstance(amount, bool):
        raise ValueError("Nominal cash adjustment harus numerik; boolean tidak valid.")
    try:
        amount = float(amount)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Nominal cash adjustment harus numerik.") from exc
    if not account_id or not reference_key or not description:
        raise ValueError("Account, reference, dan deskripsi wajib diisi.")
    if len(reference_key) > 160 or len(description) > 240:
        raise ValueError("Reference atau deskripsi terlalu panjang.")
    if not math.isfinite(amount) or amount == 0:
        raise ValueError("Nominal cash adjustment harus non-zero dan finite; positif untuk inflow, negatif untuk outflow.")
    if currency not in {"IDR", "USD", "SGD", "AUD", "EUR", "GBP"}:
        raise ValueError("Currency tidak didukung.")
    fill_key = f"CASH:{reference_key}"
    initialize_ledger(path)
    with _db(path) as conn:
        account = conn.execute("SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        if str(account["currency"]).upper() != currency:
            raise ValueError(f"Currency event {currency} berbeda dari base currency akun {account['currency']}; konversi FX tidak tersedia.")
        existing = conn.execute("SELECT * FROM portfolio_transactions WHERE fill_key=?", (fill_key,)).fetchone()
        if existing:
            if str(existing["account_id"]) != account_id or abs(float(existing["cash_delta"])-amount) > 0.01:
                raise ValueError("Reference sudah digunakan oleh cash adjustment berbeda.")
            return {"status": "duplicate", "fill_key": fill_key}
        current_cash = float(account["initial_cash"]) + float(conn.execute(
            "SELECT COALESCE(SUM(cash_delta),0) FROM portfolio_transactions WHERE account_id=?",
            (account_id,),
        ).fetchone()[0])
        resulting_cash = current_cash + amount
        if not all(math.isfinite(x) for x in (current_cash, resulting_cash)):
            raise ValueError("Cash adjustment menghasilkan saldo non-finite.")
        if amount < 0 and resulting_cash < -1e-9:
            raise ValueError(f"Cash debit ditolak: cash tersedia {current_cash:.2f}, debit {-amount:.2f}.")
        payload = {"type": transaction_type, "reference_key": reference_key,
                   "account_id": account_id, "currency": currency, "amount": amount,
                   "direction": "INFLOW" if amount > 0 else "OUTFLOW",
                   "description": description}
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,
                fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (fill_key, account_id, reference_key, _now(), "CASH",
             transaction_type,
             0.0, 0.0, 0.0, amount, 0.0, json.dumps(payload, allow_nan=False)),
        )
    return {"status": "posted", "fill_key": fill_key, "cash_delta": amount}

def account_snapshot(account_id: str, path: str | Path | None = None) -> dict[str, Any]:
    account_id = str(account_id or "").strip().upper()
    if not account_id:
        raise ValueError("Account ID wajib diisi.")
    initialize_ledger(path)
    with _db(path) as conn:
        account = conn.execute(
            "SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)
        ).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        positions = [dict(r) for r in conn.execute(
            "SELECT * FROM portfolio_positions WHERE account_id=? AND quantity>0 ORDER BY symbol",
            (account_id,),
        ).fetchall()]
        tx = [dict(r) for r in conn.execute(
            """SELECT transaction_id,fill_key,order_id,timestamp_utc,symbol,side,
                      quantity,price,fees,cash_delta,realized_pnl
               FROM portfolio_transactions WHERE account_id=? ORDER BY transaction_id DESC""",
            (account_id,),
        ).fetchall()]
        cash_delta = conn.execute(
            "SELECT COALESCE(SUM(cash_delta),0) FROM portfolio_transactions WHERE account_id=?",
            (account_id,),
        ).fetchone()[0]
        realized_total = conn.execute(
            "SELECT COALESCE(SUM(realized_pnl),0) FROM portfolio_transactions WHERE account_id=?",
            (account_id,),
        ).fetchone()[0]
    return {"account": dict(account), "cash": float(account["initial_cash"])+float(cash_delta),
            "realized_pnl": float(realized_total), "positions": positions, "transactions": tx}


def portfolio_ledger_page() -> None:
    st.title("MULTI-ACCOUNT PORTFOLIO LEDGER")
    st.caption("Persistent paper-account cash, positions, average cost, realized P&L and fill-level transaction audit.")
    accounts = list_accounts()
    with st.expander("Create account", expanded=False):
        with st.form("ulil_create_portfolio_account"):
            a,b,c = st.columns(3)
            account_id = a.text_input("Account ID", placeholder="IDX-PAPER-01")
            account_name = b.text_input("Account name", placeholder="IDX Strategy")
            currency = c.selectbox("Base currency", ["IDR","USD","SGD","AUD","EUR","GBP"])
            initial_cash = st.number_input("Initial cash", min_value=0.0, value=100000000.0, step=1000000.0)
            submitted = st.form_submit_button("CREATE ACCOUNT")
        if submitted:
            try:
                create_account(account_id, account_name, initial_cash, currency)
                st.success("Account dibuat.")
                st.rerun()
            except (ValueError, sqlite3.IntegrityError) as exc:
                st.error(str(exc))
    accounts = list_accounts()
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    selected = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x])
    snap = account_snapshot(selected)
    a,b,c = st.columns(3)
    a.metric("Available cash", f'{snap["account"]["currency"]} {snap["cash"]:,.2f}')
    b.metric("Cumulative realized P&L", f'{snap["realized_pnl"]:,.2f}')
    c.metric("Open positions", len(snap["positions"]))
    pos = pd.DataFrame(snap["positions"])
    if not pos.empty:
        st.subheader("Position valuation")
        marks = []
        for row in snap["positions"]:
            cols = st.columns([1,1,1,1])
            cols[0].write(row["symbol"])
            cols[1].write(f'{row["quantity"]:,.4f}')
            cols[2].write(f'Avg {row["average_cost"]:,.4f}')
            mark = cols[3].number_input(f'Mark · {row["symbol"]}', min_value=0.0,
                value=float(row["average_cost"]), key=f'ledger_mark_{selected}_{row["symbol"]}')
            marks.append({"Symbol":row["symbol"],"Quantity":row["quantity"],
                "Average Cost":row["average_cost"],"Mark Price":mark,
                "Market Value":row["quantity"]*mark,
                "Unrealized P&L":row["quantity"]*(mark-row["average_cost"]),
                "Realized P&L":row["realized_pnl"]})
        valuation = pd.DataFrame(marks)
        st.dataframe(valuation,use_container_width=True,hide_index=True)
        st.metric("Unrealized P&L", f'{valuation["Unrealized P&L"].sum():,.2f}')
        st.metric("Gross market value", f'{valuation["Market Value"].sum():,.2f}')
        st.download_button("EXPORT POSITIONS CSV",valuation.to_csv(index=False).encode(),"ulil_positions.csv","text/csv")
    else:
        st.info("Belum ada posisi. Posisi akan terbentuk dari fill OMS yang berhasil diposting.")
    tx = pd.DataFrame(snap["transactions"])
    st.subheader("Trade transaction ledger")
    if not tx.empty:
        st.dataframe(tx,use_container_width=True,hide_index=True)
        st.download_button("EXPORT TRANSACTIONS CSV",tx.to_csv(index=False).encode(),"ulil_portfolio_transactions.csv","text/csv")
    st.caption(f"Database: {ledger_path()} · Configure persistent storage with ULIL_PORTFOLIO_DB. Fills are paper records; this ledger is not a broker statement.")

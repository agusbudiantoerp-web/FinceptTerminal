from __future__ import annotations

import os
import json
import math
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from datetime import date

try:
    from .fx_cash_valuation import value_fx_cash_balances
except ImportError:  # Streamlit direct-script execution
    from fx_cash_valuation import value_fx_cash_balances


def database_path() -> Path:
    value = os.environ.get("ULIL_FX_LEDGER_DB", "").strip()
    return Path(value).expanduser() if value else Path(".ulil_fx_ledger") / "fx_cash.sqlite3"


def _connect(path=None):
    target = Path(path) if path is not None else database_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize(path=None):
    with _connect(path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS fx_cash_accounts (
            account_id TEXT PRIMARY KEY, account_name TEXT NOT NULL,
            base_currency TEXT NOT NULL, created_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS fx_cash_balances (
            account_id TEXT NOT NULL, currency TEXT NOT NULL,
            quantity REAL NOT NULL DEFAULT 0, base_cost REAL NOT NULL DEFAULT 0,
            updated_utc TEXT NOT NULL,
            PRIMARY KEY(account_id,currency),
            FOREIGN KEY(account_id) REFERENCES fx_cash_accounts(account_id)
        );
        CREATE TABLE IF NOT EXISTS fx_cash_journal (
            journal_id INTEGER PRIMARY KEY AUTOINCREMENT,
            reference_key TEXT NOT NULL UNIQUE, account_id TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL, event_type TEXT NOT NULL,
            currency TEXT NOT NULL, quantity_delta REAL NOT NULL,
            base_cost_delta REAL NOT NULL, base_value REAL NOT NULL,
            realized_fx REAL NOT NULL, description TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            FOREIGN KEY(account_id) REFERENCES fx_cash_accounts(account_id)
        );
        CREATE INDEX IF NOT EXISTS idx_fx_journal_account_time
            ON fx_cash_journal(account_id,timestamp_utc);
        """)


def create_account(account_id: str, account_name: str, base_currency: str, path=None):
    account_id = str(account_id or "").strip().upper()
    account_name = str(account_name or "").strip()
    base_currency = str(base_currency or "").strip().upper()
    if not account_id or not account_name:
        raise ValueError("Account ID dan nama wajib diisi.")
    if len(account_id) > 40 or len(account_name) > 100:
        raise ValueError("Account ID atau nama terlalu panjang.")
    if len(base_currency) != 3 or not base_currency.isalpha():
        raise ValueError("Base currency harus kode ISO 4217 tiga huruf.")
    initialize(path)
    with _connect(path) as conn:
        conn.execute("INSERT INTO fx_cash_accounts VALUES (?,?,?,?)",
                     (account_id, account_name, base_currency, _now()))


def list_accounts(path=None):
    initialize(path)
    with _connect(path) as conn:
        return [dict(x) for x in conn.execute(
            "SELECT * FROM fx_cash_accounts ORDER BY created_utc,account_id").fetchall()]


def _finite(value, label, allow_zero=True):
    if isinstance(value, (bool,)):
        raise ValueError(label + " tidak boleh berupa boolean.")
    number = float(value)
    if not pd.notna(number) or number == float("inf") or number == float("-inf"):
        raise ValueError(label + " harus finite.")
    if number < 0 or (not allow_zero and number <= 0):
        raise ValueError(label + " tidak valid.")
    return number


def _balance(conn, account_id, currency):
    row = conn.execute("SELECT * FROM fx_cash_balances WHERE account_id=? AND currency=?",
                       (account_id, currency)).fetchone()
    return dict(row) if row else {"account_id": account_id, "currency": currency,
                                  "quantity": 0.0, "base_cost": 0.0}


def post_cash_movement(account_id: str, reference_key: str, currency: str,
                       amount: float, fx_rate_to_base: float, direction: str,
                       description: str, path=None):
    account_id = str(account_id or "").strip().upper()
    reference_key = str(reference_key or "").strip()
    currency = str(currency or "").strip().upper()
    direction = str(direction or "").strip().upper()
    description = str(description or "").strip()
    amount = _finite(amount, "Amount", False)
    rate = _finite(fx_rate_to_base, "FX rate", False)
    if not account_id or not reference_key or not description:
        raise ValueError("Account, reference, dan deskripsi wajib diisi.")
    if len(reference_key) > 160 or len(description) > 240:
        raise ValueError("Reference atau deskripsi terlalu panjang.")
    if len(currency) != 3 or not currency.isalpha():
        raise ValueError("Currency harus kode ISO 4217 tiga huruf.")
    if direction not in {"DEPOSIT", "WITHDRAWAL"}:
        raise ValueError("Direction harus DEPOSIT atau WITHDRAWAL.")
    initialize(path)
    with _connect(path) as conn:
        account = conn.execute("SELECT * FROM fx_cash_accounts WHERE account_id=?",
                               (account_id,)).fetchone()
        if not account:
            raise ValueError("FX cash account tidak ditemukan.")
        existing = conn.execute("SELECT * FROM fx_cash_journal WHERE reference_key=?",
                                 (reference_key,)).fetchone()
        if existing:
            if existing["account_id"] != account_id:
                raise ValueError("Reference sudah digunakan akun lain.")
            return {"status": "duplicate", "reference_key": reference_key}
        balance = _balance(conn, account_id, currency)
        base_value = amount * rate
        if not math.isfinite(base_value):
            raise ValueError("Base value overflow; periksa nominal dan kurs FX.")
        if direction == "DEPOSIT":
            q_delta, cost_delta, realized = amount, base_value, 0.0
        else:
            if balance["quantity"] + 1e-9 < amount:
                raise ValueError(f"Saldo {currency} tidak cukup.")
            avg_cost = balance["base_cost"] / balance["quantity"] if balance["quantity"] > 1e-12 else 0.0
            q_delta, cost_delta = -amount, -amount * avg_cost
            realized = base_value - amount * avg_cost
        new_q = balance["quantity"] + q_delta
        new_cost = balance["base_cost"] + cost_delta
        if new_q < -1e-8 or new_cost < -1e-6:
            raise ValueError("Pergerakan menghasilkan saldo atau basis biaya negatif.")
        if new_q <= 1e-10:
            new_q, new_cost = 0.0, 0.0
        conn.execute("""INSERT INTO fx_cash_balances VALUES (?,?,?,?,?)
            ON CONFLICT(account_id,currency) DO UPDATE SET
            quantity=excluded.quantity,base_cost=excluded.base_cost,updated_utc=excluded.updated_utc""",
            (account_id,currency,new_q,new_cost,_now()))
        payload = {"fx_rate_to_base": rate, "direction": direction, "amount": amount}
        conn.execute("""INSERT INTO fx_cash_journal
            (reference_key,account_id,timestamp_utc,event_type,currency,quantity_delta,
             base_cost_delta,base_value,realized_fx,description,payload_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (reference_key,account_id,_now(),direction,currency,q_delta,cost_delta,
             base_value,realized,description,json.dumps(payload, allow_nan=False)))
    return {"status":"posted","reference_key":reference_key,"realized_fx":realized,
            "balance":new_q,"base_cost":new_cost}


def post_fx_conversion(account_id: str, reference_key: str, source_currency: str,
                       source_amount: float, destination_currency: str,
                       destination_amount: float, source_rate_to_base: float,
                       destination_rate_to_base: float, fee_base: float = 0.0,
                       description: str = "FX conversion", path=None):
    account_id = str(account_id or "").strip().upper()
    reference_key = str(reference_key or "").strip()
    source_currency = str(source_currency or "").strip().upper()
    destination_currency = str(destination_currency or "").strip().upper()
    source_amount = _finite(source_amount, "Source amount", False)
    destination_amount = _finite(destination_amount, "Destination amount", False)
    source_rate = _finite(source_rate_to_base, "Source FX rate", False)
    destination_rate = _finite(destination_rate_to_base, "Destination FX rate", False)
    fee_base = _finite(fee_base, "Fee base", True)
    if not account_id or not reference_key or not description:
        raise ValueError("Account, reference, dan description wajib diisi.")
    if source_currency == destination_currency:
        raise ValueError("Mata uang sumber dan tujuan harus berbeda.")
    if any(len(x) != 3 or not x.isalpha() for x in (source_currency,destination_currency)):
        raise ValueError("Currency harus kode ISO 4217 tiga huruf.")
    initialize(path)
    with _connect(path) as conn:
        if not conn.execute("SELECT 1 FROM fx_cash_accounts WHERE account_id=?",(account_id,)).fetchone():
            raise ValueError("FX cash account tidak ditemukan.")
        # A conversion is represented by an OUT/IN journal pair. Check both
        # legs before touching balances so retries can never apply it twice.
        existing = conn.execute(
            "SELECT reference_key,account_id FROM fx_cash_journal WHERE reference_key IN (?,?)",
            (reference_key+":OUT", reference_key+":IN")
        ).fetchall()
        if existing:
            found = {row["reference_key"]: row["account_id"] for row in existing}
            expected = {reference_key+":OUT", reference_key+":IN"}
            if set(found) == expected and all(owner == account_id for owner in found.values()):
                return {"status":"duplicate","reference_key":reference_key}
            if any(owner != account_id for owner in found.values()):
                raise ValueError("Reference konversi sudah digunakan akun lain.")
            raise sqlite3.IntegrityError("Journal FX conversion tidak lengkap; periksa ledger sebelum retry.")
        src = _balance(conn,account_id,source_currency)
        dst = _balance(conn,account_id,destination_currency)
        if src["quantity"] + 1e-9 < source_amount:
            raise ValueError(f"Saldo {source_currency} tidak cukup.")
        avg_source_basis = src["base_cost"] / src["quantity"] if src["quantity"] > 1e-12 else 0.0
        source_cost = source_amount * avg_source_basis
        destination_fair_value = destination_amount * destination_rate
        source_fair_value = source_amount * source_rate
        if any(not pd.notna(x) or x in (float("inf"), float("-inf"))
               for x in (source_cost, destination_fair_value, source_fair_value)):
            raise ValueError("FX conversion menghasilkan nilai non-finite; periksa nominal dan kurs.")
        realized = destination_fair_value - source_cost - fee_base
        if not pd.notna(realized) or realized in (float("inf"), float("-inf")):
            raise ValueError("Realized FX overflow; periksa nominal, kurs, dan biaya.")
        new_src_q = src["quantity"] - source_amount
        new_src_cost = src["base_cost"] - source_cost
        new_dst_q = dst["quantity"] + destination_amount
        new_dst_cost = dst["base_cost"] + source_cost + fee_base
        if new_src_q <= 1e-10:
            new_src_q, new_src_cost = 0.0, 0.0
        conn.execute("""INSERT INTO fx_cash_balances VALUES (?,?,?,?,?)
            ON CONFLICT(account_id,currency) DO UPDATE SET
            quantity=excluded.quantity,base_cost=excluded.base_cost,updated_utc=excluded.updated_utc""",
            (account_id,source_currency,new_src_q,max(0.0,new_src_cost),_now()))
        conn.execute("""INSERT INTO fx_cash_balances VALUES (?,?,?,?,?)
            ON CONFLICT(account_id,currency) DO UPDATE SET
            quantity=excluded.quantity,base_cost=excluded.base_cost,updated_utc=excluded.updated_utc""",
            (account_id,destination_currency,new_dst_q,new_dst_cost,_now()))
        import json
        payload = {"source_amount":source_amount,"destination_amount":destination_amount,
                   "source_rate_to_base":source_rate,"destination_rate_to_base":destination_rate,
                   "source_fair_value_base":source_fair_value,
                   "source_cost_base":source_cost,"destination_fair_value_base":destination_fair_value,
                   "fee_base":fee_base,"realized_fx":realized}
        rows = [
            (reference_key+":OUT",account_id,_now(),"FX_CONVERSION_OUT",source_currency,
             -source_amount,-source_cost,source_fair_value,0.0,description,json.dumps(payload,allow_nan=False)),
            (reference_key+":IN",account_id,_now(),"FX_CONVERSION_IN",destination_currency,
             destination_amount,source_cost+fee_base,destination_fair_value,realized,description,json.dumps(payload,allow_nan=False))
        ]
        # The OUT/IN journal pair is committed atomically.
        conn.execute("""INSERT INTO fx_cash_journal
            (reference_key,account_id,timestamp_utc,event_type,currency,quantity_delta,
             base_cost_delta,base_value,realized_fx,description,payload_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",rows[0])
        conn.execute("""INSERT INTO fx_cash_journal
            (reference_key,account_id,timestamp_utc,event_type,currency,quantity_delta,
             base_cost_delta,base_value,realized_fx,description,payload_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",rows[1])
    return {"status":"posted","reference_key":reference_key,"realized_fx":realized,
            "source_balance":new_src_q,"destination_balance":new_dst_q}


def account_snapshot(account_id: str, path=None):
    account_id = str(account_id or "").strip().upper()
    if not account_id:
        raise ValueError("Account ID wajib diisi.")
    initialize(path)
    with _connect(path) as conn:
        account = conn.execute("SELECT * FROM fx_cash_accounts WHERE account_id=?",(account_id,)).fetchone()
        if not account:
            raise ValueError("FX cash account tidak ditemukan.")
        balances = [dict(x) for x in conn.execute(
            "SELECT * FROM fx_cash_balances WHERE account_id=? ORDER BY currency",(account_id,)).fetchall()]
        journal = [dict(x) for x in conn.execute(
            "SELECT * FROM fx_cash_journal WHERE account_id=? ORDER BY journal_id DESC",(account_id,)).fetchall()]
    for row in balances:
        row["average_cost_to_base"] = row["base_cost"] / row["quantity"] if row["quantity"] else 0.0
    return {"account":dict(account),"balances":balances,"journal":journal}


def fx_cash_ledger_page():
    st.title("MULTI-CURRENCY CASH & FX ACCOUNTING")
    st.caption("Separate currency cash sub-ledger with immutable movement journal and average-cost FX realization.")
    accounts = list_accounts()
    with st.expander("Create FX cash account",expanded=False):
        with st.form("ulil_fx_cash_create"):
            a,b,c = st.columns(3)
            aid = a.text_input("Account ID",placeholder="GLOBAL-CASH-01")
            name = b.text_input("Account name",placeholder="Global liquidity")
            base = c.text_input("Base currency",value="IDR",max_chars=3)
            submit = st.form_submit_button("CREATE FX CASH ACCOUNT")
        if submit:
            try:
                create_account(aid,name,base)
                st.success("FX cash account dibuat.")
                st.rerun()
            except (ValueError,sqlite3.IntegrityError) as exc:
                st.error(str(exc))
    accounts = list_accounts()
    if not accounts:
        st.info("Buat FX cash account untuk memulai.")
        return
    labels = {x["account_id"]:f'{x["account_id"]} · {x["account_name"]} · {x["base_currency"]}' for x in accounts}
    account_id = st.selectbox("FX cash account",list(labels),format_func=lambda x:labels[x])
    snap = account_snapshot(account_id)
    st.subheader("Currency balances")
    bal = pd.DataFrame(snap["balances"])
    if not bal.empty:
        st.dataframe(bal,use_container_width=True,hide_index=True)
    st.subheader("Open FX cash valuation & unrealized FX P&L")
    st.caption("Mark existing currency balances using dated user-supplied FX rates. This is a read-only valuation; it does not post or alter ledger balances.")
    fx_file = st.file_uploader(
        "Upload FX rates CSV (Currency, Rate to Base, Valuation Date)",
        type=["csv"], key="ulil_fx_cash_valuation_rates")
    if fx_file is not None:
        as_of = st.date_input("Cash FX valuation date", value=date.today(),
                              max_value=date.today(), key="ulil_fx_cash_valuation_asof")
        max_age = st.number_input("Maximum FX rate age (days)", min_value=0,
                                  max_value=60, value=3, key="ulil_fx_cash_valuation_age")
        try:
            valuation = value_fx_cash_balances(
                snap["account"], snap["balances"], pd.read_csv(fx_file),
                as_of, int(max_age))
            v1, v2, v3 = st.columns(3)
            v1.metric("CURRENT CASH VALUE", f'{valuation["current_base_value"]:,.2f} {valuation["base_currency"]}')
            v2.metric("HISTORICAL BASE COST", f'{valuation["base_cost"]:,.2f} {valuation["base_currency"]}')
            v3.metric("UNREALIZED FX P&L", f'{valuation["unrealized_fx_pnl"]:+,.2f} {valuation["base_currency"]}')
            if valuation["stale_currency_count"]:
                st.warning(f'{valuation["stale_currency_count"]} currency rates are stale; review before relying on the valuation.')
            st.dataframe(valuation["positions"], use_container_width=True, hide_index=True)
            st.download_button("EXPORT FX CASH VALUATION CSV",
                valuation["positions"].to_csv(index=False).encode("utf-8"),
                "ulil_fx_cash_valuation.csv", "text/csv")
        except (ValueError, KeyError, TypeError) as exc:
            st.error(str(exc))
    with st.expander("Post deposit / withdrawal"):
        with st.form("ulil_fx_cash_movement"):
            a,b,c = st.columns(3)
            ref = a.text_input("Unique reference")
            currency = b.text_input("Currency",value=snap["account"]["base_currency"],max_chars=3)
            direction = c.selectbox("Direction",["DEPOSIT","WITHDRAWAL"])
            d,e = st.columns(2)
            amount = d.number_input("Amount",min_value=0.0,value=0.0)
            rate = e.number_input("FX rate to base",min_value=0.00000001,value=1.0,format="%.8f")
            desc = st.text_input("Description")
            submit = st.form_submit_button("POST CASH MOVEMENT")
        if submit:
            try:
                result = post_cash_movement(account_id,ref,currency,amount,rate,direction,desc)
                st.success(f'{result["status"]} · realized FX {result["realized_fx"]:,.4f}')
                st.rerun()
            except (ValueError,sqlite3.IntegrityError) as exc:
                st.error(str(exc))
    with st.expander("Post FX conversion"):
        with st.form("ulil_fx_conversion"):
            a,b,c = st.columns(3)
            ref = a.text_input("Unique conversion reference")
            src = b.text_input("Source currency",value=snap["account"]["base_currency"],max_chars=3)
            dst = c.text_input("Destination currency",value="USD",max_chars=3)
            d,e,f = st.columns(3)
            src_amt = d.number_input("Source amount",min_value=0.0,value=0.0)
            dst_amt = e.number_input("Destination amount",min_value=0.0,value=0.0)
            fee = f.number_input("Fee (base currency)",min_value=0.0,value=0.0)
            g,h = st.columns(2)
            src_rate = g.number_input("Source FX to base",min_value=0.00000001,value=1.0,format="%.8f")
            dst_rate = h.number_input("Destination FX to base",min_value=0.00000001,value=15000.0,format="%.8f")
            desc = st.text_input("Conversion description")
            submit = st.form_submit_button("POST FX CONVERSION")
        if submit:
            try:
                result = post_fx_conversion(account_id,ref,src,src_amt,dst,dst_amt,src_rate,dst_rate,fee,desc)
                st.success(f'{result["status"]} · realized FX {result["realized_fx"]:,.4f} base')
                st.rerun()
            except (ValueError,sqlite3.IntegrityError) as exc:
                st.error(str(exc))
    st.subheader("Immutable FX cash journal")
    journal = pd.DataFrame(snap["journal"])
    if not journal.empty:
        st.dataframe(journal,use_container_width=True,hide_index=True)
        st.download_button("EXPORT FX CASH JOURNAL",journal.to_csv(index=False).encode("utf-8"),
                           "ulil_fx_cash_journal.csv","text/csv")
    st.caption(f"Database: {database_path()} · Separate from OMS portfolio ledger until reconciliation is explicitly implemented.")

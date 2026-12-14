from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import pandas as pd
import streamlit as st

from institutional_fx_valuation import build_multicurrency_valuation
from fx_cash_reconciliation import audit_fx_cash_ledger


def build_consolidated_nav(oms: dict, fx: dict, price_marks: pd.DataFrame,
                           fx_rates: pd.DataFrame, as_of: date,
                           cash_source: str, max_age_days: int = 3,
                           tolerance: float = 0.01) -> dict:
    source = str(cash_source).strip().upper()
    if source not in {"OMS", "FX_LEDGER"}:
        raise ValueError("Cash source harus OMS atau FX_LEDGER.")
    base = str(oms["account"]["currency"]).strip().upper()
    if base != str(fx["account"]["base_currency"]).strip().upper():
        raise ValueError("Base currency OMS dan FX ledger harus sama.")
    if max_age_days < 0 or tolerance < 0:
        raise ValueError("Batas usia dan toleransi tidak boleh negatif.")
    audit = audit_fx_cash_ledger(fx["account"]["account_id"])
    if audit["status"] != "PASS":
        raise ValueError("FX cash ledger integrity audit tidak PASS; NAV diblokir.")
    fx_base = next((float(x["quantity"]) for x in fx["balances"] if x["currency"] == base), 0.0)
    oms_cash = float(oms["cash"])
    difference = oms_cash - fx_base
    cash_status = "MATCHED" if abs(difference) <= tolerance else "CASH_MISMATCH"
    account = dict(oms["account"])
    account["cash"] = 0.0
    securities = build_multicurrency_valuation(
        account, oms["positions"], price_marks, fx_rates, as_of, max_age_days
    )
    rates = securities["fx_rates"].set_index("Currency").to_dict("index")
    cash_rows = []
    missing = []
    for balance in fx["balances"]:
        currency = str(balance["currency"]).upper()
        if currency not in rates:
            missing.append(currency)
            continue
        rate = float(rates[currency]["Rate to Base"])
        qty = float(balance["quantity"])
        carrying = float(balance["base_cost"])
        cash_rows.append({
            "Currency": currency, "Quantity": qty, "FX Rate": rate,
            "Market Value (Base)": qty * rate, "Carrying Cost (Base)": carrying,
            "Unrealized FX (Base)": qty * rate - carrying,
            "FX Date": rates[currency]["Valuation Date"],
            "FX Status": rates[currency]["FX Status"],
        })
    if source == "FX_LEDGER" and missing:
        raise ValueError("FX rate tidak tersedia untuk cash currency: " + ", ".join(sorted(missing)))
    cash_frame = pd.DataFrame(cash_rows)
    if source == "OMS":
        cash_value = oms_cash
        cash_cost = oms_cash
        cash_detail = pd.DataFrame([{"Currency": base, "Quantity": oms_cash,
            "FX Rate": 1.0, "Market Value (Base)": oms_cash,
            "Carrying Cost (Base)": oms_cash, "Unrealized FX (Base)": 0.0,
            "FX Date": as_of.isoformat(), "FX Status": "LEDGER_BASE"}])
    else:
        cash_value = float(cash_frame["Market Value (Base)"].sum()) if not cash_frame.empty else 0.0
        cash_cost = float(cash_frame["Carrying Cost (Base)"].sum()) if not cash_frame.empty else 0.0
        cash_detail = cash_frame
    security_value = float(securities["market_value_base"])
    security_cost = float(securities["positions"]["Cost Basis at Current FX (Base)"].sum()) if not securities["positions"].empty else 0.0
    nav = cash_value + security_value
    if not pd.notna(nav) or nav <= 0:
        raise ValueError("Consolidated NAV harus finite dan positif.")
    positions = securities["positions"].copy()
    if not positions.empty:
        positions["Portfolio Weight (%)"] = positions["Market Value (Base)"] / nav * 100.0
    if not cash_detail.empty:
        cash_detail["Portfolio Weight (%)"] = cash_detail["Market Value (Base)"] / nav * 100.0
    stale_cash = int((cash_detail["FX Status"] == "STALE").sum()) if not cash_detail.empty else 0
    return {
        "base_currency": base, "cash_source": source, "cash_value": cash_value,
        "cash_cost": cash_cost, "cash_unrealized": cash_value - cash_cost,
        "security_value": security_value, "security_cost": security_cost,
        "security_unrealized": security_value - security_cost, "nav": nav,
        "total_cost": cash_cost + security_cost, "total_unrealized": nav - cash_cost - security_cost,
        "cash_reconciliation": cash_status, "oms_cash": oms_cash, "fx_base_cash": fx_base,
        "cash_difference": difference, "cash_detail": cash_detail,
        "positions": positions, "fx_rates": securities["fx_rates"],
        "stale_price_count": securities["stale_price_count"],
        "stale_security_fx_count": securities["stale_fx_count"],
        "stale_cash_fx_count": stale_cash,
        "stale_count": securities["stale_price_count"] + securities["stale_fx_count"] + stale_cash,
    }



def nav_snapshot_db_path() -> Path:
    configured = os.environ.get("ULIL_NAV_SNAPSHOT_DB", "").strip()
    return Path(configured).expanduser() if configured else Path(".ulil_nav") / "nav_snapshots.sqlite3"


def initialize_nav_snapshot_store(path: str | Path | None = None) -> None:
    target = Path(path) if path is not None else nav_snapshot_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(target), timeout=20) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS nav_snapshots (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_key TEXT NOT NULL UNIQUE, oms_account_id TEXT NOT NULL,
            fx_account_id TEXT NOT NULL, as_of TEXT NOT NULL, payload_json TEXT NOT NULL,
            previous_hash TEXT NOT NULL, record_hash TEXT NOT NULL, created_utc TEXT NOT NULL)""")
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_nav_snapshot_scope
            ON nav_snapshots(oms_account_id, fx_account_id, snapshot_id)""")


def _nav_snapshot_payload(oms_account_id: str, fx_account_id: str, as_of: date, result: dict) -> dict:
    if not isinstance(as_of, date):
        raise ValueError("NAV snapshot date must be a date.")
    payload = {
        "oms_account_id": str(oms_account_id or "").strip().upper(),
        "fx_account_id": str(fx_account_id or "").strip().upper(),
        "as_of": as_of.isoformat(),
        "base_currency": str(result.get("base_currency", "")).strip().upper(),
        "cash_source": str(result.get("cash_source", "")).strip().upper(),
        "cash_value": float(result["cash_value"]), "security_value": float(result["security_value"]),
        "nav": float(result["nav"]), "total_cost": float(result["total_cost"]),
        "total_unrealized": float(result["total_unrealized"]),
        "cash_reconciliation": str(result["cash_reconciliation"]).strip().upper(),
        "cash_difference": float(result["cash_difference"]), "stale_count": int(result["stale_count"]),
    }
    if not payload["oms_account_id"] or not payload["fx_account_id"] or not payload["base_currency"]:
        raise ValueError("Account IDs and base currency are required for a NAV snapshot.")
    if payload["cash_source"] not in {"OMS", "FX_LEDGER"}:
        raise ValueError("Invalid NAV cash source.")
    numeric = ("cash_value", "security_value", "nav", "total_cost", "total_unrealized", "cash_difference")
    if not all(math.isfinite(payload[key]) for key in numeric):
        raise ValueError("NAV snapshot values must be finite.")
    if payload["stale_count"] < 0 or payload["nav"] <= 0:
        raise ValueError("NAV must be positive and stale count cannot be negative.")
    return payload


def save_nav_snapshot(oms_account_id: str, fx_account_id: str, as_of: date,
                      result: dict, path: str | Path | None = None) -> dict:
    payload = _nav_snapshot_payload(oms_account_id, fx_account_id, as_of, result)
    payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    snapshot_key = "|".join((payload["oms_account_id"], payload["fx_account_id"],
                             payload["as_of"], payload["cash_source"]))
    initialize_nav_snapshot_store(path)
    target = Path(path) if path is not None else nav_snapshot_db_path()
    with sqlite3.connect(str(target), timeout=20) as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute("SELECT payload_json, record_hash FROM nav_snapshots WHERE snapshot_key=?",
                                (snapshot_key,)).fetchone()
        if existing:
            if existing[0] != payload_json:
                raise ValueError("Snapshot key already exists with different NAV values; use a new valuation date.")
            return {"status": "EXISTS", "snapshot_key": snapshot_key, "record_hash": existing[1]}
        previous = conn.execute("""SELECT record_hash FROM nav_snapshots
            WHERE oms_account_id=? AND fx_account_id=? ORDER BY snapshot_id DESC LIMIT 1""",
            (payload["oms_account_id"], payload["fx_account_id"])).fetchone()
        previous_hash = previous[0] if previous else "GENESIS"
        created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record_hash = hashlib.sha256("|".join((previous_hash, payload_json, created_utc)).encode("utf-8")).hexdigest()
        conn.execute("""INSERT INTO nav_snapshots
            (snapshot_key, oms_account_id, fx_account_id, as_of, payload_json, previous_hash, record_hash, created_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (snapshot_key, payload["oms_account_id"], payload["fx_account_id"], payload["as_of"],
             payload_json, previous_hash, record_hash, created_utc))
    return {"status": "SAVED", "snapshot_key": snapshot_key, "record_hash": record_hash}


def list_nav_snapshots(oms_account_id: str, fx_account_id: str, path: str | Path | None = None) -> pd.DataFrame:
    initialize_nav_snapshot_store(path)
    target = Path(path) if path is not None else nav_snapshot_db_path()
    with sqlite3.connect(str(target), timeout=20) as conn:
        rows = conn.execute("""SELECT snapshot_id, as_of, payload_json, previous_hash, record_hash, created_utc
            FROM nav_snapshots WHERE oms_account_id=? AND fx_account_id=? ORDER BY snapshot_id DESC""",
            (str(oms_account_id).strip().upper(), str(fx_account_id).strip().upper())).fetchall()
    return pd.DataFrame([{"Snapshot ID": r[0], **json.loads(r[2]), "Previous Hash": r[3],
                          "Record Hash": r[4], "Created UTC": r[5]} for r in rows])


def verify_nav_snapshot_chain(oms_account_id: str, fx_account_id: str, path: str | Path | None = None) -> dict:
    initialize_nav_snapshot_store(path)
    target = Path(path) if path is not None else nav_snapshot_db_path()
    with sqlite3.connect(str(target), timeout=20) as conn:
        rows = conn.execute("""SELECT payload_json, previous_hash, record_hash, created_utc
            FROM nav_snapshots WHERE oms_account_id=? AND fx_account_id=? ORDER BY snapshot_id""",
            (str(oms_account_id).strip().upper(), str(fx_account_id).strip().upper())).fetchall()
    previous = "GENESIS"
    for index, (payload_json, previous_hash, record_hash, created_utc) in enumerate(rows, start=1):
        expected = hashlib.sha256("|".join((previous, payload_json, created_utc)).encode("utf-8")).hexdigest()
        if previous_hash != previous or record_hash != expected:
            return {"status": "FAIL", "verified_records": index - 1, "total_records": len(rows), "failed_record": index}
        previous = record_hash
    return {"status": "PASS", "verified_records": len(rows), "total_records": len(rows), "failed_record": None}


def institutional_nav_consolidation_page() -> None:
    from portfolio_ledger import list_accounts as list_oms_accounts, account_snapshot as oms_snapshot
    from fx_cash_ledger import list_accounts as list_fx_accounts, account_snapshot as fx_snapshot

    st.title("INSTITUTIONAL PORTFOLIO NAV CONSOLIDATION")
    st.caption("Consolidated NAV with explicit cash-source election. OMS cash and FX sub-ledger cash are never added together.")
    oms_accounts, fx_accounts = list_oms_accounts(), list_fx_accounts()
    if not oms_accounts or not fx_accounts:
        st.info("Buat minimal satu OMS account dan satu FX cash account terlebih dahulu.")
        return
    l, r = st.columns(2)
    oms_labels = {x["account_id"]: f'{x["account_id"]} · {x["account_name"]} · {x["currency"]}' for x in oms_accounts}
    fx_labels = {x["account_id"]: f'{x["account_id"]} · {x["account_name"]} · {x["base_currency"]}' for x in fx_accounts}
    oid = l.selectbox("OMS account", list(oms_labels), format_func=lambda x: oms_labels[x])
    fid = r.selectbox("FX cash account", list(fx_labels), format_func=lambda x: fx_labels[x])
    if oms_labels[oid].split(" · ")[-1] != fx_labels[fid].split(" · ")[-1]:
        st.error("Base currency kedua akun harus sama.")
        return
    oms, fx = oms_snapshot(oid), fx_snapshot(fid)
    as_of = st.date_input("NAV valuation date", value=date.today(), max_value=date.today(), key="ulil_consolidated_nav_date")
    max_age = st.number_input("Maximum mark age (days)", min_value=0, max_value=365, value=3, key="ulil_consolidated_nav_age")
    tolerance = st.number_input("Cash reconciliation tolerance", min_value=0.0, value=0.01, key="ulil_consolidated_nav_tol")
    source = st.radio("Cash source of truth (choose one; never combine)", ["OMS", "FX_LEDGER"],
                      format_func=lambda x: "OMS cash only" if x == "OMS" else "FX Cash Ledger only")
    st.caption("Price CSV: Symbol, Price, Currency, Valuation Date. FX CSV: Currency, Rate to Base, Valuation Date.")
    p, f = st.columns(2)
    price_file = p.file_uploader("Security price marks CSV", type=["csv"], key="ulil_consolidated_nav_prices")
    fx_file = f.file_uploader("FX rates CSV", type=["csv"], key="ulil_consolidated_nav_fx")
    if price_file is None or fx_file is None:
        st.info("Unggah price marks dan FX rates eksplisit untuk melanjutkan valuasi.")
        return
    try:
        result = build_consolidated_nav(oms, fx, pd.read_csv(price_file), pd.read_csv(fx_file),
                                        as_of, source, int(max_age), float(tolerance))
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        st.error(str(exc))
        return
    if result["cash_reconciliation"] != "MATCHED":
        st.warning(f'OMS cash {result["oms_cash"]:,.2f} vs FX base cash {result["fx_base_cash"]:,.2f}; difference {result["cash_difference"]:,.2f} {result["base_currency"]}. NAV uses {source} only.')
    k = st.columns(4)
    k[0].metric("CONSOLIDATED NAV", f'{result["nav"]:,.2f} {result["base_currency"]}')
    k[1].metric("CASH ({})".format(source), f'{result["cash_value"]:,.2f}')
    k[2].metric("SECURITIES MV", f'{result["security_value"]:,.2f}')
    k[3].metric("TOTAL UNREALIZED", f'{result["total_unrealized"]:+,.2f}')
    st.caption(f'Cost basis: {result["total_cost"]:,.2f} {result["base_currency"]} · Stale inputs: {result["stale_count"]}')
    if result["stale_count"]:
        st.warning("NAV mengandung mark/kurs stale. Tinjau sebelum digunakan sebagai angka resmi.")
    st.subheader("Cash valuation")
    st.dataframe(result["cash_detail"], use_container_width=True, hide_index=True)
    st.subheader("Security valuation")
    st.dataframe(result["positions"], use_container_width=True, hide_index=True)
    st.download_button("EXPORT CONSOLIDATED NAV CASH", result["cash_detail"].to_csv(index=False).encode(),
                       "ulil_consolidated_nav_cash.csv", "text/csv")
    st.download_button("EXPORT CONSOLIDATED NAV POSITIONS", result["positions"].to_csv(index=False).encode(),
                       "ulil_consolidated_nav_positions.csv", "text/csv")
    summary = pd.DataFrame([{"As Of":as_of.isoformat(),"Account":oid,"FX Account":fid,
        "Base Currency":result["base_currency"],"Cash Source":source,"Cash":result["cash_value"],
        "Securities":result["security_value"],"NAV":result["nav"],"Total Cost":result["total_cost"],
        "Total Unrealized":result["total_unrealized"],"Cash Reconciliation":result["cash_reconciliation"],
        "Stale Inputs":result["stale_count"]}])
    st.download_button("EXPORT NAV CONTROL SUMMARY", summary.to_csv(index=False).encode(),
                       "ulil_consolidated_nav_summary.csv", "text/csv")

    st.subheader("NAV snapshot history & integrity audit")
    st.caption("Snapshot tersimpan di SQLite lokal. Hash berantai mendeteksi perubahan record; bukan tanda tangan digital atau pengganti backup eksternal.")
    if st.button("SAVE NAV SNAPSHOT", key="ulil_save_nav_snapshot"):
        try:
            saved = save_nav_snapshot(oid, fid, as_of, result)
            if saved["status"] == "SAVED":
                st.success(f'Snapshot tersimpan · SHA-256 {saved["record_hash"][:16]}…')
            else:
                st.info("Snapshot identik sudah ada; tidak dibuat duplikat.")
        except (ValueError, sqlite3.Error, OSError) as exc:
            st.error(f"Gagal menyimpan snapshot: {exc}")
    history = list_nav_snapshots(oid, fid)
    integrity = verify_nav_snapshot_chain(oid, fid)
    audit_col, count_col = st.columns(2)
    audit_col.metric("SNAPSHOT CHAIN", integrity["status"])
    count_col.metric("SAVED SNAPSHOTS", integrity["total_records"])
    if integrity["status"] != "PASS":
        st.error(f'Integritas riwayat gagal pada record {integrity["failed_record"]}.')
    elif integrity["total_records"]:
        st.success(f'{integrity["verified_records"]} snapshot terverifikasi.')
    if not history.empty:
        st.dataframe(history.drop(columns=["Previous Hash", "Record Hash"]),
                     use_container_width=True, hide_index=True)
        st.download_button("EXPORT NAV SNAPSHOT HISTORY", history.to_csv(index=False).encode("utf-8"),
                           "ulil_nav_snapshot_history.csv", "text/csv")


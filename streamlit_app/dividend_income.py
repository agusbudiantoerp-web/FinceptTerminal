from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from datetime import date
from typing import Any

import pandas as pd
import streamlit as st


COLUMNS = ["account_id", "symbol", "ex_date", "pay_date", "currency", "gross_amount",
           "withholding", "net_amount", "status", "notes"]


def database_path() -> Path:
    configured = os.environ.get("ULIL_DIVIDEND_DB", "").strip()
    return Path(configured).expanduser() if configured else Path(".ulil_dividends") / "dividends.sqlite3"


def _connect(path: str | Path | None = None) -> sqlite3.Connection:
    target = Path(path) if path is not None else database_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=20)
    conn.row_factory = sqlite3.Row
    return conn


def initialize(path: str | Path | None = None) -> None:
    with _connect(path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS dividend_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id TEXT NOT NULL, symbol TEXT NOT NULL,
            ex_date TEXT NOT NULL, pay_date TEXT NOT NULL,
            currency TEXT NOT NULL, gross_amount REAL NOT NULL,
            withholding REAL NOT NULL, net_amount REAL NOT NULL,
            status TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '',
            created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(account_id,symbol,ex_date,pay_date,currency,gross_amount)
        )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_dividend_account_date ON dividend_events(account_id,pay_date)")


def validate_event(event: dict[str, Any]) -> dict[str, Any]:
    row = {k: event.get(k) for k in COLUMNS}
    row["account_id"] = str(row["account_id"] or "").strip().upper()
    row["symbol"] = str(row["symbol"] or "").strip().upper()
    row["currency"] = str(row["currency"] or "").strip().upper()
    row["status"] = str(row["status"] or "EXPECTED").strip().upper()
    row["notes"] = str(row["notes"] or "").strip()
    if not row["account_id"] or not row["symbol"]:
        raise ValueError("Account ID dan symbol wajib diisi.")
    if len(row["account_id"]) > 40 or len(row["symbol"]) > 40:
        raise ValueError("Account ID atau symbol terlalu panjang.")
    if row["currency"] not in {"IDR", "USD", "SGD", "AUD", "EUR", "GBP"}:
        raise ValueError("Currency tidak didukung.")
    if row["status"] not in {"EXPECTED", "RECEIVED", "CANCELLED"}:
        raise ValueError("Status harus EXPECTED, RECEIVED, atau CANCELLED.")
    try:
        ex = pd.Timestamp(row["ex_date"]).date()
        pay = pd.Timestamp(row["pay_date"]).date()
        gross, tax, net = float(row["gross_amount"]), float(row["withholding"]), float(row["net_amount"])
    except (TypeError, ValueError):
        raise ValueError("Tanggal dan nominal dividen harus valid.")
    if pay < ex:
        raise ValueError("Pay date tidak boleh lebih awal dari ex-date.")
    if not all(pd.notna(x) for x in (gross, tax, net)) or gross < 0 or tax < 0 or tax > gross + 1e-9:
        raise ValueError("Gross/withholding tidak valid.")
    if abs(net - (gross - tax)) > max(0.01, gross * 1e-8):
        raise ValueError("Net amount harus sama dengan gross amount dikurangi withholding.")
    row.update(ex_date=ex.isoformat(), pay_date=pay.isoformat(), gross_amount=gross,
               withholding=tax, net_amount=net)
    return row


def add_event(event: dict[str, Any], path: str | Path | None = None) -> int:
    row = validate_event(event)
    initialize(path)
    with _connect(path) as conn:
        cur = conn.execute("""INSERT INTO dividend_events
            (account_id,symbol,ex_date,pay_date,currency,gross_amount,withholding,net_amount,status,notes)
            VALUES (:account_id,:symbol,:ex_date,:pay_date,:currency,:gross_amount,:withholding,:net_amount,:status,:notes)""", row)
        return int(cur.lastrowid)


def import_events(frame: pd.DataFrame, path: str | Path | None = None,
                  expected_account_id: str | None = None) -> tuple[int, list[str]]:
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Kolom CSV hilang: " + ", ".join(missing))
    added, errors = 0, []
    for idx, row in frame.iterrows():
        try:
            payload = row.to_dict()
            if expected_account_id and str(payload.get("account_id", "")).strip().upper() != str(expected_account_id).strip().upper():
                raise ValueError(f"Account ID harus sesuai akun terpilih ({expected_account_id}).")
            add_event(payload, path)
            added += 1
        except (ValueError, sqlite3.IntegrityError) as exc:
            errors.append(f"Baris {idx + 2}: {exc}")
    return added, errors


def update_status(event_id: int, status: str, path: str | Path | None = None) -> None:
    normalized = str(status).upper().strip()
    if normalized not in {"EXPECTED", "RECEIVED", "CANCELLED"}:
        raise ValueError("Status harus EXPECTED, RECEIVED, atau CANCELLED.")
    initialize(path)
    with _connect(path) as conn:
        cur = conn.execute("UPDATE dividend_events SET status=? WHERE event_id=?", (normalized, int(event_id)))
        if cur.rowcount != 1:
            raise ValueError("Dividend event tidak ditemukan.")



def post_received_dividend(event_id: int, path: str | Path | None = None,
                           portfolio_path: str | Path | None = None) -> dict[str, Any]:
    """Post a RECEIVED dividend once to its matching portfolio account cash ledger."""
    initialize(path)
    with _connect(path) as conn:
        event = conn.execute("SELECT * FROM dividend_events WHERE event_id=?", (int(event_id),)).fetchone()
    if not event:
        raise ValueError("Dividend event tidak ditemukan.")
    row = dict(event)
    if row["status"] != "RECEIVED":
        raise ValueError("Hanya dividend berstatus RECEIVED yang boleh diposting ke cash.")
    try:
        from .portfolio_ledger import post_cash_adjustment
    except ImportError:
        from portfolio_ledger import post_cash_adjustment
    return post_cash_adjustment(
        row["account_id"], f"DIVIDEND:{int(event_id)}", float(row["net_amount"]),
        row["currency"], f"Dividend {row['symbol']} pay date {row['pay_date']}",
        path=portfolio_path, transaction_type="DIVIDEND",
    )


def audit_dividend_ledger_reconciliation(events: pd.DataFrame, portfolio_snapshot: dict[str, Any]) -> pd.DataFrame:
    """Reconcile dividend event lifecycle to posted portfolio cash transactions."""
    if not isinstance(events, pd.DataFrame):
        raise ValueError("Dividend events harus berupa DataFrame.")
    if not isinstance(portfolio_snapshot, dict) or not isinstance(portfolio_snapshot.get("account"), dict):
        raise ValueError("Portfolio snapshot tidak valid.")
    account = portfolio_snapshot["account"]
    account_id = str(account.get("account_id", "")).strip().upper()
    account_currency = str(account.get("currency", "")).strip().upper()
    transactions = portfolio_snapshot.get("transactions", [])
    if not account_id or not isinstance(transactions, list):
        raise ValueError("Portfolio snapshot tidak memiliki account atau transaction list.")
    required = {"event_id", "account_id", "symbol", "currency", "net_amount", "status"}
    if not required.issubset(events.columns):
        raise ValueError("Dividend events kehilangan kolom: " + ", ".join(sorted(required - set(events.columns))))
    dividend_tx = [row for row in transactions if isinstance(row, dict) and str(row.get("side", "")).upper() == "DIVIDEND"]
    rows = []
    for event in events.to_dict("records"):
        if str(event.get("account_id", "")).strip().upper() != account_id:
            continue
        event_id = int(event["event_id"])
        reference = f"DIVIDEND:{event_id}"
        matches = [tx for tx in dividend_tx if str(tx.get("order_id", "")) == reference]
        status = str(event.get("status", "")).strip().upper()
        currency = str(event.get("currency", "")).strip().upper()
        try:
            expected_amount = float(event.get("net_amount"))
        except (TypeError, ValueError, OverflowError):
            expected_amount = float("nan")
        actual_amount = float(matches[0].get("cash_delta", 0.0)) if matches else None
        if len(matches) > 1:
            result = "DUPLICATE_POSTING"
        elif matches and currency != account_currency:
            result = "ACCOUNT_CURRENCY_MISMATCH"
        elif status == "CANCELLED" and matches:
            result = "CANCELLED_BUT_POSTED"
        elif status == "EXPECTED" and matches:
            result = "UNEXPECTED_POSTING"
        elif matches and (not pd.notna(expected_amount) or abs(actual_amount - expected_amount) > 0.01):
            result = "AMOUNT_MISMATCH"
        elif status == "RECEIVED" and not matches:
            result = "MISSING_POSTING"
        elif status == "RECEIVED" and matches:
            result = "POSTED_MATCH"
        elif status in {"EXPECTED", "CANCELLED"} and not matches:
            result = "NOT_POSTED"
        else:
            result = "UNKNOWN_EVENT_STATUS"
        rows.append({
            "Event ID": event_id, "Account ID": account_id, "Symbol": str(event.get("symbol", "")),
            "Event Status": status, "Currency": currency, "Expected Net": expected_amount,
            "Posted Cash": actual_amount, "Portfolio Reference": reference, "Reconciliation": result,
        })
    return pd.DataFrame(rows, columns=[
        "Event ID", "Account ID", "Symbol", "Event Status", "Currency", "Expected Net",
        "Posted Cash", "Portfolio Reference", "Reconciliation",
    ])


def list_events(account_id: str | None = None, path: str | Path | None = None) -> pd.DataFrame:
    initialize(path)
    with _connect(path) as conn:
        if account_id:
            rows = conn.execute("SELECT * FROM dividend_events WHERE account_id=? ORDER BY pay_date DESC,event_id DESC",
                                (account_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM dividend_events ORDER BY pay_date DESC,event_id DESC").fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def dividend_page() -> None:
    try:
        from .portfolio_ledger import list_accounts, account_snapshot, post_cash_adjustment
    except ImportError:
        from portfolio_ledger import list_accounts, account_snapshot, post_cash_adjustment
    st.title("DIVIDEND & INCOME LEDGER")
    st.caption("Corporate cash-income register linked to ULIL paper-account IDs. Enter confirmed issuer/broker data; no dividend entitlement is inferred.")
    accounts = list_accounts()
    account_ids = [a["account_id"] for a in accounts]
    if not account_ids:
        st.warning("Buat akun portfolio terlebih dahulu.")
        return
    selected = st.selectbox("Portfolio account", account_ids,
        format_func=lambda x: next((f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts if a["account_id"] == x), x))
    with st.expander("ADD DIVIDEND EVENT", expanded=True):
        with st.form("ulil_dividend_add"):
            c1, c2, c3 = st.columns(3)
            symbol = c1.text_input("Symbol", placeholder="BBCA.JK")
            currency = c2.selectbox("Currency", ["IDR", "USD", "SGD", "AUD", "EUR", "GBP"])
            status = c3.selectbox("Status", ["EXPECTED", "RECEIVED", "CANCELLED"])
            c4, c5 = st.columns(2)
            ex_date = c4.date_input("Ex-date", value=date.today())
            pay_date = c5.date_input("Pay date", value=date.today())
            c6, c7, c8 = st.columns(3)
            gross = c6.number_input("Gross dividend", min_value=0.0, step=1000.0)
            withholding = c7.number_input("Withholding", min_value=0.0, step=100.0)
            net = c8.number_input("Net received / expected", min_value=0.0, step=1000.0)
            notes = st.text_input("Reference / notes")
            submitted = st.form_submit_button("SAVE DIVIDEND EVENT")
        if submitted:
            try:
                add_event({"account_id": selected, "symbol": symbol, "ex_date": ex_date,
                    "pay_date": pay_date, "currency": currency, "gross_amount": gross,
                    "withholding": withholding, "net_amount": net, "status": status, "notes": notes})
                st.success("Dividend event tersimpan.")
                st.rerun()
            except (ValueError, sqlite3.IntegrityError) as exc:
                st.error(str(exc))
    with st.expander("IMPORT DIVIDEND CSV"):
        st.caption("Required columns: " + ", ".join(COLUMNS))
        sample = pd.DataFrame([{"account_id": selected, "symbol": "BBCA.JK", "ex_date": "2026-04-01",
            "pay_date": "2026-04-20", "currency": "IDR", "gross_amount": 100000,
            "withholding": 10000, "net_amount": 90000, "status": "EXPECTED", "notes": "Issuer notice"}])
        st.download_button("DOWNLOAD CSV TEMPLATE", sample.to_csv(index=False).encode(), "ulil_dividend_template.csv", "text/csv")
        upload = st.file_uploader("Upload dividend events", type=["csv"], key="ulil_dividend_csv")
        if upload is not None and st.button("IMPORT EVENTS", key="ulil_dividend_import"):
            try:
                added, errors = import_events(pd.read_csv(upload), expected_account_id=selected)
                st.success(f"{added} event berhasil diimpor.")
                for error in errors[:20]:
                    st.warning(error)
                if added:
                    st.rerun()
            except (ValueError, pd.errors.ParserError) as exc:
                st.error(str(exc))
    events = list_events(selected)
    if events.empty:
        st.info("Belum ada event dividen pada akun ini.")
        return
    active = events[events["status"] != "CANCELLED"].copy()
    st.subheader("Income overview · per currency")
    summary = active.groupby(["currency", "status"], as_index=False).agg(
        Events=("event_id", "count"), Gross=("gross_amount", "sum"),
        Withholding=("withholding", "sum"), Net=("net_amount", "sum"))
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.subheader("Update event status")
    event_options = {f'#{int(r.event_id)} · {r.symbol} · {r.pay_date} · {r.status}': int(r.event_id)
                     for r in events.itertuples(index=False)}
    selected_event = st.selectbox("Dividend event", list(event_options), key="ulil_dividend_status_event")
    new_status = st.selectbox("New status", ["EXPECTED", "RECEIVED", "CANCELLED"], key="ulil_dividend_new_status")
    if st.button("UPDATE EVENT STATUS", key="ulil_dividend_update_status"):
        try:
            update_status(event_options[selected_event], new_status)
            st.success("Status event diperbarui.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    selected_event_id = event_options[selected_event]
    if new_status == "RECEIVED":
        if st.button("POST RECEIVED DIVIDEND TO PORTFOLIO CASH", key="ulil_dividend_post_cash"):
            try:
                result = post_received_dividend(selected_event_id)
                if result["status"] == "duplicate":
                    st.info("Cash dividend ini sudah pernah diposting; tidak ada penambahan saldo.")
                else:
                    currency_label = str(events.loc[events["event_id"] == selected_event_id, "currency"].iloc[0])
                    st.success(f"Cash dividend diposting satu kali · {result['cash_delta']:,.2f} {currency_label}.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    st.subheader("Portfolio cash posting reconciliation")
    portfolio_snapshot = account_snapshot(selected)
    reconciliation = audit_dividend_ledger_reconciliation(events, portfolio_snapshot)
    if reconciliation.empty:
        st.info("Tidak ada event dividen untuk akun ini yang perlu direkonsiliasi.")
    else:
        st.dataframe(reconciliation, use_container_width=True, hide_index=True)
        counts = reconciliation["Reconciliation"].value_counts().to_dict()
        st.caption(" · ".join(f"{key}: {value}" for key, value in sorted(counts.items())))
        st.download_button("EXPORT DIVIDEND RECONCILIATION CSV", reconciliation.to_csv(index=False).encode("utf-8"), "ulil_dividend_cash_reconciliation.csv", "text/csv")
    st.subheader("Dividend history & payment calendar")
    st.dataframe(events, use_container_width=True, hide_index=True)
    st.download_button("EXPORT DIVIDEND LEDGER CSV", events.to_csv(index=False).encode("utf-8"),
                       "ulil_dividend_ledger.csv", "text/csv")
    st.caption(f"SQLite: {database_path()} · Configure ULIL_DIVIDEND_DB for persistent storage. RECEIVED dividends can be posted once to matching-currency portfolio cash with idempotent event references. No tax treatment, entitlement verification, FX conversion, or dividend forecasting.")

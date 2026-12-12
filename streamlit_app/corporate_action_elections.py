from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import streamlit as st

try:
    from .portfolio_ledger import _db, _now, initialize_ledger, list_accounts, account_snapshot
except ImportError:
    from portfolio_ledger import _db, _now, initialize_ledger, list_accounts, account_snapshot


def calculate_rights_entitlement(
    eligible_shares: float,
    rights_per_share: float,
    subscription_price: float,
    requested_shares: float | None = None,
    fractional_policy: str = "FLOOR",
) -> dict[str, float | str]:
    eligible, ratio, price = map(float, (eligible_shares, rights_per_share, subscription_price))
    if not all(math.isfinite(x) for x in (eligible, ratio, price)):
        raise ValueError("Eligible shares, rights ratio, dan subscription price harus finite.")
    if eligible < 0 or ratio <= 0 or price < 0:
        raise ValueError("Eligible shares tidak boleh negatif; rights ratio harus positif; harga tidak boleh negatif.")
    if fractional_policy not in {"FLOOR", "EXACT"}:
        raise ValueError("Fractional policy hanya FLOOR atau EXACT.")
    raw = eligible * ratio
    entitlement = float(math.floor(raw + 1e-10)) if fractional_policy == "FLOOR" else raw
    requested = entitlement if requested_shares is None else float(requested_shares)
    if not math.isfinite(requested) or requested < 0:
        raise ValueError("Requested shares harus finite dan tidak negatif.")
    if requested > entitlement + 1e-9:
        raise ValueError("Requested shares melebihi entitlement; gunakan election OVERSUBSCRIBE.")
    return {
        "eligible_shares": eligible,
        "raw_entitlement": raw,
        "rounded_entitlement": entitlement,
        "requested_shares": requested,
        "unsubscribed_entitlement": max(0.0, entitlement - requested),
        "subscription_price": price,
        "estimated_funding": requested * price,
        "fractional_policy": fractional_policy,
    }


def save_corporate_action_election(
    account_id: str,
    event_id: str,
    symbol: str,
    currency: str,
    election: str,
    eligible_shares: float,
    rights_per_share: float,
    subscription_price: float,
    requested_shares: float,
    deadline: str,
    source_reference: str,
    fractional_policy: str = "FLOOR",
    path: str | Path | None = None,
) -> dict[str, Any]:
    account_id = str(account_id or "").strip().upper()
    event_id = str(event_id or "").strip().upper()
    symbol = str(symbol or "").strip().upper()
    currency = str(currency or "").strip().upper()
    election = str(election or "").strip().upper()
    deadline = str(deadline or "").strip()
    source_reference = str(source_reference or "").strip()
    if not all((account_id, event_id, symbol, currency, election, deadline, source_reference)):
        raise ValueError("Account, event, symbol, currency, election, deadline, dan source reference wajib diisi.")
    if len(event_id) > 100 or len(symbol) > 32 or len(source_reference) > 240:
        raise ValueError("Event ID, symbol, atau source reference terlalu panjang.")
    if election not in {"ACCEPT_ALL", "PARTIAL", "DECLINE", "OVERSUBSCRIBE"}:
        raise ValueError("Election harus ACCEPT_ALL, PARTIAL, DECLINE, atau OVERSUBSCRIBE.")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", deadline):
        raise ValueError("Deadline harus format YYYY-MM-DD.")
    try:
        deadline_date = datetime.strptime(deadline, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("Deadline tidak valid.") from exc
    terms = calculate_rights_entitlement(
        eligible_shares, rights_per_share, subscription_price,
        None, fractional_policy,
    )
    requested = float(requested_shares)
    if not math.isfinite(requested) or requested < 0:
        raise ValueError("Requested shares harus finite dan tidak negatif.")
    entitlement = float(terms["rounded_entitlement"])
    terms["requested_shares"] = requested
    terms["unsubscribed_entitlement"] = max(0.0, entitlement - min(requested, entitlement))
    terms["estimated_funding"] = requested * float(subscription_price)
    if election == "ACCEPT_ALL" and abs(requested - entitlement) > 1e-8:
        raise ValueError("ACCEPT_ALL harus meminta seluruh entitlement.")
    if election == "DECLINE" and requested > 1e-8:
        raise ValueError("DECLINE harus memiliki requested shares = 0.")
    if election == "PARTIAL" and not (0 < requested < entitlement):
        raise ValueError("PARTIAL harus meminta sebagian entitlement, bukan nol atau seluruhnya.")
    if election == "OVERSUBSCRIBE" and requested <= entitlement:
        raise ValueError("OVERSUBSCRIBE harus meminta lebih besar dari entitlement.")
    if election == "OVERSUBSCRIBE":
        terms["estimated_funding"] = requested * float(subscription_price)
    payload = {
        "account_id": account_id, "event_id": event_id, "symbol": symbol,
        "currency": currency, "election": election, "deadline": deadline,
        "source_reference": source_reference, "terms": terms,
    }
    initialize_ledger(path)
    with _db(path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS portfolio_corporate_action_elections (
            account_id TEXT NOT NULL, event_id TEXT NOT NULL, symbol TEXT NOT NULL,
            election TEXT NOT NULL, deadline TEXT NOT NULL, source_reference TEXT NOT NULL,
            payload_json TEXT NOT NULL, created_utc TEXT NOT NULL,
            PRIMARY KEY(account_id,event_id),
            FOREIGN KEY(account_id) REFERENCES portfolio_accounts(account_id)
        )""")
        account = conn.execute("SELECT * FROM portfolio_accounts WHERE account_id=?", (account_id,)).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        if str(account["currency"]).upper() != currency:
            raise ValueError("Currency event berbeda dari base currency akun; konversi FX tidak tersedia.")
        existing = conn.execute(
            "SELECT * FROM portfolio_corporate_action_elections WHERE account_id=? AND event_id=?",
            (account_id, event_id),
        ).fetchone()
        if existing:
            if json.loads(existing["payload_json"]) != payload:
                raise ValueError("Election event sudah tersimpan dengan detail berbeda.")
            return {"status": "duplicate", "event_id": event_id, "estimated_funding": terms["estimated_funding"]}
        conn.execute(
            """INSERT INTO portfolio_corporate_action_elections
               (account_id,event_id,symbol,election,deadline,source_reference,payload_json,created_utc)
               VALUES (?,?,?,?,?,?,?,?)""",
            (account_id, event_id, symbol, election, deadline, source_reference,
             json.dumps(payload, allow_nan=False), _now()),
        )
    return {"status": "saved", "event_id": event_id, "election": election,
            "entitlement": entitlement, "requested_shares": requested,
            "estimated_funding": terms["estimated_funding"],
            "deadline_passed": deadline_date < date.today()}


def list_corporate_action_elections(account_id: str, path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_ledger(path)
    with _db(path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS portfolio_corporate_action_elections (
            account_id TEXT NOT NULL, event_id TEXT NOT NULL, symbol TEXT NOT NULL,
            election TEXT NOT NULL, deadline TEXT NOT NULL, source_reference TEXT NOT NULL,
            payload_json TEXT NOT NULL, created_utc TEXT NOT NULL,
            PRIMARY KEY(account_id,event_id),
            FOREIGN KEY(account_id) REFERENCES portfolio_accounts(account_id)
        )""")
        rows = conn.execute(
            """SELECT event_id,symbol,election,deadline,source_reference,payload_json,created_utc
               FROM portfolio_corporate_action_elections WHERE account_id=? ORDER BY deadline,event_id""",
            (str(account_id).strip().upper(),),
        ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        payload = json.loads(item.pop("payload_json"))
        item["estimated_funding"] = payload["terms"]["estimated_funding"]
        item["requested_shares"] = payload["terms"]["requested_shares"]
        output.append(item)
    return output


def corporate_action_elections_page() -> None:
    st.title("CORPORATE ACTION ENTITLEMENT & ELECTION MANAGER")
    st.caption("Record rights-issue elections, entitlement arithmetic, funding estimates and official deadlines. No broker order or cash debit is created.")
    accounts = list_accounts()
    if not accounts:
        st.warning("Buat portfolio account terlebih dahulu.")
        return
    labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    account_id = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x], key="ca_election_account")
    snapshot = account_snapshot(account_id)
    currency = snapshot["account"]["currency"]
    positions = {p["symbol"]: p for p in snapshot["positions"]}
    st.metric("Available paper cash", f"{currency} {snapshot['cash']:,.2f}")
    with st.form("ulil_corporate_action_election_form"):
        a, b, c = st.columns(3)
        event_id = a.text_input("Official event ID", placeholder="RIGHTS-ISSUER-2026-01")
        symbol = b.selectbox("Underlying symbol", list(positions) or [""])
        deadline = c.text_input("Election deadline (YYYY-MM-DD)", placeholder="2026-12-31")
        d, e, f = st.columns(3)
        default_eligible = float(positions[symbol]["quantity"]) if symbol in positions else 0.0
        eligible = d.number_input("Record-date eligible shares", min_value=0.0, value=default_eligible, step=100.0, format="%.6f")
        ratio = e.number_input("Rights per eligible share", min_value=0.000001, value=0.2, step=0.01, format="%.6f")
        price = f.number_input(f"Subscription price ({currency})", min_value=0.0, value=100.0, step=10.0)
        g, h, i = st.columns(3)
        election = g.selectbox("Election", ["ACCEPT_ALL", "PARTIAL", "DECLINE", "OVERSUBSCRIBE"])
        requested_default = math.floor(eligible * ratio + 1e-10)
        requested = h.number_input("Shares requested", min_value=0.0, value=float(requested_default), step=1.0, format="%.6f")
        fractional = i.selectbox("Fractional entitlement", ["FLOOR", "EXACT"])
        source = st.text_input("Official source / broker instruction reference")
        confirmed = st.checkbox("Saya telah memeriksa record-date entitlement, rasio, harga, deadline, dan instruksi resmi.")
        submitted = st.form_submit_button("SAVE ELECTION RECORD")
    if submitted:
        if not confirmed:
            st.error("Konfirmasi dokumen resmi diperlukan.")
        else:
            try:
                result = save_corporate_action_election(
                    account_id, event_id, symbol, currency, election, eligible, ratio,
                    price, requested, deadline, source, fractional,
                )
                if result["status"] == "duplicate":
                    st.info("Election identik sudah tersimpan; tidak dibuat duplikat.")
                else:
                    st.success(f"Election tersimpan: {result['election']} · estimasi funding {currency} {result['estimated_funding']:,.2f}")
                    if result["deadline_passed"]:
                        st.warning("Deadline yang dimasukkan sudah lewat.")
                    elif result["estimated_funding"] > snapshot["cash"]:
                        st.warning("Estimasi funding melebihi cash paper saat ini. Ini peringatan saja; tidak ada cash yang didebit.")
                st.rerun()
            except (ValueError, KeyError) as exc:
                st.error(str(exc))
    st.subheader("Saved elections")
    saved = list_corporate_action_elections(account_id)
    if saved:
        st.dataframe(saved, use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada election yang tersimpan untuk akun ini.")
    st.caption("Election record bersifat internal/paper only. Oversubscription tidak menjamin alokasi; fractional rules, proration, tax, payment settlement and broker acceptance must be confirmed externally.")

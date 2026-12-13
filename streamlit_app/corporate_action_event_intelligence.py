from __future__ import annotations

import math
import re
from datetime import date, datetime
from urllib.parse import urlparse
from io import StringIO
from typing import Any

import pandas as pd
import streamlit as st

EVENT_TYPES = {
    "DIVIDEND", "SPLIT", "BONUS", "RIGHTS_ISSUE", "TENDER_OFFER",
    "BUYBACK", "MERGER", "SPIN_OFF", "REVERSE_SPLIT",
}
STATUSES = {"ANNOUNCED", "CONFIRMED", "COMPLETED", "CANCELLED"}
REQUIRED = ["event_id", "symbol", "event_type", "announcement_date", "ex_date",
            "record_date", "payment_date", "status", "currency"]
NUMERIC = ["cash_per_share", "stock_ratio", "rights_ratio", "subscription_price",
           "offer_price", "child_shares_per_parent", "basis_allocation_pct"]

def csv_template() -> str:
    columns = REQUIRED + NUMERIC + ["source_name", "source_url", "notes"]
    return pd.DataFrame(columns=columns).to_csv(index=False)

def normalize_event_register(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Register event kosong.")
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError("Kolom wajib hilang: " + ", ".join(missing))
    out = frame.copy()
    for col in REQUIRED:
        out[col] = out[col].fillna("").astype(str).str.strip()
    out["event_id"] = out["event_id"].str.upper()
    out["symbol"] = out["symbol"].str.upper()
    out["event_type"] = out["event_type"].str.upper()
    out["status"] = out["status"].str.upper()
    if (out[["event_id", "symbol", "event_type", "status", "currency"]] == "").any().any():
        raise ValueError("Event ID, symbol, event type, status, dan currency wajib diisi.")
    if out["event_id"].duplicated().any():
        raise ValueError("event_id harus unik.")
    invalid_types = sorted(set(out["event_type"]) - EVENT_TYPES)
    if invalid_types:
        raise ValueError("Event type tidak didukung: " + ", ".join(invalid_types))
    invalid_status = sorted(set(out["status"]) - STATUSES)
    if invalid_status:
        raise ValueError("Status tidak didukung: " + ", ".join(invalid_status))
    out["currency"] = out["currency"].str.upper()
    if not out["currency"].str.fullmatch(r"[A-Z]{3}").all():
        raise ValueError("Currency harus kode tiga huruf.")
    for col in ["announcement_date", "ex_date", "record_date", "payment_date"]:
        normalized = []
        for raw in out[col]:
            value = str(raw).strip()
            if not value:
                normalized.append("")
                continue
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError(f"Tanggal {col} harus format YYYY-MM-DD.")
            try:
                normalized.append(datetime.strptime(value, "%Y-%m-%d").date().isoformat())
            except ValueError as exc:
                raise ValueError(f"Tanggal {col} tidak valid: {value}.") from exc
        out[col] = normalized
    for _, event in out.iterrows():
        dates = [event[col] for col in ["announcement_date", "ex_date", "record_date", "payment_date"] if event[col]]
        if dates != sorted(dates):
            raise ValueError(f"Urutan tanggal event {event['event_id']} tidak kronologis.")
    for col in NUMERIC:
        if col not in out.columns:
            out[col] = 0.0
        raw = out[col].replace("", 0)
        parsed = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & parsed.isna()
        if invalid.any():
            raise ValueError(f"{col} berisi nilai numerik tidak valid.")
        vals = parsed.fillna(0.0).astype(float)
        if not all(math.isfinite(v) and v >= 0 for v in vals):
            raise ValueError(f"{col} harus angka finite dan tidak negatif.")
        out[col] = vals
    for _, event in out.iterrows():
        kind = event["event_type"]
        required_terms = {
            "DIVIDEND": event["cash_per_share"] > 0,
            "SPLIT": event["stock_ratio"] > 0,
            "BONUS": event["stock_ratio"] > 0,
            "REVERSE_SPLIT": event["stock_ratio"] > 0,
            "RIGHTS_ISSUE": event["rights_ratio"] > 0 and event["subscription_price"] > 0,
            "TENDER_OFFER": event["offer_price"] > 0,
            "BUYBACK": event["offer_price"] > 0,
            "MERGER": event["stock_ratio"] > 0 or event["cash_per_share"] > 0,
            "SPIN_OFF": event["child_shares_per_parent"] > 0,
        }
        if not required_terms[kind]:
            raise ValueError(f"Terms numerik wajib belum lengkap untuk {kind} pada event {event['event_id']}.")
    for col in ["source_name", "source_url", "notes"]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str).str.strip()
    for url in out["source_url"]:
        if url:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("source_url harus URL HTTP(S) yang valid.")
    return out[REQUIRED + NUMERIC + ["source_name", "source_url", "notes"]].sort_values(
        ["ex_date", "symbol", "event_id"], na_position="last"
    ).reset_index(drop=True)

def estimate_event_impact(event: dict[str, Any], shares: float) -> dict[str, float | str]:
    if isinstance(shares, bool):
        raise ValueError("Jumlah saham harus finite dan tidak negatif.")
    shares = float(shares)
    if not math.isfinite(shares) or shares < 0:
        raise ValueError("Jumlah saham harus finite dan tidak negatif.")
    kind = str(event.get("event_type", "")).upper()
    if kind not in EVENT_TYPES:
        raise ValueError("Event type tidak dikenal.")
    def number(key: str) -> float:
        raw = event.get(key, 0)
        if isinstance(raw, bool):
            raise ValueError(f"{key} harus berupa angka finite dan tidak negatif.")
        value = float(raw or 0)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} harus finite dan tidak negatif.")
        return value
    result: dict[str, float | str] = {"event_type": kind, "shares_before": shares,
                                      "estimated_cash": 0.0, "estimated_shares_after": shares,
                                      "estimated_subscription_funding": 0.0,
                                      "estimated_offer_value": 0.0}
    if kind == "DIVIDEND":
        result["estimated_cash"] = shares * number("cash_per_share")
    elif kind in {"SPLIT", "BONUS", "REVERSE_SPLIT"}:
        ratio = number("stock_ratio")
        if ratio <= 0:
            raise ValueError("stock_ratio wajib lebih besar dari nol.")
        result["estimated_shares_after"] = shares * ratio
    elif kind == "RIGHTS_ISSUE":
        ratio, price = number("rights_ratio"), number("subscription_price")
        result["estimated_subscription_funding"] = shares * ratio * price
        result["estimated_shares_after"] = shares + shares * ratio
    elif kind in {"TENDER_OFFER", "BUYBACK"}:
        result["estimated_offer_value"] = shares * number("offer_price")
    elif kind == "MERGER":
        ratio = number("stock_ratio")
        result["estimated_shares_after"] = shares * ratio
        result["estimated_cash"] = shares * number("cash_per_share")
    elif kind == "SPIN_OFF":
        result["estimated_shares_after"] = shares
        result["estimated_child_shares"] = shares * number("child_shares_per_parent")
    # Guard every derived amount: finite inputs can still overflow when multiplied.
    for key, value in result.items():
        if key != "event_type" and (not isinstance(value, (int, float)) or not math.isfinite(float(value))):
            raise ValueError(f"Hasil estimasi {key} melampaui rentang numerik yang aman.")
    return result

def corporate_action_event_intelligence_page() -> None:
    st.title("CORPORATE ACTION EVENT INTELLIGENCE")
    st.caption("User-sourced event calendar and transparent position-level estimates. No invented issuer feed or automatic ledger posting.")
    st.download_button("Download CSV template", csv_template(), "ulil_corporate_action_events_template.csv", "text/csv")
    uploaded = st.file_uploader("Import issuer / exchange / broker event register (CSV)", type=["csv"], key="ca_event_upload")
    if uploaded is None:
        st.info("Unggah register resmi untuk membangun kalender. Lengkapi source_name dan source_url agar setiap event dapat ditelusuri.")
        return
    try:
        events = normalize_event_register(pd.read_csv(uploaded))
    except Exception as exc:
        st.error(f"Register tidak valid: {exc}")
        return
    today = date.today().isoformat()
    upcoming = events[(events["ex_date"] >= today) & (events["status"].isin(["ANNOUNCED", "CONFIRMED"]))]
    a, b, c = st.columns(3)
    a.metric("REGISTERED EVENTS", len(events))
    b.metric("UPCOMING EX-DATE", len(upcoming))
    c.metric("COMPLETED / CANCELLED", int(events["status"].isin(["COMPLETED", "CANCELLED"]).sum()))
    st.subheader("Event calendar")
    status_filter = st.multiselect("Status", sorted(STATUSES), default=["ANNOUNCED", "CONFIRMED"])
    symbol_filter = st.text_input("Filter ticker (optional)").strip().upper()
    view = events[events["status"].isin(status_filter)]
    if symbol_filter:
        view = view[view["symbol"].str.contains(symbol_filter, regex=False)]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Export normalized event register", events.to_csv(index=False), "ulil_corporate_action_events_normalized.csv", "text/csv")
    st.subheader("Position impact estimator")
    event_ids = events["event_id"].tolist()
    selected_id = st.selectbox("Select event", event_ids)
    event = events.loc[events["event_id"] == selected_id].iloc[0].to_dict()
    try:
        from .portfolio_ledger import account_snapshot, list_accounts
    except ImportError:
        from portfolio_ledger import account_snapshot, list_accounts
    accounts = list_accounts()
    account_options = ["Manual input"] + [a["account_id"] for a in accounts]
    account_id = st.selectbox("Optional paper portfolio account", account_options,
                              format_func=lambda x: x if x == "Manual input" else next(
                                  f'{a["account_id"]} · {a["account_name"]}' for a in accounts if a["account_id"] == x))
    default_shares = 0.0
    if account_id != "Manual input":
        snapshot = account_snapshot(account_id)
        holding = next((p for p in snapshot["positions"] if p["symbol"].upper() == event["symbol"]), None)
        default_shares = float(holding["quantity"]) if holding else 0.0
        st.caption(f"Ledger quantity for {event['symbol']}: {default_shares:,.6f}. Verify record-date eligible shares with the broker.")
    shares = st.number_input("Eligible shares (verified record-date quantity)", min_value=0.0,
                              value=default_shares, step=100.0, format="%.6f")
    if st.button("ESTIMATE EVENT IMPACT"):
        try:
            result = estimate_event_impact(event, shares)
            st.json(result)
            st.caption("Indicative arithmetic only. Ledger holdings are a convenience reference, not proof of entitlement. Eligibility, fractional entitlements, tax, FX, proration, election deadlines and final settlement must be confirmed from official documents.")
        except ValueError as exc:
            st.error(str(exc))
    st.caption("Source register is user-supplied. No live issuer verification, price-impact prediction, entitlement determination, or automatic portfolio mutation.")

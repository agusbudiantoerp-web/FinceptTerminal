from __future__ import annotations

import math
from datetime import date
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
        parsed = pd.to_datetime(out[col].replace("", pd.NA), errors="coerce")
        bad = out[col].ne("") & parsed.isna()
        if bad.any():
            raise ValueError(f"Tanggal {col} harus format tanggal valid (YYYY-MM-DD).")
        out[col] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    for col in NUMERIC:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col].replace("", 0), errors="coerce").fillna(0.0)
        vals = out[col].astype(float)
        if not all(math.isfinite(v) and v >= 0 for v in vals):
            raise ValueError(f"{col} harus angka finite dan tidak negatif.")
        out[col] = vals
    for col in ["source_name", "source_url", "notes"]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)
    return out[REQUIRED + NUMERIC + ["source_name", "source_url", "notes"]].sort_values(
        ["ex_date", "symbol", "event_id"], na_position="last"
    ).reset_index(drop=True)

def estimate_event_impact(event: dict[str, Any], shares: float) -> dict[str, float | str]:
    shares = float(shares)
    if not math.isfinite(shares) or shares < 0:
        raise ValueError("Jumlah saham harus finite dan tidak negatif.")
    kind = str(event.get("event_type", "")).upper()
    if kind not in EVENT_TYPES:
        raise ValueError("Event type tidak dikenal.")
    def number(key: str) -> float:
        value = float(event.get(key, 0) or 0)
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
    shares = st.number_input("Current eligible shares (input from verified broker/record-date statement)", min_value=0.0, value=0.0, step=100.0)
    if st.button("ESTIMATE EVENT IMPACT"):
        try:
            result = estimate_event_impact(event, shares)
            st.json(result)
            st.caption("Indicative arithmetic only. Eligibility, fractional entitlements, tax, FX, proration, election deadlines and final settlement must be confirmed from official documents.")
        except ValueError as exc:
            st.error(str(exc))
    st.caption("Source register is user-supplied. No live issuer verification, price-impact prediction, entitlement determination, or automatic portfolio mutation.")

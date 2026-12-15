from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

OBLIGATION_FIELDS = ["Obligation ID", "Entity", "Currency", "Counterparty", "Direction", "Amount", "Event At", "Priority", "Status"]
OPENING_FIELDS = ["Entity", "Currency", "Opening Cash"]
FUNDING_FIELDS = ["Entity", "Currency", "Funding Source", "Capacity", "Available At", "Cost (bps)", "Confirmed", "Available"]


def build_intraday_liquidity_control_tower(obligations: pd.DataFrame, opening_cash: pd.DataFrame,
                                            funding_sources: pd.DataFrame) -> dict:
    """Time-aware cash allocation; never pools entities/currencies or uses future funding early."""
    for frame, fields, label in [
        (obligations, OBLIGATION_FIELDS, "Obligations"),
        (opening_cash, OPENING_FIELDS, "Opening cash"),
        (funding_sources, FUNDING_FIELDS, "Funding sources"),
    ]:
        if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
            raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
        missing = [c for c in fields if c not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing required fields: " + ", ".join(missing))

    o = obligations[OBLIGATION_FIELDS].copy()
    c = opening_cash[OPENING_FIELDS].copy()
    f = funding_sources[FUNDING_FIELDS].copy()
    for frame, cols, label in [
        (o, ["Obligation ID", "Entity", "Currency", "Counterparty", "Direction", "Status"], "Obligations"),
        (c, ["Entity", "Currency"], "Opening cash"),
        (f, ["Entity", "Currency", "Funding Source"], "Funding sources"),
    ]:
        for col in cols:
            frame[col] = frame[col].astype(str).str.strip()
            if frame[col].eq("").any():
                raise ValueError(f"{label}: {col} cannot be blank.")
    for frame in (o, c, f):
        frame["Entity"] = frame["Entity"].str.upper()
        frame["Currency"] = frame["Currency"].str.upper()
    o["Obligation ID"] = o["Obligation ID"].str.upper()
    o["Direction"] = o["Direction"].str.upper()
    o["Status"] = o["Status"].str.upper()
    f["Funding Source"] = f["Funding Source"].str.strip()
    if o["Obligation ID"].duplicated().any():
        raise ValueError("Obligation IDs must be unique.")
    if c.duplicated(["Entity", "Currency"]).any():
        raise ValueError("Opening cash must be unique per Entity and Currency.")
    if f.duplicated(["Entity", "Currency", "Funding Source"]).any():
        raise ValueError("Funding source names must be unique per Entity and Currency.")
    if not o["Direction"].isin({"PAY", "RECEIVE"}).all():
        raise ValueError("Direction must be PAY or RECEIVE.")
    if not o["Status"].isin({"CONFIRMED", "SETTLED", "RECEIVED", "PENDING", "FORECAST", "CANCELLED"}).all():
        raise ValueError("Status must be CONFIRMED, SETTLED, RECEIVED, PENDING, FORECAST or CANCELLED.")
    o["Amount"] = pd.to_numeric(o["Amount"], errors="coerce")
    o["Priority"] = pd.to_numeric(o["Priority"], errors="coerce")
    c["Opening Cash"] = pd.to_numeric(c["Opening Cash"], errors="coerce")
    f["Capacity"] = pd.to_numeric(f["Capacity"], errors="coerce")
    f["Cost (bps)"] = pd.to_numeric(f["Cost (bps)"], errors="coerce")
    o["Event At"] = pd.to_datetime(o["Event At"], errors="coerce")
    f["Available At"] = pd.to_datetime(f["Available At"], errors="coerce")
    if o[["Amount", "Priority"]].isna().any().any() or not np.isfinite(o[["Amount", "Priority"]].to_numpy(float)).all():
        raise ValueError("Obligation amount and priority must be finite numbers.")
    if c["Opening Cash"].isna().any() or not np.isfinite(c["Opening Cash"].to_numpy(float)).all():
        raise ValueError("Opening cash must be finite.")
    if f[["Capacity", "Cost (bps)"]].isna().any().any() or not np.isfinite(f[["Capacity", "Cost (bps)"]].to_numpy(float)).all():
        raise ValueError("Funding capacity and cost must be finite.")
    if o["Event At"].isna().any() or f["Available At"].isna().any():
        raise ValueError("Obligation event times and funding availability times must be valid timestamps.")
    if (o["Amount"] < 0).any() or (o["Priority"] < 0).any() or (c["Opening Cash"] < 0).any() or (f[["Capacity", "Cost (bps)"]] < 0).any().any():
        raise ValueError("Amounts, priority, capacity and cost cannot be negative.")
    for col in ["Confirmed", "Available"]:
        flags = f[col].astype(str).str.strip().str.lower()
        if not flags.isin({"true", "false", "yes", "no", "1", "0"}).all():
            raise ValueError(f"{col} must contain boolean-like values.")
        f[col + " Flag"] = flags.isin({"true", "yes", "1"})
    f["Eligible"] = f["Confirmed Flag"] & f["Available Flag"]

    opening = {(r.Entity, r.Currency): float(r._asdict()["Opening Cash"]) for r in c.itertuples(index=False)}
    balances = dict(opening)
    source_remaining = {(r.Entity, r.Currency, r._asdict()["Funding Source"]): float(r.Capacity)
                        for r in f.itertuples(index=False)}
    event_rows, allocations = [], []
    groups = sorted(set(zip(o["Entity"], o["Currency"])) | set(opening) | set(zip(f["Entity"], f["Currency"])))
    confirmed_receipts = {"CONFIRMED", "SETTLED", "RECEIVED"}
    for entity, currency in groups:
        if (entity, currency) not in opening:
            raise ValueError(f"Missing opening cash for {entity}/{currency}.")
        subset = o[(o["Entity"] == entity) & (o["Currency"] == currency)].copy()
        receipts = subset[(subset["Direction"] == "RECEIVE") & subset["Status"].isin(confirmed_receipts)]
        payments = subset[(subset["Direction"] == "PAY") & ~subset["Status"].eq("CANCELLED")]
        timeline = sorted(set(receipts["Event At"].tolist()) | set(payments["Event At"].tolist()))
        balance = balances[(entity, currency)]
        for timestamp in timeline:
            due_receipts = receipts[receipts["Event At"] == timestamp].sort_values(["Priority", "Obligation ID"], kind="stable")
            for _, receipt in due_receipts.iterrows():
                balance += float(receipt["Amount"])
                event_rows.append({"Entity": entity, "Currency": currency, "Event At": timestamp,
                                   "Event Type": "CONFIRMED RECEIPT", "Reference": receipt["Obligation ID"],
                                   "Counterparty": receipt["Counterparty"], "Priority": receipt["Priority"],
                                   "Amount": float(receipt["Amount"]), "Cash Before": balance-float(receipt["Amount"]),
                                   "Cash After": balance, "Unfunded Amount": 0.0})
            due_payments = payments[payments["Event At"] == timestamp].sort_values(["Priority", "Obligation ID"], kind="stable")
            for _, payment in due_payments.iterrows():
                requested = float(payment["Amount"])
                cash_before = balance
                from_cash = min(balance, requested)
                balance -= from_cash
                remaining = requested - from_cash
                facility_alloc = 0.0
                available = f[(f["Entity"] == entity) & (f["Currency"] == currency) & f["Eligible"] & (f["Available At"] <= timestamp)]
                available = available.sort_values(["Available At", "Cost (bps)", "Funding Source"], kind="stable")
                for _, source in available.iterrows():
                    key = (entity, currency, source["Funding Source"])
                    capacity = source_remaining[key]
                    draw = min(remaining, capacity)
                    if draw > 0:
                        source_remaining[key] -= draw
                        remaining -= draw
                        facility_alloc += draw
                        balance += draw
                        cost = draw * float(source["Cost (bps)"]) / 10000.0
                        allocations.append({"Entity": entity, "Currency": currency, "Obligation ID": payment["Obligation ID"],
                                            "Funding Source": source["Funding Source"], "Available At": source["Available At"],
                                            "Drawn": draw, "Remaining Capacity": source_remaining[key],
                                            "Cost (bps)": float(source["Cost (bps)"]), "Estimated Cost": cost})
                    if remaining <= 1e-9:
                        break
                from_facility = min(balance, remaining + facility_alloc) if facility_alloc else 0.0
                # Facility draws are cash-in before payment; preserve the cash balance after the payment.
                paid_from_facility = facility_alloc
                paid = from_cash + paid_from_facility
                balance -= paid_from_facility
                event_rows.append({"Entity": entity, "Currency": currency, "Event At": timestamp,
                                   "Event Type": "PAYMENT", "Reference": payment["Obligation ID"],
                                   "Counterparty": payment["Counterparty"], "Priority": payment["Priority"],
                                   "Amount": requested, "Cash Before": cash_before,
                                   "Cash After": balance, "Unfunded Amount": max(0.0, requested-paid),
                                   "Paid Amount": paid, "Cash Applied": from_cash, "Funding Drawn": facility_alloc})
        balances[(entity, currency)] = balance

    events = pd.DataFrame(event_rows)
    funding = pd.DataFrame(allocations, columns=["Entity","Currency","Obligation ID","Funding Source","Available At","Drawn","Remaining Capacity","Cost (bps)","Estimated Cost"])
    if events.empty:
        events = pd.DataFrame(columns=["Entity","Currency","Event At","Event Type","Reference","Counterparty","Priority","Amount","Cash Before","Cash After","Unfunded Amount"])
    summaries = []
    for entity, currency in groups:
        ev = events[(events["Entity"] == entity) & (events["Currency"] == currency)]
        pays = ev[ev["Event Type"] == "PAYMENT"]
        summaries.append({"Entity": entity, "Currency": currency, "Opening Cash": opening[(entity,currency)],
                          "Confirmed Receipts": float(ev.loc[ev["Event Type"] == "CONFIRMED RECEIPT", "Amount"].sum()),
                          "Payment Obligations": float(pays["Amount"].sum()),
                          "Paid Amount": float(pays.get("Paid Amount", pd.Series(dtype=float)).sum()),
                          "Unfunded Obligations": float(pays["Unfunded Amount"].sum()),
                          "Ending Cash": float(balances[(entity,currency)]),
                          "Peak Intraday Funding Gap": float(pays["Unfunded Amount"].max()) if not pays.empty else 0.0,
                          "Estimated Funding Cost": float(funding.loc[(funding["Entity"] == entity) & (funding["Currency"] == currency), "Estimated Cost"].sum()) if not funding.empty else 0.0})
    summary = pd.DataFrame(summaries)
    if not np.isfinite(summary.select_dtypes(include=[np.number]).to_numpy(float)).all():
        raise ValueError("Liquidity control tower calculation overflowed.")
    return {"summary": summary, "event_ladder": events, "funding_allocations": funding,
            "unfunded_payments": events[(events["Event Type"] == "PAYMENT") & (events["Unfunded Amount"] > 1e-9)].copy(),
            "methodology": "Chronological, deterministic allocation. Only confirmed/settled/received receipts enter cash at their event time. Only confirmed and available funding sources can be drawn at or after Available At. Payments at a shared timestamp are sequenced by ascending Priority then Obligation ID. No cross-entity or cross-currency pooling; partial payments and residual obligations remain visible."}


def intraday_liquidity_control_tower_page() -> None:
    st.title("Intraday Liquidity Control Tower & Emergency Funding Optimization")
    st.caption("Time-aware cash ladder, payment prioritization and confirmed contingency funding. User-supplied operational inputs; no bank, custodian or payment-rail connectivity.")
    obligations = pd.DataFrame([
        {"Obligation ID":"PAY-001","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Direction":"PAY","Amount":80000,"Event At":"2026-12-15 10:00","Priority":1,"Status":"CONFIRMED"},
        {"Obligation ID":"REC-001","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-B","Direction":"RECEIVE","Amount":50000,"Event At":"2026-12-15 11:00","Priority":1,"Status":"CONFIRMED"},
        {"Obligation ID":"PAY-002","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-C","Direction":"PAY","Amount":60000,"Event At":"2026-12-15 12:00","Priority":2,"Status":"CONFIRMED"},
        {"Obligation ID":"REC-002","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-D","Direction":"RECEIVE","Amount":40000,"Event At":"2026-12-15 13:00","Priority":2,"Status":"PENDING"},
    ])
    cash = pd.DataFrame([{"Entity":"FUND-A","Currency":"USD","Opening Cash":60000}])
    funding = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Funding Source":"Committed Intraday Line","Capacity":50000,"Available At":"2026-12-15 11:30","Cost (bps)":35,"Confirmed":"YES","Available":"YES"},
        {"Entity":"FUND-A","Currency":"USD","Funding Source":"Emergency Repo","Capacity":100000,"Available At":"2026-12-15 14:00","Cost (bps)":90,"Confirmed":"YES","Available":"YES"},
        {"Entity":"FUND-A","Currency":"USD","Funding Source":"Unconfirmed Facility","Capacity":200000,"Available At":"2026-12-15 09:00","Cost (bps)":50,"Confirmed":"NO","Available":"YES"},
    ])
    st.download_button("Download obligation / receipt template", obligations.to_csv(index=False).encode(), "ulil_intraday_obligations_template.csv", "text/csv")
    st.download_button("Download opening cash template", cash.to_csv(index=False).encode(), "ulil_intraday_opening_cash_template.csv", "text/csv")
    st.download_button("Download funding source template", funding.to_csv(index=False).encode(), "ulil_intraday_funding_sources_template.csv", "text/csv")
    ou = st.file_uploader("Upload obligations and receipt events", type=["csv"], key="ilt_obligations")
    cu = st.file_uploader("Upload opening cash by entity and currency", type=["csv"], key="ilt_opening_cash")
    fu = st.file_uploader("Upload funding sources and availability", type=["csv"], key="ilt_funding_sources")
    if st.button("RUN INTRADAY CONTROL TOWER", type="primary", key="run_intraday_control_tower"):
        try:
            result = build_intraday_liquidity_control_tower(pd.read_csv(ou) if ou else obligations,
                pd.read_csv(cu) if cu else cash, pd.read_csv(fu) if fu else funding)
            a,b,c,d = st.columns(4)
            a.metric("Payment obligations", f'{result["summary"]["Payment Obligations"].sum():,.2f}')
            b.metric("Paid amount", f'{result["summary"]["Paid Amount"].sum():,.2f}')
            c.metric("Unfunded amount", f'{result["summary"]["Unfunded Obligations"].sum():,.2f}')
            d.metric("Funding cost", f'{result["summary"]["Estimated Funding Cost"].sum():,.2f}')
            t1,t2,t3 = st.tabs(["Cash & payment ladder","Emergency funding allocations","Unfunded payment exceptions"])
            with t1:
                st.dataframe(result["summary"], use_container_width=True, hide_index=True)
                st.dataframe(result["event_ladder"], use_container_width=True, hide_index=True)
                st.download_button("Export intraday event ladder", result["event_ladder"].to_csv(index=False).encode(), "ulil_intraday_event_ladder.csv", "text/csv")
            with t2:
                st.dataframe(result["funding_allocations"], use_container_width=True, hide_index=True)
                st.download_button("Export funding allocations", result["funding_allocations"].to_csv(index=False).encode(), "ulil_intraday_funding_allocations.csv", "text/csv")
            with t3:
                st.dataframe(result["unfunded_payments"], use_container_width=True, hide_index=True)
                st.download_button("Export unfunded payment exceptions", result["unfunded_payments"].to_csv(index=False).encode(), "ulil_unfunded_payment_exceptions.csv", "text/csv")
            st.caption(result["methodology"])
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            st.error(str(exc))

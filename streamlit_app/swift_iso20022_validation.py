from __future__ import annotations

from datetime import datetime, timezone
import xml.etree.ElementTree as ET

import pandas as pd
import streamlit as st

EVENT_FIELDS = ["Message ID", "Event ID", "Event At", "From State", "To State", "Actor", "Evidence Reference"]
STATES = {"DRAFT", "VALIDATED", "RELEASE_PENDING", "SUBMITTED", "ACKNOWLEDGED", "ACCEPTED", "REJECTED", "SETTLED", "RETURNED", "CANCELLED"}
TRANSITIONS = {
    "DRAFT": {"VALIDATED", "CANCELLED"},
    "VALIDATED": {"RELEASE_PENDING", "CANCELLED"},
    "RELEASE_PENDING": {"SUBMITTED", "CANCELLED"},
    "SUBMITTED": {"ACKNOWLEDGED", "ACCEPTED", "REJECTED", "CANCELLED"},
    "ACKNOWLEDGED": {"ACCEPTED", "REJECTED", "CANCELLED"},
    "ACCEPTED": {"SETTLED", "RETURNED", "CANCELLED"},
    "SETTLED": set(), "REJECTED": set(), "RETURNED": set(), "CANCELLED": set(),
}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _first_text(node: ET.Element, name: str) -> str:
    for item in node.iter():
        if _local(item.tag) == name and item.text and item.text.strip():
            return item.text.strip()
    return ""


def _first_node(node: ET.Element, name: str):
    return next((item for item in node.iter() if _local(item.tag) == name), None)


def parse_iso20022_message(xml_text: str) -> dict:
    """Parse selected ISO 20022 payment messages for validation; never transmits messages."""
    if not isinstance(xml_text, str) or not xml_text.strip():
        raise ValueError("XML message cannot be blank.")
    if "<!DOCTYPE" in xml_text.upper() or "<!ENTITY" in xml_text.upper():
        raise ValueError("DTD and entity declarations are not allowed.")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed XML: {exc}") from exc
    if _local(root.tag) != "Document":
        raise ValueError("ISO 20022 root element must be Document.")
    names = {_local(node.tag) for node in root.iter()}
    if "CstmrCdtTrfInitn" in names:
        message_type = "pain.001"
        tx_tag = "CdtTrfTxInf"
    elif "FIToFICstmrCdtTrf" in names:
        message_type = "pacs.008"
        tx_tag = "CdtTrfTxInf"
    elif "FIToFIPmtStsRpt" in names:
        message_type = "pacs.002"
        tx_tag = "TxInfAndSts"
    elif "BkToCstmrStmt" in names:
        message_type = "camt.053"
        tx_tag = "Ntry"
    else:
        raise ValueError("Unsupported ISO 20022 message family. Supported: pain.001, pacs.008, pacs.002, camt.053.")
    message_id = _first_text(root, "MsgId")
    if not message_id:
        raise ValueError("GroupHeader MsgId is required.")
    transactions = []
    for tx in (node for node in root.iter() if _local(node.tag) == tx_tag):
        amount_node = _first_node(tx, "InstdAmt")
        if amount_node is None:
            amount_node = _first_node(tx, "IntrBkSttlmAmt")
        if amount_node is None:
            amount_node = _first_node(tx, "Amt")
        amount = None
        currency = ""
        if amount_node is not None:
            currency = str(amount_node.attrib.get("Ccy", "")).upper()
            try:
                amount = float((amount_node.text or "").strip())
            except (TypeError, ValueError):
                raise ValueError("Transaction amount must be numeric.")
            if not pd.notna(amount) or not float("-inf") < amount < float("inf") or amount <= 0:
                raise ValueError("Transaction amount must be a finite positive amount.")
            if len(currency) != 3 or not currency.isalpha():
                raise ValueError("Transaction amount must have a three-letter currency code.")
        pmt_id = _first_node(tx, "PmtId")
        instr_id = _first_text(pmt_id, "InstrId") if pmt_id is not None else ""
        end_to_end = _first_text(pmt_id, "EndToEndId") if pmt_id is not None else ""
        tx_id = _first_text(pmt_id, "TxId") if pmt_id is not None else ""
        transactions.append({
            "Message ID": message_id, "Message Type": message_type,
            "Instruction ID": instr_id, "EndToEnd ID": end_to_end, "Transaction ID": tx_id,
            "Amount": amount, "Currency": currency,
            "Debtor": _first_text(_first_node(tx, "Dbtr"), "Nm") if _first_node(tx, "Dbtr") is not None else "",
            "Creditor": _first_text(_first_node(tx, "Cdtr"), "Nm") if _first_node(tx, "Cdtr") is not None else "",
            "Debtor BIC": _first_text(tx, "BICFI"), "IBAN": _first_text(tx, "IBAN"),
            "Transaction Status": _first_text(tx, "TxSts"),
        })
    if message_type in {"pain.001", "pacs.008"} and not transactions:
        raise ValueError("Payment message must contain at least one credit transfer transaction.")
    if message_type in {"pain.001", "pacs.008"}:
        for row in transactions:
            if not row["EndToEnd ID"] and not row["Transaction ID"]:
                raise ValueError("Each payment transaction requires EndToEndId or TxId.")
            if row["Amount"] is None or not row["Currency"]:
                raise ValueError("Each payment transaction requires a positive amount and currency.")
    for key in ("Instruction ID", "EndToEnd ID", "Transaction ID"):
        values = [row[key] for row in transactions if row[key]]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate {key} within message.")
    return {
        "message_id": message_id, "message_type": message_type,
        "transaction_count": len(transactions),
        "transactions": pd.DataFrame(transactions),
        "xml_well_formed": True,
    }


def validate_message_batch(messages: list[tuple[str, str]]) -> dict:
    parsed = []
    seen = set()
    errors = []
    for filename, xml_text in messages:
        try:
            item = parse_iso20022_message(xml_text)
            if item["message_id"] in seen:
                raise ValueError("Duplicate Message ID in uploaded batch.")
            seen.add(item["message_id"])
            item["filename"] = filename
            parsed.append(item)
        except ValueError as exc:
            errors.append({"File": filename, "Validation Error": str(exc)})
    rows = [item["transactions"] for item in parsed if not item["transactions"].empty]
    tx = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return {"messages": parsed, "transactions": tx, "errors": pd.DataFrame(errors),
            "valid_messages": len(parsed), "invalid_messages": len(errors)}


def validate_payment_lifecycle(events: pd.DataFrame) -> dict:
    if not isinstance(events, pd.DataFrame) or events.empty or events.columns.has_duplicates:
        raise ValueError("Lifecycle events must be a non-empty DataFrame with unique columns.")
    missing = [field for field in EVENT_FIELDS if field not in events.columns]
    if missing:
        raise ValueError("Lifecycle events missing fields: " + ", ".join(missing))
    data = events[EVENT_FIELDS].copy()
    for field in ["Message ID", "Event ID", "From State", "To State", "Actor", "Evidence Reference"]:
        data[field] = data[field].fillna("").astype(str).str.strip()
        if data[field].eq("").any():
            raise ValueError(f"{field} cannot be blank.")
    if data["Event ID"].duplicated().any():
        raise ValueError("Event ID must be unique.")
    data["Event At"] = pd.to_datetime(data["Event At"], errors="coerce", utc=True)
    if data["Event At"].isna().any():
        raise ValueError("Event At must contain valid timestamps.")
    data["From State"] = data["From State"].str.upper()
    data["To State"] = data["To State"].str.upper()
    if not data["From State"].isin(STATES).all() or not data["To State"].isin(STATES).all():
        raise ValueError("Unsupported lifecycle state.")
    data = data.sort_values(["Message ID", "Event At", "Event ID"], kind="stable").reset_index(drop=True)
    current = {}
    issues = []
    for idx, row in data.iterrows():
        msg = row["Message ID"]
        expected = current.get(msg, "DRAFT")
        allowed = row["To State"] in TRANSITIONS[row["From State"]]
        if row["From State"] != expected:
            issues.append((idx, f"Expected From State {expected}, received {row['From State']}"))
        if not allowed:
            issues.append((idx, f"Illegal transition {row['From State']} -> {row['To State']}"))
        if row["From State"] == expected and allowed:
            current[msg] = row["To State"]
    data["Current State"] = data["Message ID"].map(current)
    data["Lifecycle Result"] = "VALID"
    for idx, reason in issues:
        data.loc[idx, "Lifecycle Result"] = "INVALID: " + reason
    return {"events": data, "current_states": pd.DataFrame(
        [{"Message ID": key, "Current State": value} for key, value in sorted(current.items())]),
        "valid_events": int(data["Lifecycle Result"].eq("VALID").sum()),
        "invalid_events": len(issues)}


def swift_iso20022_validation_page():
    st.title("SWIFT / ISO 20022 Message Validation & Payment Lifecycle")
    st.caption("Validates uploaded XML and user-entered lifecycle events. No SWIFT gateway, bank connectivity, message transmission or payment release.")
    sample = """<?xml version="1.0" encoding="UTF-8"?>
<Document xmlns="urn:iso:std:iso:20022:tech:xsd:pain.001.001.09">
  <CstmrCdtTrfInitn>
    <GrpHdr><MsgId>ULIL-MSG-1001</MsgId><CreDtTm>2026-12-15T10:00:00</CreDtTm></GrpHdr>
    <PmtInf><PmtInfId>ULIL-PMT-1001</PmtInfId>
      <CdtTrfTxInf><PmtId><InstrId>INST-1001</InstrId><EndToEndId>E2E-1001</EndToEndId></PmtId>
        <Amt><InstdAmt Ccy="USD">12500.00</InstdAmt></Amt>
        <Dbtr><Nm>ULIL FUND A</Nm></Dbtr><Cdtr><Nm>SUPPLIER A</Nm></Cdtr>
      </CdtTrfTxInf>
    </PmtInf>
  </CstmrCdtTrfInitn>
</Document>"""
    st.download_button("Download pain.001 XML sample", sample.encode(), "ulil_pain001_sample.xml", "application/xml")
    files = st.file_uploader("Upload ISO 20022 XML messages", type=["xml"], accept_multiple_files=True, key="iso20022_upload")
    if st.button("VALIDATE ISO 20022 MESSAGES", type="primary", key="run_iso20022_validation"):
        batch = validate_message_batch([(f.name, f.getvalue().decode("utf-8-sig")) for f in files]) if files else validate_message_batch([("sample.xml", sample)])
        a, b, c = st.columns(3)
        a.metric("Valid messages", batch["valid_messages"])
        b.metric("Invalid messages", batch["invalid_messages"])
        c.metric("Payment transactions", len(batch["transactions"]))
        if not batch["transactions"].empty:
            st.dataframe(batch["transactions"], use_container_width=True, hide_index=True)
            st.download_button("Export normalized transactions", batch["transactions"].to_csv(index=False).encode(), "ulil_iso20022_transactions.csv", "text/csv")
        if not batch["errors"].empty:
            st.dataframe(batch["errors"], use_container_width=True, hide_index=True)
    st.divider()
    st.subheader("Payment instruction lifecycle control")
    template = pd.DataFrame([{"Message ID":"ULIL-MSG-1001","Event ID":"EV-001","Event At":"2026-12-15T10:05:00Z","From State":"DRAFT","To State":"VALIDATED","Actor":"OPS-USER","Evidence Reference":"VALIDATION-LOG-001"}])
    st.download_button("Download lifecycle event template", template.to_csv(index=False).encode(), "ulil_payment_lifecycle_events.csv", "text/csv")
    events_file = st.file_uploader("Upload lifecycle event register", type=["csv"], key="iso20022_lifecycle")
    if st.button("VALIDATE PAYMENT LIFECYCLE", key="run_payment_lifecycle"):
        try:
            result = validate_payment_lifecycle(pd.read_csv(events_file) if events_file else template)
            st.metric("Invalid lifecycle events", result["invalid_events"])
            st.dataframe(result["events"], use_container_width=True, hide_index=True)
            st.dataframe(result["current_states"], use_container_width=True, hide_index=True)
            st.download_button("Export lifecycle audit", result["events"].to_csv(index=False).encode(), "ulil_payment_lifecycle_audit.csv", "text/csv")
        except (ValueError, TypeError, KeyError) as exc:
            st.error(str(exc))

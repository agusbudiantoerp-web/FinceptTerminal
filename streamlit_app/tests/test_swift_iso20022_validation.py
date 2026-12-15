import pandas as pd
import pytest

from streamlit_app.swift_iso20022_validation import (
    parse_iso20022_message, validate_message_batch, validate_payment_lifecycle,
)

VALID = """<Document xmlns="urn:iso:std:iso:20022:tech:xsd:pain.001.001.09">
<CstmrCdtTrfInitn><GrpHdr><MsgId>MSG-1</MsgId></GrpHdr><PmtInf>
<CdtTrfTxInf><PmtId><InstrId>I-1</InstrId><EndToEndId>E-1</EndToEndId></PmtId>
<Amt><InstdAmt Ccy="USD">100.50</InstdAmt></Amt>
<Dbtr><Nm>FUND A</Nm></Dbtr><Cdtr><Nm>VENDOR A</Nm></Cdtr></CdtTrfTxInf>
</PmtInf></CstmrCdtTrfInitn></Document>"""

def event(**overrides):
    row = {"Message ID":"MSG-1","Event ID":"EV-1","Event At":"2026-12-15T10:00:00Z",
           "From State":"DRAFT","To State":"VALIDATED","Actor":"OPS",
           "Evidence Reference":"LOG-1"}
    row.update(overrides)
    return pd.DataFrame([row])


def test_pain001_parses_namespace_amount_and_counterparties():
    result = parse_iso20022_message(VALID)
    assert result["message_type"] == "pain.001"
    row = result["transactions"].iloc[0]
    assert row["Amount"] == 100.50
    assert row["Currency"] == "USD"
    assert row["Debtor"] == "FUND A"
    assert row["Creditor"] == "VENDOR A"


def test_malformed_xml_and_unsupported_family_rejected():
    with pytest.raises(ValueError, match="Malformed XML"):
        parse_iso20022_message("<Document>")
    with pytest.raises(ValueError, match="Unsupported"):
        parse_iso20022_message("<Document><Other><MsgId>X</MsgId></Other></Document>")


def test_dtd_and_entity_declarations_rejected():
    with pytest.raises(ValueError, match="DTD"):
        parse_iso20022_message('<!DOCTYPE x [<!ENTITY a "b">]><Document>&a;</Document>')


def test_duplicate_message_and_transaction_ids_in_batch_rejected():
    batch = validate_message_batch([("one.xml", VALID), ("two.xml", VALID)])
    assert batch["valid_messages"] == 1
    assert batch["invalid_messages"] == 1
    assert "Duplicate Message ID" in batch["errors"].iloc[0]["Validation Error"]
    duplicate_tx = VALID.replace('InstrId>I-1', 'InstrId>I-1').replace('EndToEndId>E-1', 'EndToEndId>E-1')
    twice = VALID.replace("</PmtInf>", VALID[VALID.index("<CdtTrfTxInf>"):VALID.index("</PmtInf>")] + "</PmtInf>")
    with pytest.raises(ValueError, match="Duplicate"):
        parse_iso20022_message(twice)


def test_amount_and_currency_are_required_and_valid():
    with pytest.raises(ValueError, match="positive amount"):
        parse_iso20022_message(VALID.replace(">100.50<", ">0<"))
    with pytest.raises(ValueError, match="three-letter"):
        parse_iso20022_message(VALID.replace('Ccy="USD"', 'Ccy="US"'))


def test_lifecycle_valid_sequence_and_illegal_transition():
    valid = pd.concat([
        event(),
        event(**{"Event ID":"EV-2","Event At":"2026-12-15T10:01:00Z","From State":"VALIDATED","To State":"RELEASE_PENDING"}),
    ], ignore_index=True)
    result = validate_payment_lifecycle(valid)
    assert result["invalid_events"] == 0
    assert result["current_states"].iloc[0]["Current State"] == "RELEASE_PENDING"
    invalid = event(**{"From State":"DRAFT","To State":"SETTLED"})
    assert validate_payment_lifecycle(invalid)["invalid_events"] == 1


def test_lifecycle_requires_unique_event_ids_and_evidence():
    duplicated = pd.concat([event(), event()], ignore_index=True)
    with pytest.raises(ValueError, match="Event ID"):
        validate_payment_lifecycle(duplicated)
    with pytest.raises(ValueError, match="Evidence Reference"):
        validate_payment_lifecycle(event(**{"Evidence Reference":""}))

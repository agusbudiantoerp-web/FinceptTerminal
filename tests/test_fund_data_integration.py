import pandas as pd
import pytest

from fund_data_integration import (
    apply_field_mapping, combine_institutional_sources, build_audit_trail,
    assess_period_end_readiness,
)


def test_field_mapping_creates_canonical_schema():
    source = pd.DataFrame({"Client": ["I-1"], "Units Held": [25.0]})
    mapped = apply_field_mapping(source, {"Client": "Investor ID", "Units Held": "Units"}, ["Investor ID", "Units"])
    assert list(mapped.columns) == ["Investor ID", "Units"]


def test_field_mapping_rejects_missing_source_column():
    with pytest.raises(ValueError):
        apply_field_mapping(pd.DataFrame({"A": [1]}), {"B": "Canonical"})


def test_combine_sources_preserves_lineage():
    out = combine_institutional_sources({"Ledger": pd.DataFrame({"ID": [1]}), "Admin": pd.DataFrame({"ID": [2]})})
    assert out["Source System"].tolist() == ["Ledger", "Admin"]


def test_audit_trail_hash_chain_is_linked():
    events = pd.DataFrame([
        {"Event ID":"E2","Timestamp":"2026-01-02T10:00:00Z","Actor":"A","Action":"UPDATE","Object":"F","Details":"two"},
        {"Event ID":"E1","Timestamp":"2026-01-01T10:00:00Z","Actor":"A","Action":"CREATE","Object":"F","Details":"one"},
    ])
    out = build_audit_trail(events, "ROOT")
    assert out.iloc[0]["Previous Hash"] == "ROOT"
    assert out.iloc[1]["Previous Hash"] == out.iloc[0]["Event Hash"]
    assert out["Event Hash"].is_unique


def test_period_end_flags_incomplete_and_missing_evidence():
    checks = pd.DataFrame([
        {"Control":"NAV","Owner":"Controller","Status":"COMPLETE","Evidence Ref":"NAV-1"},
        {"Control":"Cash","Owner":"Treasury","Status":"PENDING","Evidence Ref":""},
    ])
    journal = pd.DataFrame({"Approval Status":["PENDING"]})
    recons = pd.DataFrame({"Status":["BREAK"]})
    result, summary = assess_period_end_readiness(checks, journal, recons)
    assert summary["Close Readiness"] == "NOT_READY"
    assert summary["Incomplete Controls"] == 1
    assert summary["Unapproved Journals"] == 1
    assert summary["Reconciliation Breaks"] == 1

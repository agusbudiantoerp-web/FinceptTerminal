from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core_workflow_handoff import (
    consume_dataset_handoff,
    get_dataset_handoff_provenance,
    publish_dataset_handoff,
)
from data_studio import build_research_report
from excel_workbench import _merge_sheets, _validate_join_output


def test_data_mapping_to_excel_to_report_builder_preserves_lineage():
    state = {}
    mapped = pd.DataFrame({
        "Source Row": [0, 1],
        "symbol": ["BBCA.JK", "BMRI.JK"],
        "close": [10250.0, 6750.0],
    })
    mapped_before = mapped.copy(deep=True)
    mapping_provenance = {
        "workflow": "Data Mapping",
        "target_schema": "OHLCV",
        "mapping_fingerprint": "a" * 64,
        "output_fingerprint": "b" * 64,
    }
    publish_dataset_handoff(state, mapped, "validated-market-data.csv", ("excel",), mapping_provenance)
    mapping_manifest = get_dataset_handoff_provenance(state, "excel")

    # Excel Workbench consumes a defensive copy and may add a calculated column.
    excel_frame, excel_label = consume_dataset_handoff(state, "excel")
    excel_frame["notional_proxy"] = excel_frame["close"] * 100
    excel_before_publish = excel_frame.copy(deep=True)
    excel_provenance = {
        "workflow": "Excel Workbench",
        "upstream": mapping_manifest,
        "upstream_dataset_sha256": mapping_manifest["dataset_sha256"],
    }
    publish_dataset_handoff(
        state,
        excel_frame,
        f"{excel_label} · Mapped Data",
        ("report",),
        excel_provenance,
    )

    report_frame, report_label = consume_dataset_handoff(state, "report")
    report_manifest = get_dataset_handoff_provenance(state, "report")
    artifacts = build_research_report(
        report_frame,
        "Excel Workbench Lineage",
        source_name=report_label,
        provenance=report_manifest,
    )

    assert report_manifest["provenance"]["workflow"] == "Excel Workbench"
    assert report_manifest["provenance"]["upstream_dataset_sha256"] == mapping_manifest["dataset_sha256"]
    assert report_manifest["provenance"]["upstream"]["provenance"]["mapping_fingerprint"] == "a" * 64
    assert "Excel Workbench" in artifacts["markdown"]
    assert "a" * 64 in artifacts["markdown"]
    assert "upstream_dataset_sha256" in artifacts["html"]
    assert b"a" * 64 in artifacts["pdf"]
    assert "notional_proxy" in artifacts["markdown"]
    pd.testing.assert_frame_equal(mapped, mapped_before)
    pd.testing.assert_frame_equal(excel_frame, excel_before_publish)
    pd.testing.assert_frame_equal(report_frame, excel_before_publish)


def test_validated_excel_join_to_report_builder_preserves_reconciliation_evidence():
    state = {}
    holdings = pd.DataFrame({"Ticker": ["BBCA.JK", "BMRI.JK", "BBRI.JK"], "Quantity": [10, 20, 30]})
    reference = pd.DataFrame({"Code": ["BBCA.JK", "BMRI.JK", "TLKM.JK"], "Sector": ["Bank", "Bank", "Telecom"]})
    joined = _merge_sheets(holdings, reference, "Ticker", "Code", "outer", "one_to_one")
    reconciliation = _validate_join_output(joined, list(joined.columns))
    assert reconciliation == {"both": 2, "left_only": 1, "right_only": 1}
    clean = joined.drop(columns=["_merge"]).copy(deep=True)
    provenance = {
        "workflow": "Excel Workbench · Validated Join",
        "left_worksheet": "Holdings",
        "right_worksheet": "Reference",
        "left_key": "Ticker",
        "right_key": "Code",
        "join_type": "outer",
        "cardinality": "one_to_one",
        "reconciliation": reconciliation,
        "left_fingerprint": "c" * 64,
        "right_fingerprint": "d" * 64,
    }
    publish_dataset_handoff(state, clean, "Excel Join · Holdings + Reference", ("report",), provenance)
    report_frame, report_label = consume_dataset_handoff(state, "report")
    manifest = get_dataset_handoff_provenance(state, "report")
    artifacts = build_research_report(report_frame, "Validated Join Report", source_name=report_label, provenance=manifest)
    assert manifest["provenance"]["reconciliation"] == reconciliation
    assert manifest["provenance"]["left_fingerprint"] == "c" * 64
    assert "right_only" in artifacts["markdown"]
    assert "Excel Workbench" in artifacts["markdown"]
    assert "left_fingerprint" in artifacts["html"]
    assert b"d" * 64 in artifacts["pdf"]
    assert "_merge" not in report_frame.columns



def test_many_to_many_join_reconciliation_survives_report_builder_handoff():
    state = {}
    left = pd.DataFrame({"Key": ["A", "A", "B"], "Exposure": [10, 20, 30]})
    right = pd.DataFrame({"Key": ["A", "A", "A", "C"], "Rating": ["x", "y", "z", "w"]})
    joined = _merge_sheets(left, right, "Key", "Key", "outer", "many_to_many")
    reconciliation = _validate_join_output(joined, ["Key", "Exposure", "Rating"])
    assert reconciliation == {"both": 6, "left_only": 1, "right_only": 1}
    quality = {
        "output_rows": len(joined),
        "left_duplicate_key_rows": 2,
        "right_duplicate_key_rows": 3,
    }
    clean = joined.drop(columns=["_merge"]).copy(deep=True)
    provenance = {
        "workflow": "Excel Workbench · Validated Many-to-Many Join",
        "join_type": "outer",
        "cardinality": "many_to_many",
        "reconciliation": reconciliation,
        "quality": quality,
        "left_fingerprint": "e" * 64,
        "right_fingerprint": "f" * 64,
    }
    publish_dataset_handoff(state, clean, "Many-to-many join", ("report",), provenance)
    report_frame, label = consume_dataset_handoff(state, "report")
    manifest = get_dataset_handoff_provenance(state, "report")
    artifacts = build_research_report(
        report_frame, "Many-to-Many Reconciliation", source_name=label, provenance=manifest
    )
    assert manifest["provenance"]["reconciliation"] == reconciliation
    assert manifest["provenance"]["quality"]["output_rows"] == 8
    assert "many_to_many" in artifacts["markdown"]
    assert "right_only" in artifacts["html"]
    assert b"eeeeeeee" in artifacts["pdf"]
    assert "_merge" not in report_frame.columns

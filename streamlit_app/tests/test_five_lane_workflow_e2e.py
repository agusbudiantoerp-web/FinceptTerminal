from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_dataset_context import build_agent_dataset_context
from core_workflow_handoff import (
    consume_dataset_handoff,
    get_dataset_handoff_provenance,
    publish_dataset_handoff,
)
from data_mapping_engine import apply_mapping
from data_studio import build_research_report
from excel_workbench import _calculate_formula_column
from mcp_servers import _mcp_result_to_frame, _validate_mcp_tool_result


OUTPUT_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["ticker", "last_price", "volume"],
        "properties": {
            "ticker": {"type": "string", "minLength": 1},
            "last_price": {"type": "number", "minimum": 0},
            "volume": {"type": "integer", "minimum": 0},
        },
        "additionalProperties": False,
    },
}


def test_mcp_mapping_excel_report_agent_full_workflow_is_validated_and_read_only():
    # Lane 1: MCP result must pass its advertised output schema before use.
    mcp_result = {
        "structuredContent": [
            {"ticker": "BBCA.JK", "last_price": 10250.0, "volume": 1000},
            {"ticker": "BMRI.JK", "last_price": 6750.0, "volume": 2000},
        ]
    }
    validation = _validate_mcp_tool_result(mcp_result, OUTPUT_SCHEMA)
    assert validation["schema_status"] == "passed"
    assert len(validation["result_sha256"]) == 64

    source = _mcp_result_to_frame(mcp_result)
    source_before = source.copy(deep=True)

    # Lane 1: Data Mapping validates types, required fields and business keys.
    mapped = apply_mapping(
        source,
        {"symbol": "ticker", "close": "last_price", "volume": "volume"},
        field_types={"symbol": "string", "close": "number", "volume": "integer"},
        required_fields=("symbol", "close", "volume"),
        key_fields=("symbol",),
        duplicate_policy="flag",
    )
    assert mapped["issues"].empty
    assert mapped["quality_summary"]["invalid_rows"] == 0
    assert mapped["quality_summary"]["rows_out"] == 2

    # Explicit analyst approval is represented as evidence, not inferred by AI.
    upstream_mcp = {
        "source_type": "remote_mcp",
        "endpoint": "https://research.example/mcp",
        "tool_name": "get_market_snapshot",
        "result_sha256": validation["result_sha256"],
        "result_bytes": validation["result_bytes"],
        "result_rows": validation["row_count"],
        "output_schema_status": validation["schema_status"],
        "mapping_validation_status": "passed",
        "human_mapping_review_required": False,
        "mapping_fingerprint": mapped["mapping_fingerprint"],
        "mapped_output_fingerprint": mapped["output_fingerprint"],
    }
    state = {}
    publish_dataset_handoff(
        state,
        mapped["data"],
        "MCP · get_market_snapshot · mapped",
        ("excel",),
        {
            "workflow": "Data Mapping",
            "source_fingerprint": mapped["source_fingerprint"],
            "mapping_fingerprint": mapped["mapping_fingerprint"],
            "output_fingerprint": mapped["output_fingerprint"],
            "upstream_mcp": upstream_mcp,
        },
    )

    # Lane 2: Excel consumes an isolated copy and runs a restricted formula.
    excel_frame, excel_label = consume_dataset_handoff(state, "excel")
    excel_result = _calculate_formula_column(
        excel_frame, "close * volume", "notional_proxy"
    )
    assert excel_result["notional_proxy"].tolist() == [10_250_000.0, 13_500_000.0]
    excel_manifest = get_dataset_handoff_provenance(state, "excel")
    assert excel_manifest["provenance"]["upstream_mcp"]["result_sha256"] == validation["result_sha256"]

    # Lane 3: Report Builder receives the transformed workbook with full lineage.
    publish_dataset_handoff(
        state,
        excel_result,
        f"{excel_label} · Excel calculated",
        ("report",),
        {
            "workflow": "Excel Workbench",
            "upstream_dataset_sha256": excel_manifest["dataset_sha256"],
            "upstream_mcp": upstream_mcp,
            "mapping_fingerprint": mapped["mapping_fingerprint"],
        },
    )
    report_frame, report_label = consume_dataset_handoff(state, "report")
    report_manifest = get_dataset_handoff_provenance(state, "report")
    report = build_research_report(
        report_frame,
        "MCP to Excel Research Report",
        source_name=report_label,
        provenance=report_manifest,
    )
    assert "notional_proxy" in report["markdown"]
    assert validation["result_sha256"] in report["markdown"]
    assert report["pdf"].startswith(b"%PDF-")

    # Lane 4: Agent Workbench may use only a bounded preview with validated lineage.
    agent_context = build_agent_dataset_context(
        state, destination="report", max_rows=5, max_columns=8
    )
    assert agent_context["row_count"] == 2
    assert agent_context["preview"][0]["notional_proxy"] == 10_250_000.0
    assert agent_context["upstream_provenance"]["upstream_mcp"]["mapping_validation_status"] == "passed"
    assert agent_context["dataset_sha256"] == report_manifest["dataset_sha256"]

    # No stage is allowed to mutate the original MCP payload frame.
    pd.testing.assert_frame_equal(source, source_before)

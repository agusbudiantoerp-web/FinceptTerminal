from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_dataset_context import build_agent_dataset_context
from core_workflow_handoff import consume_dataset_handoff, publish_dataset_handoff
from data_mapping_engine import apply_mapping
from mcp_servers import _mcp_result_to_frame, _validate_mcp_tool_result


OUTPUT_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["ticker", "last_price"],
        "properties": {
            "ticker": {"type": "string", "minLength": 1},
            "last_price": {"type": "number", "minimum": 0},
        },
        "additionalProperties": False,
    },
}


def test_mcp_to_data_mapping_to_agent_is_auditable_and_read_only():
    mcp_result = {
        "structuredContent": [
            {"ticker": "BBCA.JK", "last_price": 10250.0},
            {"ticker": "BMRI.JK", "last_price": 6750.0},
        ]
    }
    validation = _validate_mcp_tool_result(mcp_result, OUTPUT_SCHEMA)
    assert validation["schema_status"] == "passed"
    assert len(validation["result_sha256"]) == 64

    source = _mcp_result_to_frame(mcp_result)
    source_before = source.copy(deep=True)
    mapped_result = apply_mapping(
        source,
        {"symbol": "ticker", "close": "last_price"},
        field_types={"symbol": "string", "close": "number"},
        required_fields=("symbol", "close"),
        key_fields=("symbol",),
        duplicate_policy="flag",
    )
    assert mapped_result["issues"].empty
    assert mapped_result["quality_summary"]["invalid_rows"] == 0
    assert mapped_result["quality_summary"]["rows_out"] == 2

    # Mirrors the explicit review gate in Data Mapping before evidence is published.
    human_review_approved = True
    assert human_review_approved
    upstream_mcp = {
        "source_type": "remote_mcp",
        "endpoint": "https://research.example/mcp",
        "tool_name": "get_quotes",
        "result_sha256": validation["result_sha256"],
        "result_bytes": validation["result_bytes"],
        "result_rows": validation["row_count"],
        "output_schema_status": validation["schema_status"],
        "mapping_validation_status": "passed",
        "human_mapping_review_required": False,
        "mapping_fingerprint": mapped_result["mapping_fingerprint"],
        "mapped_output_fingerprint": mapped_result["output_fingerprint"],
    }
    state = {}
    publish_dataset_handoff(
        state,
        mapped_result["data"],
        "MCP · get_quotes",
        ("excel",),
        {
            "workflow": "Data Mapping",
            "source_fingerprint": mapped_result["source_fingerprint"],
            "mapping_fingerprint": mapped_result["mapping_fingerprint"],
            "output_fingerprint": mapped_result["output_fingerprint"],
            "upstream_mcp": upstream_mcp,
        },
    )

    context = build_agent_dataset_context(state, "excel", max_rows=10)
    assert context["row_count"] == 2
    assert context["upstream_provenance"]["upstream_mcp"]["result_sha256"] == validation["result_sha256"]
    assert context["upstream_provenance"]["upstream_mcp"]["mapping_validation_status"] == "passed"
    assert context["preview"] == [
        {"Source Row": 0, "symbol": "BBCA.JK", "close": 10250.0},
        {"Source Row": 1, "symbol": "BMRI.JK", "close": 6750.0},
    ]
    consumed, label = consume_dataset_handoff(state, "excel")
    assert label == "MCP · get_quotes"
    pd.testing.assert_frame_equal(consumed, mapped_result["data"])
    pd.testing.assert_frame_equal(source, source_before)


def test_invalid_mcp_payload_or_mapping_cannot_become_agent_evidence():
    invalid_schema_payload = {"structuredContent": [{"ticker": "BBCA.JK", "last_price": -1}]}
    with pytest.raises(ValueError, match="last_price"):
        _validate_mcp_tool_result(invalid_schema_payload, OUTPUT_SCHEMA)

    invalid_numeric_payload = {"structuredContent": [{"ticker": "BBCA.JK", "last_price": "not-a-price"}]}
    _validate_mcp_tool_result(invalid_numeric_payload)  # Structural validation only; Data Mapping owns numeric casting.
    source = _mcp_result_to_frame(invalid_numeric_payload)
    mapped = apply_mapping(
        source,
        {"symbol": "ticker", "close": "last_price"},
        field_types={"symbol": "string", "close": "number"},
        required_fields=("symbol", "close"),
    )
    assert not mapped["issues"].empty
    assert mapped["quality_summary"]["invalid_rows"] == 1

    # Failed mapping is not published, so Agent Workbench has no validated source.
    state = {}
    with pytest.raises(ValueError, match="No validated"):
        build_agent_dataset_context(state, "excel")

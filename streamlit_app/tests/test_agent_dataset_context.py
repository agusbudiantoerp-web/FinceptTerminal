import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_dataset_context import build_agent_dataset_context
from core_workflow_handoff import publish_dataset_handoff, consume_dataset_handoff


def test_agent_context_contains_bounded_preview_and_upstream_lineage():
    state = {}
    frame = pd.DataFrame({"ticker": [f"T{i}" for i in range(15)], "close": range(15)})
    publish_dataset_handoff(state, frame, "mapped prices", ("excel",),
                            {"workflow": "Data Mapping", "mapping_fingerprint": "abc123"})
    context = build_agent_dataset_context(state, "excel", max_rows=4)
    assert context["rows_included"] == 4
    assert context["rows_omitted"] == 11
    assert context["dataset_sha256"] == state["ulil_excel_handoff_manifest"]["dataset_sha256"]
    assert context["upstream_provenance"]["mapping_fingerprint"] == "abc123"
    assert context["preview"][0]["ticker"] == "T0"


def test_agent_context_is_read_only_and_does_not_mutate_handoff():
    state = {}
    frame = pd.DataFrame({"value": [1, 2]})
    publish_dataset_handoff(state, frame, "source", ("report",))
    before, _ = consume_dataset_handoff(state, "report")
    build_agent_dataset_context(state, "report")
    after, _ = consume_dataset_handoff(state, "report")
    pd.testing.assert_frame_equal(before, after)


def test_agent_context_falls_back_to_fingerprint_without_manifest():
    state = {"ulil_excel_handoff_frame": pd.DataFrame({"value": [1]}),
             "ulil_excel_handoff_label": "legacy"}
    context = build_agent_dataset_context(state, "excel")
    assert len(context["dataset_sha256"]) == 64
    assert len(context["context_sha256"]) == 64


def test_agent_context_rejects_missing_source_and_unsafe_limits():
    with pytest.raises(ValueError, match="No validated"):
        build_agent_dataset_context({}, "excel")
    state = {}
    publish_dataset_handoff(state, pd.DataFrame({"x": [1]}), "source", ("excel",))
    with pytest.raises(ValueError, match="rows"):
        build_agent_dataset_context(state, "excel", max_rows=0)
    with pytest.raises(ValueError, match="columns"):
        build_agent_dataset_context(state, "excel", max_columns=0)
    with pytest.raises(ValueError, match="character"):
        build_agent_dataset_context(state, "excel", max_chars=100)


def test_agent_context_rejects_mcp_lineage_without_mapping_validation():
    state = {}
    publish_dataset_handoff(state, pd.DataFrame({"price": [10]}), "MCP data", ("excel",),
                            {"upstream_mcp": {"result_sha256": "a" * 64, "human_mapping_review_required": True}})
    with pytest.raises(ValueError, match="Data Mapping validation"):
        build_agent_dataset_context(state, "excel")


def test_agent_context_accepts_only_fully_validated_mcp_lineage():
    state = {}
    upstream = {"result_sha256": "a" * 64, "mapping_fingerprint": "b" * 64,
                "mapped_output_fingerprint": "c" * 64, "mapping_validation_status": "passed",
                "human_mapping_review_required": False}
    publish_dataset_handoff(state, pd.DataFrame({"price": [10]}), "MCP data", ("excel",), {"upstream_mcp": upstream})
    assert build_agent_dataset_context(state, "excel")["upstream_provenance"]["upstream_mcp"]["mapping_validation_status"] == "passed"

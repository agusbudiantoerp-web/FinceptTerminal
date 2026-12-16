from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import pandas as pd

from core_workflow_handoff import consume_dataset_handoff, get_dataset_handoff_provenance


def _safe_cell(value: Any, max_chars: int = 240) -> Any:
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)):
        return value[:max_chars] if isinstance(value, str) else value
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            pass
    rendered = str(value)
    return rendered[:max_chars]


def build_agent_dataset_context(
    session_state,
    destination: str = "excel",
    max_rows: int = 10,
    max_columns: int = 12,
    max_chars: int = 10_000,
) -> dict:
    """Build a bounded, read-only preview and lineage manifest for agent prompts."""
    if destination not in {"excel", "report"}:
        raise ValueError("Agent dataset source must be Excel or Report Builder.")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or not 1 <= max_rows <= 50:
        raise ValueError("Agent dataset preview rows must be between 1 and 50.")
    if isinstance(max_columns, bool) or not isinstance(max_columns, int) or not 1 <= max_columns <= 30:
        raise ValueError("Agent dataset preview columns must be between 1 and 30.")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or not 500 <= max_chars <= 20_000:
        raise ValueError("Agent dataset context must be between 500 and 20,000 characters.")
    consumed = consume_dataset_handoff(session_state, destination)
    if consumed is None:
        raise ValueError("No validated workspace dataset is available from the selected source.")
    frame, label = consumed
    manifest = get_dataset_handoff_provenance(session_state, destination)
    upstream_mcp = manifest.get("provenance", {}).get("upstream_mcp")
    if upstream_mcp:
        if not isinstance(upstream_mcp, dict):
            raise ValueError("MCP lineage metadata is malformed; dataset cannot be used as agent evidence.")
        if upstream_mcp.get("mapping_validation_status") != "passed" or upstream_mcp.get("human_mapping_review_required") is not False:
            raise ValueError("MCP result has not completed Data Mapping validation and human review.")
        for fingerprint_key in ("result_sha256", "mapping_fingerprint", "mapped_output_fingerprint"):
            fingerprint = upstream_mcp.get(fingerprint_key)
            if not isinstance(fingerprint, str) or len(fingerprint) != 64:
                raise ValueError(f"MCP evidence lineage is missing a valid {fingerprint_key}.")
    columns = [str(column) for column in list(frame.columns[:max_columns])]
    preview = []
    for _, row in frame.iloc[:max_rows, :max_columns].iterrows():
        preview.append({columns[index]: _safe_cell(value) for index, value in enumerate(row.tolist())})
    source_fingerprint = manifest.get("dataset_sha256")
    if not isinstance(source_fingerprint, str) or len(source_fingerprint) != 64:
        source_fingerprint = hashlib.sha256(
            frame.to_json(orient="split", date_format="iso", date_unit="ns", default_handler=str).encode("utf-8")
        ).hexdigest()
    result = {
        "source": destination,
        "label": label[:240],
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "columns_included": columns,
        "columns_omitted": max(0, len(frame.columns) - len(columns)),
        "rows_included": len(preview),
        "rows_omitted": max(0, len(frame) - len(preview)),
        "dataset_sha256": source_fingerprint,
        "upstream_provenance": manifest.get("provenance", {}),
        "preview": preview,
    }
    encoded = json.dumps(result, ensure_ascii=False, default=str, allow_nan=False)
    if len(encoded) > max_chars:
        result["preview"] = []
        result["rows_included"] = 0
        result["rows_omitted"] = int(len(frame))
        result["preview_truncated_reason"] = "Preview exceeded the context character budget; lineage and schema retained."
        encoded = json.dumps(result, ensure_ascii=False, default=str, allow_nan=False)
    if len(encoded) > max_chars:
        result["upstream_provenance"] = {"omitted": "Upstream metadata exceeded the context character budget."}
        encoded = json.dumps(result, ensure_ascii=False, default=str, allow_nan=False)
    if len(encoded) > max_chars:
        raise ValueError("Dataset metadata exceeds the agent context character budget.")
    result["context_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return result

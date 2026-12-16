from __future__ import annotations

from typing import MutableMapping
import hashlib
import json

import pandas as pd


HANDOFF_KEYS = {
    "excel": ("ulil_excel_handoff_frame", "ulil_excel_handoff_label"),
    "report": ("ulil_report_handoff_frame", "ulil_report_handoff_label"),
}

HANDOFF_META_KEYS = {"excel": "ulil_excel_handoff_manifest", "report": "ulil_report_handoff_manifest"}


def _frame_sha256(frame: pd.DataFrame) -> str:
    payload = frame.to_json(orient="split", date_format="iso", date_unit="ns", default_handler=str)
    columns = json.dumps({"columns": [str(c) for c in frame.columns], "dtypes": [str(d) for d in frame.dtypes]}, sort_keys=True)
    return hashlib.sha256(columns.encode("utf-8") + payload.encode("utf-8")).hexdigest()


def get_dataset_handoff_provenance(session_state: MutableMapping, destination: str) -> dict:
    if destination not in HANDOFF_META_KEYS:
        raise ValueError("Unsupported workspace handoff destination.")
    manifest = session_state.get(HANDOFF_META_KEYS[destination], {})
    return dict(manifest) if isinstance(manifest, dict) else {}



def publish_dataset_handoff(
    session_state: MutableMapping,
    frame: pd.DataFrame,
    label: str,
    destinations: tuple[str, ...] = ("excel", "report"),
    provenance: dict | None = None,
) -> dict[str, str]:
    """Publish an isolated DataFrame copy to explicitly supported core workspaces."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("A non-empty DataFrame is required for a workspace handoff.")
    if not frame.columns.is_unique:
        raise ValueError("Dataset columns must be unique before handoff.")
    if not isinstance(label, str) or not label.strip() or len(label) > 240:
        raise ValueError("Dataset label must contain 1-240 characters.")
    if not isinstance(destinations, tuple) or not destinations:
        raise ValueError("Select at least one supported destination.")
    if any(item not in HANDOFF_KEYS for item in destinations):
        raise ValueError("Unsupported workspace handoff destination.")
    if provenance is None:
        provenance = {}
    if not isinstance(provenance, dict):
        raise ValueError("Handoff provenance must be a JSON object.")
    try:
        encoded_provenance = json.dumps(provenance, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Handoff provenance must contain finite JSON values.") from exc
    if len(encoded_provenance.encode("utf-8")) > 20_000:
        raise ValueError("Handoff provenance exceeds the 20 KB safety limit.")
    manifest = {"source_label": label.strip(), "row_count": int(len(frame)),
                "column_count": int(len(frame.columns)), "dataset_sha256": _frame_sha256(frame),
                "provenance": json.loads(encoded_provenance)}
    published = {}
    for destination in destinations:
        frame_key, label_key = HANDOFF_KEYS[destination]
        session_state[frame_key] = frame.copy(deep=True)
        session_state[label_key] = label.strip()
        session_state[HANDOFF_META_KEYS[destination]] = dict(manifest)
        published[destination] = frame_key
    return published


def consume_dataset_handoff(session_state: MutableMapping, destination: str):
    """Return a defensive copy and label; never consume or mutate the published source."""
    if destination not in HANDOFF_KEYS:
        raise ValueError("Unsupported workspace handoff destination.")
    frame_key, label_key = HANDOFF_KEYS[destination]
    frame = session_state.get(frame_key)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    return frame.copy(deep=True), str(session_state.get(label_key, "Workspace handoff"))

from __future__ import annotations

from typing import MutableMapping

import pandas as pd


HANDOFF_KEYS = {
    "excel": ("ulil_excel_handoff_frame", "ulil_excel_handoff_label"),
    "report": ("ulil_report_handoff_frame", "ulil_report_handoff_label"),
}


def publish_dataset_handoff(
    session_state: MutableMapping,
    frame: pd.DataFrame,
    label: str,
    destinations: tuple[str, ...] = ("excel", "report"),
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
    published = {}
    for destination in destinations:
        frame_key, label_key = HANDOFF_KEYS[destination]
        session_state[frame_key] = frame.copy(deep=True)
        session_state[label_key] = label.strip()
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

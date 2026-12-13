from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def run_fingerprint(symbol: str, task: str, roles: list[str], context: dict,
                    model: str) -> str:
    """Stable identity for a specific research request and its evidence snapshot."""
    payload = {
        "symbol": str(symbol or "").strip().upper(),
        "task": str(task or "").strip(),
        "roles": [str(role) for role in roles],
        "context": context if isinstance(context, dict) else {},
        "model": str(model or "").strip(),
    }
    def safe_value(value):
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {str(key): safe_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe_value(item) for item in value]
        if value is None or isinstance(value, (str, int, bool)):
            return value
        return str(value)

    encoded = json.dumps(safe_value(payload), sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def create_agent_run(fingerprint: str, roles: list[str]) -> dict[str, Any]:
    planned = list(dict.fromkeys(str(role).strip() for role in roles if str(role).strip()))
    if not fingerprint or not planned:
        raise ValueError("A run fingerprint and at least one agent role are required.")
    if len(planned) > 20:
        raise ValueError("Agent workflow is limited to 20 roles per run.")
    return {
        "fingerprint": str(fingerprint),
        "planned_roles": planned,
        "completed_roles": [],
        "outputs": [],
        "status": "ready",
        "last_error": "",
    }


def next_pending_agent(run: dict[str, Any]) -> str | None:
    if not isinstance(run, dict):
        raise ValueError("Agent run must be an object.")
    planned = run.get("planned_roles", [])
    completed = run.get("completed_roles", [])
    if not isinstance(planned, list) or not isinstance(completed, list):
        raise ValueError("Agent run role lists are malformed.")
    for role in planned:
        if role not in completed:
            return role
    return None


def record_agent_result(run: dict[str, Any], role: str, analysis: str) -> dict[str, Any]:
    """Append one successful agent result as a durable session checkpoint."""
    if not isinstance(run, dict):
        raise ValueError("Agent run must be an object.")
    expected = next_pending_agent(run)
    if expected is None or role != expected:
        raise ValueError("Agent result is out of sequence or the workflow is complete.")
    if not isinstance(analysis, str) or not analysis.strip():
        raise ValueError("Agent analysis must be a non-empty string.")
    if len(analysis) > 200_000:
        raise ValueError("Agent analysis exceeds the 200,000-character safety limit.")
    outputs = run.setdefault("outputs", [])
    completed = run.setdefault("completed_roles", [])
    if not isinstance(outputs, list) or not isinstance(completed, list):
        raise ValueError("Agent run checkpoints are malformed.")
    outputs.append({"agent": role, "analysis": analysis.strip()})
    completed.append(role)
    run["status"] = "completed" if next_pending_agent(run) is None else "running"
    run["last_error"] = ""
    return run

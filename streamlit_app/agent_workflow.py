from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def run_fingerprint(symbol: str, task: str, roles: list[str], context: dict,
                    model: str, dependencies: dict[str, list[str]] | None = None) -> str:
    """Stable identity for a specific research request and its evidence snapshot."""
    payload = {
        "symbol": str(symbol or "").strip().upper(),
        "task": str(task or "").strip(),
        "roles": [str(role) for role in roles],
        "context": context if isinstance(context, dict) else {},
        "model": str(model or "").strip(),
        "dependencies": {key: sorted(value) for key, value in sorted((dependencies or {}).items())},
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


def _normalize_agent_dependencies(planned: list[str], dependencies: dict[str, list[str]] | None) -> dict[str, list[str]]:
    """Validate and normalize a directed acyclic agent dependency graph."""
    if dependencies is None:
        dependencies = {}
    if not isinstance(dependencies, dict):
        raise ValueError("Agent dependencies must be an object keyed by planned role.")
    unknown_keys = set(dependencies) - set(planned)
    if unknown_keys:
        raise ValueError("Agent dependencies contain an unknown role.")
    normalized: dict[str, list[str]] = {}
    for role in planned:
        raw = dependencies.get(role, [])
        if not isinstance(raw, list):
            raise ValueError("Each agent dependency list must be an array.")
        deps = []
        for dependency in raw:
            if not isinstance(dependency, str) or dependency not in planned:
                raise ValueError("Agent dependency references an unknown role.")
            if dependency == role:
                raise ValueError("An agent cannot depend on itself.")
            if dependency not in deps:
                deps.append(dependency)
        normalized[role] = deps
    resolved = set()
    while len(resolved) < len(planned):
        ready = {role for role in planned if role not in resolved
                 and all(dep in resolved for dep in normalized[role])}
        if not ready:
            raise ValueError("Agent dependencies contain a cycle.")
        resolved.update(ready)
    return normalized


def ready_agents(run: dict[str, Any]) -> list[str]:
    """Return unfinished roles whose declared prerequisites have completed."""
    if not isinstance(run, dict):
        raise ValueError("Agent run must be an object.")
    planned = run.get("planned_roles", [])
    completed = run.get("completed_roles", [])
    if not isinstance(planned, list) or not isinstance(completed, list):
        raise ValueError("Agent run role lists are malformed.")
    dependencies = _normalize_agent_dependencies(planned, run.get("dependencies", {}))
    return [role for role in planned if role not in completed
            and all(dep in completed for dep in dependencies[role])]


def create_agent_run(fingerprint: str, roles: list[str],
                     dependencies: dict[str, list[str]] | None = None) -> dict[str, Any]:
    planned = list(dict.fromkeys(str(role).strip() for role in roles if str(role).strip()))
    if not fingerprint or not planned:
        raise ValueError("A run fingerprint and at least one agent role are required.")
    if len(planned) > 20:
        raise ValueError("Agent workflow is limited to 20 roles per run.")
    if dependencies is None:
        dependencies = {role: ([planned[index - 1]] if index else [])
                       for index, role in enumerate(planned)}
    normalized = _normalize_agent_dependencies(planned, dependencies)
    return {
        "fingerprint": str(fingerprint),
        "planned_roles": planned,
        "dependencies": normalized,
        "completed_roles": [],
        "outputs": [],
        "status": "ready",
        "last_error": "",
        "run_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def next_pending_agent(run: dict[str, Any]) -> str | None:
    ready = ready_agents(run)
    return ready[0] if ready else None


def record_agent_result(run: dict[str, Any], role: str, analysis: str) -> dict[str, Any]:
    """Append one successful agent result as a durable session checkpoint."""
    if not isinstance(run, dict):
        raise ValueError("Agent run must be an object.")
    ready = ready_agents(run)
    if role not in ready:
        raise ValueError("Agent result is out of sequence, blocked by dependencies, or the workflow is complete.")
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



def export_agent_run(run: dict[str, Any]) -> str:
    """Serialize a validated checkpoint for explicit user-controlled backup."""
    validate_agent_run(run)
    payload = {"format": "ulil-agent-run", "version": 1, "run": run}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    if len(encoded.encode("utf-8")) > 1_000_000:
        raise ValueError("Agent checkpoint export exceeds the 1 MB safety limit.")
    return encoded


def restore_agent_run(raw: str | bytes) -> dict[str, Any]:
    """Restore a user-supplied checkpoint after strict structure validation."""
    if isinstance(raw, bytes):
        if len(raw) > 1_000_000:
            raise ValueError("Agent checkpoint file exceeds the 1 MB safety limit.")
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Agent checkpoint must be UTF-8 JSON.") from exc
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > 1_000_000:
        raise ValueError("Agent checkpoint must be UTF-8 JSON no larger than 1 MB.")
    try:
        payload = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("Agent checkpoint contains invalid JSON.") from exc
    if not isinstance(payload, dict) or payload.get("format") != "ulil-agent-run" or payload.get("version") != 1:
        raise ValueError("Unsupported agent checkpoint format or version.")
    run = payload.get("run")
    validate_agent_run(run)
    return run


def validate_agent_run(run: dict[str, Any]) -> None:
    """Validate checkpoint invariants before import or export."""
    if not isinstance(run, dict):
        raise ValueError("Agent checkpoint must contain an object.")
    fingerprint = run.get("fingerprint")
    planned = run.get("planned_roles")
    completed = run.get("completed_roles")
    outputs = run.get("outputs")
    if not isinstance(fingerprint, str) or not fingerprint or len(fingerprint) > 256:
        raise ValueError("Agent checkpoint fingerprint is invalid.")
    if not isinstance(planned, list) or not planned or len(planned) > 20:
        raise ValueError("Agent checkpoint planned roles are invalid.")
    if any(not isinstance(role, str) or not role.strip() or len(role) > 100 for role in planned):
        raise ValueError("Agent checkpoint contains an invalid role.")
    if len(set(planned)) != len(planned):
        raise ValueError("Agent checkpoint contains duplicate planned roles.")
    if not isinstance(completed, list) or not isinstance(outputs, list):
        raise ValueError("Agent checkpoint results are malformed.")
    if len(completed) > len(planned) or len(set(completed)) != len(completed):
        raise ValueError("Agent checkpoint completed roles are out of sequence.")
    if any(role not in planned for role in completed):
        raise ValueError("Agent checkpoint contains an unknown completed role.")
    legacy_dependencies = run.get("dependencies")
    if legacy_dependencies is None:
        legacy_dependencies = {role: ([planned[index - 1]] if index else [])
                              for index, role in enumerate(planned)}
    dependencies = _normalize_agent_dependencies(planned, legacy_dependencies)
    completed_so_far = set()
    for role in completed:
        if not all(dep in completed_so_far for dep in dependencies[role]):
            raise ValueError("Agent checkpoint completed roles violate dependency order.")
        completed_so_far.add(role)
    if len(outputs) != len(completed):
        raise ValueError("Agent checkpoint output count does not match completed roles.")
    for index, item in enumerate(outputs):
        if not isinstance(item, dict) or item.get("agent") != completed[index]:
            raise ValueError("Agent checkpoint output sequence is invalid.")
        analysis = item.get("analysis")
        if not isinstance(analysis, str) or not analysis.strip() or len(analysis) > 200_000:
            raise ValueError("Agent checkpoint contains an invalid analysis result.")
    if run.get("status") not in {"ready", "running", "completed", "interrupted"}:
        raise ValueError("Agent checkpoint status is invalid.")
    if not isinstance(run.get("last_error", ""), str) or len(run.get("last_error", "")) > 2000:
        raise ValueError("Agent checkpoint error field is invalid.")


def _agent_db_path(db_path: str | Path | None = None) -> str:
    """Resolve the local run registry path; set ULIL_AGENT_DB_PATH for durable mounted storage."""
    if db_path is not None:
        return str(db_path)
    configured = os.environ.get("ULIL_AGENT_DB_PATH", "").strip()
    return configured or str(Path(__file__).resolve().parent / ".ulil_agent_runs.sqlite3")


def _connect_agent_db(db_path: str | Path | None = None):
    path = _agent_db_path(db_path)
    if path != ":memory:":
        Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.execute("PRAGMA busy_timeout=15000")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS agent_runs (
            run_id TEXT PRIMARY KEY,
            fingerprint TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            payload TEXT NOT NULL
        )
    """)
    connection.execute("CREATE INDEX IF NOT EXISTS idx_agent_runs_updated ON agent_runs(updated_at DESC)")
    return connection


@contextmanager
def _agent_db(db_path: str | Path | None = None):
    connection = _connect_agent_db(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def save_agent_run(run: dict[str, Any], db_path: str | Path | None = None) -> dict[str, str]:
    """Persist a validated checkpoint in the local SQLite run registry."""
    validate_agent_run(run)
    run_id = run.get("run_id")
    if not isinstance(run_id, str) or not run_id or len(run_id) > 100:
        raise ValueError("Agent run ID is invalid.")
    now = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(run, ensure_ascii=False, sort_keys=True, allow_nan=False)
    created_at = str(run.get("created_at") or now)
    with _agent_db(db_path) as connection:
        existing = connection.execute("SELECT created_at FROM agent_runs WHERE run_id = ?", (run_id,)).fetchone()
        if existing:
            created_at = existing[0]
        connection.execute("""
            INSERT INTO agent_runs(run_id, fingerprint, status, created_at, updated_at, payload)
            VALUES(?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                fingerprint=excluded.fingerprint, status=excluded.status,
                updated_at=excluded.updated_at, payload=excluded.payload
        """, (run_id, run["fingerprint"], run["status"], created_at, now, payload))
    return {"run_id": run_id, "created_at": created_at, "updated_at": now}


def list_agent_runs(limit: int = 25, db_path: str | Path | None = None) -> list[dict[str, str]]:
    if not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("Agent run history limit must be between 1 and 100.")
    with _agent_db(db_path) as connection:
        rows = connection.execute("""
            SELECT run_id, fingerprint, status, created_at, updated_at
            FROM agent_runs ORDER BY updated_at DESC LIMIT ?
        """, (limit,)).fetchall()
    return [{"run_id": row[0], "fingerprint": row[1], "status": row[2],
             "created_at": row[3], "updated_at": row[4]} for row in rows]


def load_agent_run(run_id: str, db_path: str | Path | None = None) -> dict[str, Any]:
    if not isinstance(run_id, str) or not run_id or len(run_id) > 100:
        raise ValueError("Agent run ID is invalid.")
    with _agent_db(db_path) as connection:
        row = connection.execute("SELECT payload FROM agent_runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError("Agent run was not found in the local history.")
    try:
        run = json.loads(row[0], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("Stored agent run contains invalid JSON.") from exc
    validate_agent_run(run)
    return run


def delete_agent_run(run_id: str, db_path: str | Path | None = None) -> bool:
    if not isinstance(run_id, str) or not run_id or len(run_id) > 100:
        raise ValueError("Agent run ID is invalid.")
    with _agent_db(db_path) as connection:
        cursor = connection.execute("DELETE FROM agent_runs WHERE run_id = ?", (run_id,))
        return cursor.rowcount > 0

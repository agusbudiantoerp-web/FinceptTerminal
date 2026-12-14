"""Validated persona configuration for ULIL Terminal research agents.

Profiles are instructions only. They do not grant agents arbitrary code execution,
broker access, or permission to submit orders.
"""
from __future__ import annotations

import json
import re
from typing import Any

MAX_PROFILES = 20
MAX_NAME_LENGTH = 48
MAX_MANDATE_LENGTH = 2000

DEFAULT_AGENT_PROFILES = [
    {"name": "Equity Analyst", "mandate": "Analyze business model, financial quality, valuation inputs, competitive position and equity risks."},
    {"name": "Macro Strategist", "mandate": "Assess macro regime, rates, FX, commodities and transmission channels. Do not invent current macro releases."},
    {"name": "News Intelligence Analyst", "mandate": "Cluster supplied headlines, identify entities, event types, potential market transmission and items requiring verification."},
    {"name": "Quant Risk Analyst", "mandate": "Interpret supplied price-derived statistics, factor exposures, volatility, drawdown and model limitations."},
    {"name": "Investment Committee", "mandate": "Synthesize prior analyst notes into a balanced decision memo, challenge assumptions and identify unresolved diligence."},
]


def normalize_agent_profile(profile: dict[str, Any]) -> dict[str, str]:
    if not isinstance(profile, dict):
        raise ValueError("Agent profile must be an object.")
    name = str(profile.get("name", "")).strip()
    mandate = str(profile.get("mandate", "")).strip()
    if not name or len(name) > MAX_NAME_LENGTH:
        raise ValueError(f"Agent name must contain 1–{MAX_NAME_LENGTH} characters.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 &()_./+-]*", name):
        raise ValueError("Agent name contains unsupported characters.")
    if not mandate or len(mandate) > MAX_MANDATE_LENGTH:
        raise ValueError(f"Agent mandate must contain 1–{MAX_MANDATE_LENGTH} characters.")
    return {"name": name, "mandate": mandate}


def validate_agent_profiles(profiles: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not isinstance(profiles, list) or not profiles or len(profiles) > MAX_PROFILES:
        raise ValueError(f"Provide between 1 and {MAX_PROFILES} agent profiles.")
    normalized = [normalize_agent_profile(item) for item in profiles]
    names = [item["name"].casefold() for item in normalized]
    if len(names) != len(set(names)):
        raise ValueError("Agent names must be unique.")
    return normalized


def export_agent_profiles(profiles: list[dict[str, Any]]) -> str:
    clean = validate_agent_profiles(profiles)
    return json.dumps({"schema_version": 1, "profiles": clean}, indent=2, ensure_ascii=False)


def import_agent_profiles(raw: str | bytes) -> list[dict[str, str]]:
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError, UnicodeDecodeError) as exc:
        raise ValueError("Invalid agent profile JSON.") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported agent profile schema version.")
    return validate_agent_profiles(payload.get("profiles"))

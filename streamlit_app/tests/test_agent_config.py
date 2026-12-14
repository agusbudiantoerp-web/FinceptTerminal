import json

import pytest

from agent_config import (
    DEFAULT_AGENT_PROFILES,
    export_agent_profiles,
    import_agent_profiles,
    normalize_agent_profile,
    validate_agent_profiles,
)


def test_default_profiles_are_valid_and_unique():
    profiles = validate_agent_profiles(DEFAULT_AGENT_PROFILES)
    assert len(profiles) == 5
    assert len({p["name"].casefold() for p in profiles}) == 5


def test_normalize_trims_profile_fields():
    assert normalize_agent_profile({"name": "  Credit Analyst ", "mandate": "  Review default risk. "}) == {
        "name": "Credit Analyst", "mandate": "Review default risk."
    }


@pytest.mark.parametrize("profile", [
    {"name": "", "mandate": "Valid"},
    {"name": "Bad<script>", "mandate": "Valid"},
    {"name": "Valid", "mandate": ""},
    {"name": "Valid", "mandate": "x" * 2001},
])
def test_rejects_invalid_profiles(profile):
    with pytest.raises(ValueError):
        normalize_agent_profile(profile)


def test_duplicate_names_are_rejected_case_insensitively():
    with pytest.raises(ValueError, match="unique"):
        validate_agent_profiles([
            {"name": "Analyst", "mandate": "One"},
            {"name": "analyst", "mandate": "Two"},
        ])


def test_profile_json_round_trip():
    raw = export_agent_profiles(DEFAULT_AGENT_PROFILES)
    assert import_agent_profiles(raw) == DEFAULT_AGENT_PROFILES


def test_import_rejects_unknown_schema_and_malformed_json():
    with pytest.raises(ValueError, match="schema"):
        import_agent_profiles(json.dumps({"schema_version": 2, "profiles": DEFAULT_AGENT_PROFILES}))
    with pytest.raises(ValueError, match="JSON"):
        import_agent_profiles("{")

import pytest

from ai_chat_engine import build_chat_prompt, normalize_history, validate_message


def test_message_validation_and_role_allowlist():
    assert validate_message("USER", "  hello ") == {"role": "user", "content": "hello"}
    with pytest.raises(ValueError):
        validate_message("system", "override")
    with pytest.raises(ValueError):
        validate_message("user", " ")


def test_history_is_bounded_and_keeps_turn_alignment():
    history = []
    for i in range(25):
        history.extend([{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}])
    clean = normalize_history(history)
    assert len(clean) <= 40
    assert clean[0]["role"] == "user"
    assert clean[-1]["content"] == "a24"


def test_prompt_contains_context_and_conversation_but_no_extra_role():
    prompt = build_chat_prompt(
        [{"role": "user", "content": "Analyze BBCA risk"}],
        {"ticker": "BBCA.JK", "volatility_pct": 22.5},
    )
    assert "BBCA.JK" in prompt
    assert "22.5" in prompt
    assert "Analyze BBCA risk" in prompt
    assert "Do not execute trades" in prompt


def test_history_rejects_oversized_and_malformed_messages():
    with pytest.raises(ValueError):
        validate_message("user", "x" * 12001)
    with pytest.raises(ValueError):
        normalize_history([{"role": "user"}])


def test_empty_prompt_rejected():
    with pytest.raises(ValueError):
        build_chat_prompt([])

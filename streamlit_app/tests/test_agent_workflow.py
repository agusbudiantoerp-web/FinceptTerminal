import pytest

from agent_workflow import (
    create_agent_run,
    next_pending_agent,
    record_agent_result,
    run_fingerprint,
)


def test_fingerprint_is_stable_and_context_sensitive():
    base = run_fingerprint("bbca.jk", "Assess risk", ["Equity Analyst"], {"price": 100}, "model-a")
    assert base == run_fingerprint("BBCA.JK", "Assess risk", ["Equity Analyst"], {"price": 100}, "model-a")
    assert base != run_fingerprint("BBCA.JK", "Assess risk", ["Equity Analyst"], {"price": 101}, "model-a")
    assert base != run_fingerprint("BBCA.JK", "Assess risk", ["Equity Analyst"], {"price": 100}, "model-b")


def test_run_checkpoints_agents_in_order_and_resumes():
    run = create_agent_run("fingerprint", ["Equity Analyst", "Quant Risk Analyst"])
    assert next_pending_agent(run) == "Equity Analyst"
    record_agent_result(run, "Equity Analyst", "Fundamental note")
    assert next_pending_agent(run) == "Quant Risk Analyst"
    assert run["completed_roles"] == ["Equity Analyst"]
    record_agent_result(run, "Quant Risk Analyst", "Risk note")
    assert next_pending_agent(run) is None
    assert run["status"] == "completed"
    assert len(run["outputs"]) == 2


def test_run_rejects_out_of_order_agent_result():
    run = create_agent_run("fingerprint", ["Equity Analyst", "Macro Strategist"])
    with pytest.raises(ValueError, match="out of sequence"):
        record_agent_result(run, "Macro Strategist", "Note")


@pytest.mark.parametrize("roles", [[], [" "], [f"Agent {i}" for i in range(21)]])
def test_run_rejects_empty_or_oversized_plan(roles):
    with pytest.raises(ValueError):
        create_agent_run("fingerprint", roles)


@pytest.mark.parametrize("analysis", ["", "   ", None, "x" * 200001])
def test_checkpoint_rejects_empty_or_oversized_analysis(analysis):
    run = create_agent_run("fingerprint", ["Equity Analyst"])
    with pytest.raises(ValueError):
        record_agent_result(run, "Equity Analyst", analysis)


def test_fingerprint_normalizes_non_finite_market_data_values():
    clean = run_fingerprint("A", "task", ["Agent"], {"bad": None}, "model")
    missing = run_fingerprint("A", "task", ["Agent"], {"bad": float("nan")}, "model")
    assert clean == missing

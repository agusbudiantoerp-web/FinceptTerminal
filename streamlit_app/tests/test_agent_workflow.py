import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_workflow import (
    create_agent_run,
    next_pending_agent,
    ready_agents,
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



def test_agent_checkpoint_round_trip_preserves_resume_state():
    from agent_workflow import export_agent_run, restore_agent_run

    run = create_agent_run("fingerprint", ["Equity Analyst", "Quant Risk Analyst"])
    record_agent_result(run, "Equity Analyst", "Evidence-based note")
    restored = restore_agent_run(export_agent_run(run))
    assert restored == run
    assert next_pending_agent(restored) == "Quant Risk Analyst"


@pytest.mark.parametrize("payload", [
    "not json",
    '{"format":"other","version":1,"run":{}}',
    '{"format":"ulil-agent-run","version":2,"run":{}}',
    '{"format":"ulil-agent-run","version":1,"run":{"fingerprint":"x","planned_roles":["A","B"],"completed_roles":["B"],"outputs":[{"agent":"B","analysis":"note"}],"status":"running","last_error":""}}',
    '{"format":"ulil-agent-run","version":1,"run":{"fingerprint":"x","planned_roles":["A"],"completed_roles":["A"],"outputs":[{"agent":"A","analysis":"NaN"}],"status":"completed","last_error":"","extra":NaN}}',
])
def test_agent_checkpoint_import_rejects_malformed_or_unsafe_payload(payload):
    from agent_workflow import restore_agent_run

    with pytest.raises(ValueError):
        restore_agent_run(payload)


def test_agent_checkpoint_enforces_size_limit():
    from agent_workflow import restore_agent_run

    with pytest.raises(ValueError, match="1 MB"):
        restore_agent_run(b"x" * 1_000_001)


def test_agent_checkpoint_export_rejects_corrupt_run():
    from agent_workflow import export_agent_run

    with pytest.raises(ValueError):
        export_agent_run({"fingerprint": "x", "planned_roles": ["A", "B"],
                          "completed_roles": ["B"], "outputs": [], "status": "running"})



def test_sqlite_agent_run_registry_round_trip_and_history(tmp_path):
    from agent_workflow import save_agent_run, list_agent_runs, load_agent_run

    db = tmp_path / "agent_history.sqlite3"
    run = create_agent_run("persisted-fingerprint", ["Equity Analyst", "Quant Risk Analyst"])
    record_agent_result(run, "Equity Analyst", "Stored analyst note")
    saved = save_agent_run(run, db)
    assert saved["run_id"] == run["run_id"]
    assert load_agent_run(run["run_id"], db) == run
    history = list_agent_runs(db_path=db)
    assert len(history) == 1
    assert history[0]["status"] == "running"
    assert history[0]["fingerprint"] == "persisted-fingerprint"


def test_sqlite_agent_run_registry_updates_same_run_and_deletes(tmp_path):
    from agent_workflow import save_agent_run, list_agent_runs, load_agent_run, delete_agent_run

    db = tmp_path / "agent_history.sqlite3"
    run = create_agent_run("fingerprint", ["Equity Analyst"])
    save_agent_run(run, db)
    record_agent_result(run, "Equity Analyst", "Completed note")
    save_agent_run(run, db)
    assert len(list_agent_runs(db_path=db)) == 1
    assert load_agent_run(run["run_id"], db)["status"] == "completed"
    assert delete_agent_run(run["run_id"], db) is True
    assert list_agent_runs(db_path=db) == []


def test_sqlite_registry_rejects_invalid_run_and_limit(tmp_path):
    from agent_workflow import save_agent_run, list_agent_runs

    with pytest.raises(ValueError):
        save_agent_run({"fingerprint": "bad"}, tmp_path / "bad.sqlite3")
    with pytest.raises(ValueError):
        list_agent_runs(limit=101, db_path=tmp_path / "bad.sqlite3")


def test_history_read_and_delete_close_database_connections(monkeypatch, tmp_path):
    import agent_workflow

    real_connect = agent_workflow._connect_agent_db
    opened = []

    class TrackedConnection:
        def __init__(self, connection):
            self.connection = connection
            self.closed = False
            opened.append(self)

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def __enter__(self):
            self.connection.__enter__()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return self.connection.__exit__(exc_type, exc_value, traceback)

        def close(self):
            self.closed = True
            self.connection.close()

    def tracked_connect(db_path=None):
        return TrackedConnection(real_connect(db_path))

    monkeypatch.setattr(agent_workflow, "_connect_agent_db", tracked_connect)
    db = tmp_path / "connection_lifecycle.sqlite3"
    run = create_agent_run("connection-fingerprint", ["Equity Analyst"])
    agent_workflow.save_agent_run(run, db)

    assert agent_workflow.list_agent_runs(db_path=db)
    assert opened[-1].closed is True
    assert agent_workflow.load_agent_run(run["run_id"], db)["run_id"] == run["run_id"]
    assert opened[-1].closed is True
    assert agent_workflow.delete_agent_run(run["run_id"], db) is True
    assert opened[-1].closed is True



def test_dependency_graph_allows_independent_agents_and_blocks_early_execution():
    roles = ["Fundamentals", "Macro", "Risk", "Portfolio"]
    run = create_agent_run("fingerprint", roles, {
        "Risk": ["Fundamentals", "Macro"],
        "Portfolio": ["Risk"],
    })
    assert ready_agents(run) == ["Fundamentals", "Macro"]
    record_agent_result(run, "Macro", "Macro analysis")
    assert ready_agents(run) == ["Fundamentals"]
    with pytest.raises(ValueError, match="dependencies"):
        record_agent_result(run, "Risk", "Premature risk analysis")
    record_agent_result(run, "Fundamentals", "Fundamental analysis")
    assert ready_agents(run) == ["Risk"]
    record_agent_result(run, "Risk", "Risk analysis")
    assert ready_agents(run) == ["Portfolio"]
    record_agent_result(run, "Portfolio", "Portfolio recommendation")
    assert next_pending_agent(run) is None
    assert run["status"] == "completed"


@pytest.mark.parametrize("dependencies", [
    {"A": ["A"]},
    {"A": ["B"], "B": ["A"]},
    {"Unknown": ["A"]},
    {"A": "B"},
    {"A": ["Missing"]},
])
def test_dependency_graph_rejects_invalid_edges_and_cycles(dependencies):
    with pytest.raises(ValueError):
        create_agent_run("fingerprint", ["A", "B"], dependencies)


def test_dependency_checkpoint_round_trip_preserves_ready_roles():
    from agent_workflow import export_agent_run, restore_agent_run

    run = create_agent_run("fingerprint", ["Fundamentals", "Macro", "Risk"],
                           {"Risk": ["Fundamentals", "Macro"]})
    record_agent_result(run, "Macro", "Macro note")
    restored = restore_agent_run(export_agent_run(run))
    assert restored["dependencies"] == {
        "Fundamentals": [], "Macro": [], "Risk": ["Fundamentals", "Macro"]
    }
    assert ready_agents(restored) == ["Fundamentals"]


def test_checkpoint_validation_rejects_dependency_order_violation():
    from agent_workflow import validate_agent_run

    run = create_agent_run("fingerprint", ["Fundamentals", "Risk"],
                           {"Risk": ["Fundamentals"]})
    run["completed_roles"] = ["Risk"]
    run["outputs"] = [{"agent": "Risk", "analysis": "Invalid early result"}]
    with pytest.raises(ValueError, match="dependency order"):
        validate_agent_run(run)



def test_run_fingerprint_changes_when_dependency_graph_changes():
    from agent_workflow import run_fingerprint

    context = {"ticker": "BBCA.JK", "last_price": 9000}
    roles = ["Equity Analyst", "Macro Strategist", "Risk Analyst"]
    first = run_fingerprint("BBCA.JK", "Assess risk", roles, context, "model",
                            {"Equity Analyst": [], "Macro Strategist": [],
                             "Risk Analyst": ["Equity Analyst", "Macro Strategist"]})
    reordered = run_fingerprint("BBCA.JK", "Assess risk", roles, context, "model",
                                {"Equity Analyst": [], "Macro Strategist": [],
                                 "Risk Analyst": ["Macro Strategist", "Equity Analyst"]})
    changed = run_fingerprint("BBCA.JK", "Assess risk", roles, context, "model",
                              {"Equity Analyst": [], "Macro Strategist": [],
                               "Risk Analyst": ["Equity Analyst"]})
    assert first == reordered
    assert first != changed

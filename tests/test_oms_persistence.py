import sqlite3

import pytest

from streamlit_app.oms_persistence import append_event, initialize_database, load_state, save_order, save_order_event, save_order_events_batch
from streamlit_app.order_management import audit_order_history, create_order, transition_order


def test_order_and_event_survive_reload(tmp_path):
    db = tmp_path / "oms.sqlite3"
    order = create_order("BBCA.JK", "BUY", "LIMIT", 10, 100, limit_price=99)
    created = {
        "Timestamp UTC": order["Created UTC"], "Order ID": order["Order ID"],
        "Action": "CREATE", "Previous Status": None, "New Status": order["Status"],
        "Fill Quantity": 0.0, "Fill Price": None, "Remaining Quantity": 10.0,
    }
    save_order_event(order, created, db)
    updated, filled = transition_order(order, "PARTIAL_FILL", 4, 98)
    save_order_event(updated, filled, db)

    orders, events = load_state(db)
    assert len(orders) == 1
    assert orders[0]["Status"] == "PAPER PARTIALLY FILLED"
    assert orders[0]["Filled Quantity"] == 4
    assert [event["Action"] for event in events] == ["CREATE", "PARTIAL_FILL"]


def test_event_cannot_be_written_for_unknown_order(tmp_path):
    event = {"Order ID": "MISSING", "Timestamp UTC": "now", "Action": "FILL"}
    with pytest.raises(ValueError, match="belum tersimpan"):
        append_event(event, tmp_path / "oms.sqlite3")


def test_event_ledger_is_append_only_and_order_updates_are_upserts(tmp_path):
    db = tmp_path / "oms.sqlite3"
    order = create_order("TLKM.JK", "SELL", "MARKET", 5, 3000)
    save_order(order, db)
    event = {"Order ID": order["Order ID"], "Timestamp UTC": "t1", "Action": "CREATE"}
    append_event(event, db)
    save_order({**order, "Status": "PAPER CANCELLED"}, db)
    orders, events = load_state(db)
    assert orders[0]["Status"] == "PAPER CANCELLED"
    assert len(events) == 1
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM oms_order_events").fetchone()[0] == 1



def test_atomic_save_rejects_mismatched_event_without_mutating_order(tmp_path):
    db = tmp_path / "oms.sqlite3"
    order = create_order("BBCA.JK", "BUY", "MARKET", 2, 100)
    event = {"Order ID": "OTHER", "Timestamp UTC": "t1", "Action": "CREATE"}
    with pytest.raises(ValueError, match="same non-empty Order ID"):
        save_order_event(order, event, db)
    orders, events = load_state(db)
    assert orders == []
    assert events == []


def test_atomic_save_rolls_back_order_when_event_insert_fails(tmp_path):
    db = tmp_path / "oms.sqlite3"
    order = create_order("BBCA.JK", "BUY", "MARKET", 2, 100)
    created = {"Order ID": order["Order ID"], "Timestamp UTC": "t1", "Action": "CREATE"}
    save_order_event(order, created, db)
    updated = {**order, "Status": "PAPER CANCELLED"}
    with sqlite3.connect(db) as connection:
        connection.execute("""
            CREATE TRIGGER reject_test_event
            BEFORE INSERT ON oms_order_events
            BEGIN
                SELECT RAISE(ABORT, 'simulated audit write failure');
            END;
        """)
    event = {"Order ID": order["Order ID"], "Timestamp UTC": "t2", "Action": "CANCEL"}
    with pytest.raises(sqlite3.IntegrityError, match="simulated audit write failure"):
        save_order_event(updated, event, db)
    orders, events = load_state(db)
    assert orders[0]["Status"] == "PAPER NEW"
    assert [item["Action"] for item in events] == ["CREATE"]



def test_order_history_audit_passes_for_consistent_lifecycle(tmp_path):
    db = tmp_path / "oms.sqlite3"
    order = create_order("BBCA.JK", "BUY", "LIMIT", 10, 100, limit_price=99)
    created = {
        "Timestamp UTC": order["Created UTC"], "Order ID": order["Order ID"],
        "Action": "CREATE", "Previous Status": None, "New Status": order["Status"],
        "Fill Quantity": 0.0, "Fill Price": None, "Remaining Quantity": 10.0,
    }
    save_order_event(order, created, db)
    updated, fill_event = transition_order(order, "PARTIAL_FILL", 4, 98)
    save_order_event(updated, fill_event, db)
    orders, events = load_state(db)
    report = audit_order_history(orders, events)
    assert report.iloc[0]["Integrity"] == "PASS"
    assert report.iloc[0]["Event Count"] == 2


def test_order_history_audit_flags_snapshot_mismatch_and_orphan_event():
    order = {
        "Order ID": "ULIL-1", "Symbol": "BBCA.JK",
        "Status": "PAPER FILLED", "Remaining Quantity": 0.0,
    }
    events = [
        {"Order ID": "ULIL-1", "Action": "CREATE", "Previous Status": None,
         "New Status": "PAPER NEW", "Remaining Quantity": 10.0},
        {"Order ID": "ULIL-ORPHAN", "Action": "FILL", "New Status": "PAPER FILLED",
         "Remaining Quantity": 0.0},
    ]
    report = audit_order_history([order], events).set_index("Order ID")
    assert report.loc["ULIL-1", "Integrity"] == "CHECK"
    assert "SNAPSHOT_STATUS_MISMATCH" in report.loc["ULIL-1", "Issues"]
    assert report.loc["ULIL-ORPHAN", "Issues"] == "ORPHAN_EVENT_WITHOUT_ORDER"


def test_batch_save_persists_all_parent_orders_and_events_atomically(tmp_path):
    db = tmp_path / "oms.sqlite3"
    pairs = []
    for symbol in ("BBCA.JK", "TLKM.JK"):
        order = create_order(symbol, "BUY", "MARKET", 10, 100)
        event = {
            "Order ID": order["Order ID"], "Timestamp UTC": order["Created UTC"],
            "Action": "CREATE", "Previous Status": None,
            "New Status": order["Status"], "Remaining Quantity": order["Remaining Quantity"],
            "Source": "PRETRADE_APPROVED_HANDOFF",
        }
        pairs.append((order, event))
    save_order_events_batch(pairs, db)
    orders, events = load_state(db)
    assert {row["Symbol"] for row in orders} == {"BBCA.JK", "TLKM.JK"}
    assert len(events) == 2
    assert all(row["Action"] == "CREATE" for row in events)


def test_batch_save_rolls_back_every_order_if_any_audit_insert_fails(tmp_path):
    db = tmp_path / "oms.sqlite3"
    pairs = []
    for symbol in ("BBCA.JK", "TLKM.JK"):
        order = create_order(symbol, "BUY", "MARKET", 10, 100)
        event = {
            "Order ID": order["Order ID"], "Timestamp UTC": order["Created UTC"],
            "Action": "CREATE", "New Status": order["Status"],
        }
        pairs.append((order, event))
    initialize_database(db)
    with sqlite3.connect(db) as connection:
        connection.execute("""
            CREATE TRIGGER reject_second_batch_event
            BEFORE INSERT ON oms_order_events
            WHEN NEW.order_id = '""" + pairs[1][0]["Order ID"] + """'
            BEGIN
                SELECT RAISE(ABORT, 'simulated second audit failure');
            END;
        """)
    with pytest.raises(sqlite3.IntegrityError, match="simulated second audit failure"):
        save_order_events_batch(pairs, db)
    orders, events = load_state(db)
    assert orders == []
    assert events == []


def test_batch_save_rejects_duplicate_or_mismatched_order_ids(tmp_path):
    db = tmp_path / "oms.sqlite3"
    order = create_order("BBCA.JK", "BUY", "MARKET", 1, 100)
    event = {"Order ID": order["Order ID"], "Timestamp UTC": "t1", "Action": "CREATE"}
    with pytest.raises(ValueError, match="duplicate Order IDs"):
        save_order_events_batch([(order, event), (order, event)], db)
    bad_event = {**event, "Order ID": "OTHER"}
    with pytest.raises(ValueError, match="same non-empty Order ID"):
        save_order_events_batch([(order, bad_event)], db)
    orders, events = load_state(db)
    assert orders == []
    assert events == []


def test_ems_plan_and_reconciliation_artifacts_survive_reload(tmp_path):
    from streamlit_app.oms_persistence import load_latest_ems_artifact, save_ems_artifact

    db = tmp_path / "oms.sqlite3"
    order = create_order("BBCA.JK", "BUY", "MARKET", 10, 100)
    save_order(order, db)
    plan_payload = {"schedule": [{"Child Order ID": "CHILD-1"}], "summary": {"Child Orders": 1}}
    recon_payload = {"rows": [{"Status": "FILLED"}], "summary": {"Gate Status": "MATCHED"}}
    assert save_ems_artifact(order["Order ID"], "PLAN", "plan-hash-1", plan_payload, db) is True
    assert save_ems_artifact(order["Order ID"], "RECONCILIATION", "recon-hash-1", recon_payload, db) is True
    assert save_ems_artifact(order["Order ID"], "PLAN", "plan-hash-1", plan_payload, db) is False
    assert load_latest_ems_artifact(order["Order ID"], "PLAN", db)["payload"] == plan_payload
    assert load_latest_ems_artifact(order["Order ID"], "RECONCILIATION", db)["payload"] == recon_payload


def test_ems_artifacts_require_persisted_parent_and_valid_type(tmp_path):
    from streamlit_app.oms_persistence import load_latest_ems_artifact, save_ems_artifact

    db = tmp_path / "oms.sqlite3"
    with pytest.raises(ValueError, match="not persisted"):
        save_ems_artifact("MISSING", "PLAN", "hash", {}, db)
    order = create_order("TLKM.JK", "BUY", "MARKET", 2, 100)
    save_order(order, db)
    with pytest.raises(ValueError, match="artifact type"):
        save_ems_artifact(order["Order ID"], "BROKER_ORDER", "hash", {}, db)
    with pytest.raises(ValueError, match="artifact type"):
        load_latest_ems_artifact(order["Order ID"], "BROKER_ORDER", db)

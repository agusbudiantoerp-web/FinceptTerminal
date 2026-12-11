import sqlite3

import pytest

from streamlit_app.oms_persistence import append_event, load_state, save_order
from streamlit_app.order_management import create_order, transition_order


def test_order_and_event_survive_reload(tmp_path):
    db = tmp_path / "oms.sqlite3"
    order = create_order("BBCA.JK", "BUY", "LIMIT", 10, 100, limit_price=99)
    save_order(order, db)
    created = {
        "Timestamp UTC": order["Created UTC"], "Order ID": order["Order ID"],
        "Action": "CREATE", "Previous Status": None, "New Status": order["Status"],
        "Fill Quantity": 0.0, "Fill Price": None, "Remaining Quantity": 10.0,
    }
    append_event(created, db)
    updated, filled = transition_order(order, "PARTIAL_FILL", 4, 98)
    save_order(updated, db)
    append_event(filled, db)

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

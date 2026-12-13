import pytest

from streamlit_app.portfolio_ledger import account_snapshot, create_account
from streamlit_app.corporate_action_elections import (
    calculate_rights_entitlement, list_corporate_action_elections,
    save_corporate_action_election,
)


def seeded(tmp_path):
    db = tmp_path / "elections.sqlite3"
    create_account("ELECT-TEST", "Election Test", 50000, "IDR", db)
    return db


def test_rights_entitlement_floor_and_exact():
    floor = calculate_rights_entitlement(101, 0.25, 100, fractional_policy="FLOOR")
    exact = calculate_rights_entitlement(101, 0.25, 100, fractional_policy="EXACT")
    assert floor["raw_entitlement"] == pytest.approx(25.25)
    assert floor["rounded_entitlement"] == 25
    assert exact["rounded_entitlement"] == pytest.approx(25.25)
    assert floor["estimated_funding"] == pytest.approx(2500)


def test_save_accept_all_is_persistent_and_idempotent(tmp_path):
    db = seeded(tmp_path)
    args = ("ELECT-TEST", "RIGHTS-1", "BBCA.JK", "IDR", "ACCEPT_ALL",
            100, 0.2, 500, 20, "2027-01-31", "Issuer circular 01", "FLOOR", db)
    cash_before = account_snapshot("ELECT-TEST", db)["cash"]
    result = save_corporate_action_election(*args)
    cash_after = account_snapshot("ELECT-TEST", db)["cash"]
    assert cash_after == pytest.approx(cash_before)
    assert result["status"] == "saved"
    assert result["estimated_funding"] == pytest.approx(10000)
    assert save_corporate_action_election(*args)["status"] == "duplicate"
    rows = list_corporate_action_elections("ELECT-TEST", db)
    assert len(rows) == 1
    assert rows[0]["event_id"] == "RIGHTS-1"
    assert rows[0]["requested_shares"] == 20


def test_partial_decline_and_oversubscribe_rules(tmp_path):
    db = seeded(tmp_path)
    base = ("ELECT-TEST", "RIGHTS-2", "BBCA.JK", "IDR")
    partial = save_corporate_action_election(
        *base, "PARTIAL", 100, 0.2, 500, 10, "2027-01-31", "Circular", "FLOOR", db
    )
    assert partial["requested_shares"] == 10
    with pytest.raises(ValueError, match="OVERSUBSCRIBE"):
        save_corporate_action_election(
            *("ELECT-TEST", "RIGHTS-2-OVER", "BBCA.JK", "IDR"), "OVERSUBSCRIBE", 100, 0.2, 500, 20, "2027-01-31", "Circular", "FLOOR", db
        )
    over = save_corporate_action_election(
        *("ELECT-TEST", "RIGHTS-2-OVER", "BBCA.JK", "IDR"), "OVERSUBSCRIBE", 100, 0.2, 500, 25, "2027-01-31", "Circular", "FLOOR", db
    )
    assert over["estimated_funding"] == pytest.approx(12500)
    decline = save_corporate_action_election(
        "ELECT-TEST", "RIGHTS-3", "BBCA.JK", "IDR", "DECLINE",
        100, 0.2, 500, 0, "2027-01-31", "Circular", "FLOOR", db
    )
    assert decline["estimated_funding"] == 0


def test_conflicting_duplicate_and_invalid_currency_rejected(tmp_path):
    db = seeded(tmp_path)
    args = ("ELECT-TEST", "RIGHTS-4", "BBCA.JK", "IDR", "ACCEPT_ALL",
            100, 0.2, 500, 20, "2027-01-31", "Circular", "FLOOR", db)
    save_corporate_action_election(*args)
    with pytest.raises(ValueError, match="detail berbeda"):
        save_corporate_action_election(
            "ELECT-TEST", "RIGHTS-4", "BBCA.JK", "IDR", "ACCEPT_ALL",
            100, 0.2, 600, 20, "2027-01-31", "Circular", "FLOOR", db
        )
    with pytest.raises(ValueError, match="Currency event"):
        save_corporate_action_election(
            "ELECT-TEST", "RIGHTS-5", "BBCA.JK", "USD", "ACCEPT_ALL",
            100, 0.2, 500, 20, "2027-01-31", "Circular", "FLOOR", db
        )


def test_invalid_entitlement_and_deadline_rejected(tmp_path):
    db = seeded(tmp_path)
    with pytest.raises(ValueError, match="rasio"):
        calculate_rights_entitlement(100, 0, 100)
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        save_corporate_action_election(
            "ELECT-TEST", "RIGHTS-6", "BBCA.JK", "IDR", "ACCEPT_ALL",
            100, 0.2, 500, 20, "31-01-2027", "Circular", "FLOOR", db
        )

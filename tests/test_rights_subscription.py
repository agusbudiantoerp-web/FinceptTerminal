from __future__ import annotations

import pytest

from streamlit_app.portfolio_ledger import account_snapshot, create_account
from streamlit_app.rights_subscription import apply_rights_subscription


def make_account(tmp_path, cash=10000):
    db = tmp_path / "ledger.sqlite3"
    create_account("RIGHTS-TEST", "Rights Test", cash, "IDR", db)
    return db


def test_subscription_debits_cash_and_updates_weighted_average_cost(tmp_path):
    db = make_account(tmp_path)
    result = apply_rights_subscription("RIGHTS-TEST", "EVT-1", "BBRI.JK", 10, 100, "IDR", 5, db)
    snap = account_snapshot("RIGHTS-TEST", db)
    assert result["status"] == "posted"
    assert snap["cash"] == pytest.approx(8995)
    pos = snap["positions"][0]
    assert pos["quantity"] == pytest.approx(10)
    assert pos["average_cost"] == pytest.approx(100.5)
    assert snap["transactions"][0]["side"] == "RIGHTS_SUBSCRIPTION"


def test_existing_position_cost_basis_is_weighted(tmp_path):
    db = make_account(tmp_path)
    # Seed a valid existing paper position through a subscription.
    apply_rights_subscription("RIGHTS-TEST", "EVT-1", "BBRI.JK", 10, 100, "IDR", 0, db)
    apply_rights_subscription("RIGHTS-TEST", "EVT-2", "BBRI.JK", 10, 200, "IDR", 0, db)
    pos = account_snapshot("RIGHTS-TEST", db)["positions"][0]
    assert pos["quantity"] == pytest.approx(20)
    assert pos["average_cost"] == pytest.approx(150)


def test_duplicate_is_idempotent_and_changed_payload_is_rejected(tmp_path):
    db = make_account(tmp_path)
    first = apply_rights_subscription("RIGHTS-TEST", "EVT-1", "BBRI.JK", 10, 100, "IDR", 0, db)
    second = apply_rights_subscription("RIGHTS-TEST", "EVT-1", "BBRI.JK", 10, 100, "IDR", 0, db)
    assert first["status"] == "posted"
    assert second["status"] == "duplicate"
    assert account_snapshot("RIGHTS-TEST", db)["cash"] == pytest.approx(9000)
    with pytest.raises(ValueError, match="detail subscription berbeda"):
        apply_rights_subscription("RIGHTS-TEST", "EVT-1", "BBRI.JK", 11, 100, "IDR", 0, db)


def test_rejects_insufficient_cash_currency_and_invalid_values(tmp_path):
    db = make_account(tmp_path, cash=100)
    with pytest.raises(ValueError, match="cash tersedia"):
        apply_rights_subscription("RIGHTS-TEST", "EVT-1", "BBRI.JK", 2, 100, "IDR", 0, db)
    with pytest.raises(ValueError, match="base currency"):
        apply_rights_subscription("RIGHTS-TEST", "EVT-2", "BBRI.JK", 1, 10, "USD", 0, db)
    with pytest.raises(ValueError, match="Quantity harus positif"):
        apply_rights_subscription("RIGHTS-TEST", "EVT-3", "BBRI.JK", 0, 10, "IDR", 0, db)

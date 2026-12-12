from __future__ import annotations

import pytest

from streamlit_app.portfolio_ledger import account_snapshot, create_account
from streamlit_app.rights_subscription import apply_rights_subscription
from streamlit_app.cash_in_lieu import post_cash_in_lieu


def seeded(tmp_path):
    db = tmp_path / "ledger.sqlite3"
    create_account("CIL-TEST", "CIL Test", 100000, "IDR", db)
    apply_rights_subscription("CIL-TEST", "SEED-1", "BBRI.JK", 10, 100, "IDR", 0, db)
    return db


def test_cash_in_lieu_reduces_quantity_credits_cash_and_realizes_basis(tmp_path):
    db = seeded(tmp_path)
    before = account_snapshot("CIL-TEST", db)
    result = post_cash_in_lieu("CIL-TEST", "CIL-1", "BBRI.JK", 0.5, 120, "IDR", 1, db)
    after = account_snapshot("CIL-TEST", db)
    pos = after["positions"][0]
    assert pos["quantity"] == pytest.approx(9.5)
    assert pos["average_cost"] == pytest.approx(100)
    assert after["cash"] == pytest.approx(before["cash"] + 59)
    assert result["basis_removed"] == pytest.approx(50)
    assert result["realized_pnl"] == pytest.approx(9)


def test_cash_in_lieu_duplicate_is_idempotent_and_conflicts_rejected(tmp_path):
    db = seeded(tmp_path)
    first = post_cash_in_lieu("CIL-TEST", "CIL-1", "BBRI.JK", 0.5, 120, "IDR", 0, db)
    second = post_cash_in_lieu("CIL-TEST", "CIL-1", "BBRI.JK", 0.5, 120, "IDR", 0, db)
    assert first["status"] == "posted"
    assert second["status"] == "duplicate"
    with pytest.raises(ValueError, match="detail berbeda"):
        post_cash_in_lieu("CIL-TEST", "CIL-1", "BBRI.JK", 0.4, 120, "IDR", 0, db)


def test_cash_in_lieu_rejects_overdraw_currency_and_invalid_inputs(tmp_path):
    db = seeded(tmp_path)
    with pytest.raises(ValueError, match="melebihi posisi"):
        post_cash_in_lieu("CIL-TEST", "CIL-1", "BBRI.JK", 11, 120, "IDR", 0, db)
    with pytest.raises(ValueError, match="base currency"):
        post_cash_in_lieu("CIL-TEST", "CIL-2", "BBRI.JK", 0.5, 120, "USD", 0, db)
    with pytest.raises(ValueError, match="harus positif"):
        post_cash_in_lieu("CIL-TEST", "CIL-3", "BBRI.JK", 0, 120, "IDR", 0, db)

from __future__ import annotations

import pytest

from streamlit_app.portfolio_ledger import account_snapshot, create_account
from streamlit_app.rights_subscription import apply_rights_subscription
from streamlit_app.merger_conversion import apply_merger_conversion


def seeded(tmp_path):
    db = tmp_path / "ledger.sqlite3"
    create_account("MERGER-TEST", "Merger Test", 100000, "IDR", db)
    apply_rights_subscription("MERGER-TEST", "SEED-1", "OLD.JK", 10, 100, "IDR", 0, db)
    return db


def test_stock_cash_merger_preserves_basis_and_realizes_cash_component(tmp_path):
    db = seeded(tmp_path)
    before = account_snapshot("MERGER-TEST", db)
    result = apply_merger_conversion("MERGER-TEST", "M-1", "OLD.JK", "NEW.JK", 2, 70, 30, "IDR", 5, db)
    after = account_snapshot("MERGER-TEST", db)
    positions = {p["symbol"]: p for p in after["positions"]}
    assert "OLD.JK" not in positions
    assert positions["NEW.JK"]["quantity"] == pytest.approx(20)
    assert positions["NEW.JK"]["average_cost"] == pytest.approx(35)
    assert after["cash"] == pytest.approx(before["cash"] + 295)
    assert result["stock_basis"] == pytest.approx(700)
    assert result["cash_basis"] == pytest.approx(300)
    assert result["realized_pnl"] == pytest.approx(-5)


def test_pure_stock_conversion_and_existing_target_holding(tmp_path):
    db = seeded(tmp_path)
    apply_rights_subscription("MERGER-TEST", "SEED-2", "NEW.JK", 5, 20, "IDR", 0, db)
    result = apply_merger_conversion("MERGER-TEST", "M-2", "OLD.JK", "NEW.JK", 1, 100, 0, "IDR", 0, db)
    snap = account_snapshot("MERGER-TEST", db)
    target = next(p for p in snap["positions"] if p["symbol"] == "NEW.JK")
    assert target["quantity"] == pytest.approx(15)
    assert target["average_cost"] == pytest.approx((100 + 1000) / 15)
    assert result["realized_pnl"] == pytest.approx(0)


def test_duplicate_is_idempotent_and_conflicting_terms_rejected(tmp_path):
    db = seeded(tmp_path)
    args = ("MERGER-TEST", "M-3", "OLD.JK", "NEW.JK", 1, 100, 0, "IDR", 0, db)
    assert apply_merger_conversion(*args)["status"] == "posted"
    assert apply_merger_conversion(*args)["status"] == "duplicate"
    with pytest.raises(ValueError, match="detail berbeda"):
        apply_merger_conversion("MERGER-TEST", "M-3", "OLD.JK", "NEW.JK", 2, 100, 0, "IDR", 0, db)


def test_invalid_terms_missing_position_and_currency_rejected(tmp_path):
    db = seeded(tmp_path)
    with pytest.raises(ValueError, match="berbeda dari base currency"):
        apply_merger_conversion("MERGER-TEST", "M-4", "OLD.JK", "NEW.JK", 1, 100, 0, "USD", 0, db)
    with pytest.raises(ValueError, match="harus berbeda"):
        apply_merger_conversion("MERGER-TEST", "M-5", "OLD.JK", "OLD.JK", 1, 100, 0, "IDR", 0, db)
    with pytest.raises(ValueError, match="tidak tersedia"):
        apply_merger_conversion("MERGER-TEST", "M-6", "MISSING", "NEW.JK", 1, 100, 0, "IDR", 0, db)

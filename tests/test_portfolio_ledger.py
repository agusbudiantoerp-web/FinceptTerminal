import pytest

from streamlit_app.portfolio_ledger import (
    account_snapshot, create_account, post_fill,
)


def order(order_id, side, symbol="BBCA.JK", filled=10):
    return {"Order ID": order_id, "Side": side, "Symbol": symbol,
            "Filled Quantity": filled}


def event(qty=10, price=100):
    return {"Fill Quantity": qty, "Fill Price": price}


def test_buy_sell_average_cost_realized_and_cash(tmp_path):
    db = tmp_path / "portfolio.sqlite3"
    create_account("A1", "IDX Account", 10000, path=db)
    post_fill("A1", order("O1", "BUY"), event(10, 100), path=db)
    post_fill("A1", order("O2", "BUY"), event(10, 120), path=db)
    snap = account_snapshot("A1", db)
    assert snap["cash"] == 7800
    assert snap["positions"][0]["quantity"] == 20
    assert snap["positions"][0]["average_cost"] == 110
    post_fill("A1", order("O3", "SELL", filled=5), event(5, 130), path=db)
    snap = account_snapshot("A1", db)
    assert snap["cash"] == 8450
    assert snap["positions"][0]["quantity"] == 15
    assert snap["positions"][0]["realized_pnl"] == 100
    assert snap["realized_pnl"] == 100


def test_prevent_oversell_and_overspend(tmp_path):
    db = tmp_path / "portfolio.sqlite3"
    create_account("A1", "Test", 500, path=db)
    with pytest.raises(ValueError, match="cash tersedia"):
        post_fill("A1", order("O1", "BUY"), event(10, 100), path=db)
    post_fill("A1", order("O2", "BUY"), event(4, 100), path=db)
    with pytest.raises(ValueError, match="SELL ditolak"):
        post_fill("A1", order("O3", "SELL", filled=5), event(5, 100), path=db)


def test_fill_idempotency_and_fee_accounting(tmp_path):
    db = tmp_path / "portfolio.sqlite3"
    create_account("A1", "Test", 1000, path=db)
    first = post_fill("A1", order("O1", "BUY"), event(2, 100), fees=5, path=db)
    second = post_fill("A1", order("O1", "BUY"), event(2, 100), fees=5, path=db)
    assert first["status"] == "posted"
    assert second["status"] == "duplicate"
    snap = account_snapshot("A1", db)
    assert snap["cash"] == 795
    assert snap["positions"][0]["average_cost"] == 102.5
    assert len(snap["transactions"]) == 1


def test_cash_adjustment_is_idempotent_and_does_not_create_position(tmp_path):
    from streamlit_app.portfolio_ledger import post_cash_adjustment
    db = tmp_path / "portfolio.sqlite3"
    create_account("A1", "Test", 500, path=db)
    first = post_cash_adjustment("A1", "DIVIDEND:1", 25, "IDR", "Dividend BBCA", path=db, transaction_type="DIVIDEND")
    second = post_cash_adjustment("A1", "DIVIDEND:1", 25, "IDR", "Dividend BBCA", path=db, transaction_type="DIVIDEND")
    assert first["status"] == "posted"
    assert second["status"] == "duplicate"
    snap = account_snapshot("A1", db)
    assert snap["cash"] == 525
    assert snap["positions"] == []
    assert snap["transactions"][0]["side"] == "DIVIDEND"



def test_positive_and_negative_external_adjustments_keep_same_explicit_type(tmp_path):
    from streamlit_app.portfolio_ledger import post_cash_adjustment
    db = tmp_path / "portfolio.sqlite3"
    create_account("A1", "Test", 500, path=db)
    post_cash_adjustment("A1", "DEPOSIT:1", 100, "IDR", "Investor contribution", path=db)
    post_cash_adjustment("A1", "WITHDRAWAL:1", -50, "IDR", "Investor withdrawal", path=db)
    snap = account_snapshot("A1", db)
    by_ref = {row["order_id"]: row for row in snap["transactions"]}
    assert by_ref["DEPOSIT:1"]["side"] == "CASH_ADJUSTMENT"
    assert by_ref["WITHDRAWAL:1"]["side"] == "CASH_ADJUSTMENT"
    assert snap["cash"] == 550


def test_custom_execution_reconciliation_idempotency_key(tmp_path):
    db = tmp_path / "portfolio.sqlite3"
    create_account("A1", "Test", 1000, path=db)
    first = post_fill("A1", order("O1", "BUY"), event(2, 100), path=db,
                      idempotency_key="EMS:O1:REPORT-ABC")
    duplicate = post_fill("A1", order("O1", "BUY"), event(2, 100), path=db,
                          idempotency_key="EMS:O1:REPORT-ABC")
    assert first["status"] == "posted"
    assert duplicate["status"] == "duplicate"
    snap = account_snapshot("A1", db)
    assert snap["cash"] == 800
    assert len(snap["transactions"]) == 1

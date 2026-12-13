import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))

import pandas as pd
import pytest
from dividend_income import add_event, import_events, list_events, validate_event, audit_dividend_ledger_reconciliation


def event(**overrides):
    row = dict(account_id="PAPER-01", symbol="bbca.jk", ex_date="2026-04-01",
        pay_date="2026-04-20", currency="IDR", gross_amount=100000,
        withholding=10000, net_amount=90000, status="EXPECTED", notes="")
    row.update(overrides)
    return row


def test_add_and_list_event(tmp_path):
    add_event(event(), tmp_path / "d.sqlite")
    frame = list_events("PAPER-01", tmp_path / "d.sqlite")
    assert len(frame) == 1
    assert frame.iloc[0]["symbol"] == "BBCA.JK"
    assert frame.iloc[0]["net_amount"] == 90000


def test_reject_invalid_net_and_dates():
    with pytest.raises(ValueError, match="Net amount"):
        validate_event(event(net_amount=80000))
    with pytest.raises(ValueError, match="Pay date"):
        validate_event(event(pay_date="2026-03-31"))


def test_reject_withholding_above_gross():
    with pytest.raises(ValueError, match="Gross/withholding"):
        validate_event(event(withholding=110000, net_amount=0))


def test_import_reports_duplicate_and_bad_rows(tmp_path):
    path = tmp_path / "d.sqlite"
    frame = pd.DataFrame([event(), event(), event(symbol="", net_amount=90000)])
    added, errors = import_events(frame, path)
    assert added == 1
    assert len(errors) == 2
    assert len(list_events(path=path)) == 1


def test_import_rejects_rows_for_other_selected_account(tmp_path):
    frame = pd.DataFrame([event(account_id="PAPER-OTHER")])
    added, errors = import_events(frame, tmp_path / "d.sqlite", expected_account_id="PAPER-01")
    assert added == 0
    assert len(errors) == 1
    assert "akun terpilih" in errors[0]
    assert list_events(path=tmp_path / "d.sqlite").empty


def test_currency_and_status_validation():
    with pytest.raises(ValueError, match="Currency"):
        validate_event(event(currency="XYZ"))
    with pytest.raises(ValueError, match="Status"):
        validate_event(event(status="PENDING"))


def test_update_event_status(tmp_path):
    path = tmp_path / "d.sqlite"
    event_id = add_event(event(), path)
    from dividend_income import update_status
    update_status(event_id, "RECEIVED", path)
    assert list_events("PAPER-01", path).iloc[0]["status"] == "RECEIVED"
    with pytest.raises(ValueError, match="Status"):
        update_status(event_id, "PAID", path)


def test_received_dividend_posts_cash_once_and_is_idempotent(tmp_path):
    from portfolio_ledger import account_snapshot, create_account
    from dividend_income import update_status, post_received_dividend
    dividend_db = tmp_path / "dividends.sqlite3"
    portfolio_db = tmp_path / "portfolio.sqlite3"
    create_account("PAPER-01", "Test", 1000, currency="IDR", path=portfolio_db)
    event_id = add_event(event(), dividend_db)
    with pytest.raises(ValueError, match="RECEIVED"):
        post_received_dividend(event_id, dividend_db, portfolio_db)
    update_status(event_id, "RECEIVED", dividend_db)
    first = post_received_dividend(event_id, dividend_db, portfolio_db)
    second = post_received_dividend(event_id, dividend_db, portfolio_db)
    assert first["status"] == "posted"
    assert second["status"] == "duplicate"
    snap = account_snapshot("PAPER-01", portfolio_db)
    assert snap["cash"] == 91000
    assert len(snap["transactions"]) == 1
    assert snap["transactions"][0]["side"] == "DIVIDEND"


def test_received_dividend_currency_must_match_account(tmp_path):
    from portfolio_ledger import create_account
    from dividend_income import update_status, post_received_dividend
    dividend_db = tmp_path / "dividends.sqlite3"
    portfolio_db = tmp_path / "portfolio.sqlite3"
    create_account("PAPER-01", "Test", 1000, currency="USD", path=portfolio_db)
    event_id = add_event(event(), dividend_db)
    update_status(event_id, "RECEIVED", dividend_db)
    with pytest.raises(ValueError, match="berbeda"):
        post_received_dividend(event_id, dividend_db, portfolio_db)


def test_dividend_posting_reconciliation_reports_received_and_missing(tmp_path):
    from portfolio_ledger import account_snapshot, create_account
    from dividend_income import update_status, post_received_dividend
    dividend_db, portfolio_db = tmp_path / "dividends.sqlite3", tmp_path / "portfolio.sqlite3"
    create_account("PAPER-01", "Test", 1000, currency="IDR", path=portfolio_db)
    received_id = add_event(event(), dividend_db)
    missing_id = add_event(event(symbol="TLKM.JK", gross_amount=50000, withholding=5000, net_amount=45000), dividend_db)
    update_status(received_id, "RECEIVED", dividend_db)
    update_status(missing_id, "RECEIVED", dividend_db)
    post_received_dividend(received_id, dividend_db, portfolio_db)
    audit = audit_dividend_ledger_reconciliation(list_events("PAPER-01", dividend_db), account_snapshot("PAPER-01", portfolio_db))
    result = dict(zip(audit["Event ID"], audit["Reconciliation"]))
    assert result[received_id] == "POSTED_MATCH"
    assert result[missing_id] == "MISSING_POSTING"


def test_dividend_reconciliation_detects_amount_and_lifecycle_mismatch(tmp_path):
    from portfolio_ledger import account_snapshot, create_account, post_cash_adjustment
    from dividend_income import update_status
    dividend_db, portfolio_db = tmp_path / "dividends.sqlite3", tmp_path / "portfolio.sqlite3"
    create_account("PAPER-01", "Test", 1000, currency="IDR", path=portfolio_db)
    expected_id = add_event(event(), dividend_db)
    cancelled_id = add_event(event(symbol="TLKM.JK"), dividend_db)
    update_status(cancelled_id, "CANCELLED", dividend_db)
    post_cash_adjustment("PAPER-01", f"DIVIDEND:{expected_id}", 90000, "IDR", "Unexpected expected event", path=portfolio_db, transaction_type="DIVIDEND")
    post_cash_adjustment("PAPER-01", f"DIVIDEND:{cancelled_id}", 90000, "IDR", "Cancelled event posted", path=portfolio_db, transaction_type="DIVIDEND")
    audit = audit_dividend_ledger_reconciliation(list_events("PAPER-01", dividend_db), account_snapshot("PAPER-01", portfolio_db))
    result = dict(zip(audit["Event ID"], audit["Reconciliation"]))
    assert result[expected_id] == "UNEXPECTED_POSTING"
    assert result[cancelled_id] == "CANCELLED_BUT_POSTED"


def test_dividend_reconciliation_rejects_invalid_snapshot_and_ignores_other_accounts():
    with pytest.raises(ValueError, match="snapshot"):
        audit_dividend_ledger_reconciliation(pd.DataFrame(), {})
    frame = pd.DataFrame([{"event_id": 1, "account_id": "OTHER", "symbol": "ABC", "currency": "IDR", "net_amount": 10, "status": "RECEIVED"}])
    snap = {"account": {"account_id": "PAPER-01", "currency": "IDR"}, "transactions": []}
    assert audit_dividend_ledger_reconciliation(frame, snap).empty

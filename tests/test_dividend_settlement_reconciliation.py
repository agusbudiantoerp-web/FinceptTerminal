import pytest

from streamlit_app.portfolio_ledger import create_account, account_snapshot
from streamlit_app.dividend_income import add_event, update_status, post_received_dividend
from streamlit_app.dividend_settlement_reconciliation import reconcile_dividend_settlements


def event(account="DIV-TEST", symbol="BBCA.JK", gross=1000, withholding=100, status="EXPECTED"):
    return {
        "account_id": account, "symbol": symbol, "ex_date": "2026-01-01",
        "pay_date": "2026-01-20", "currency": "IDR", "gross_amount": gross,
        "withholding": withholding, "net_amount": gross - withholding,
        "status": status, "notes": "Issuer statement",
    }


def test_received_dividend_matches_portfolio_cash_posting(tmp_path):
    dividend_db = tmp_path / "dividends.sqlite3"
    portfolio_db = tmp_path / "portfolio.sqlite3"
    create_account("DIV-TEST", "Dividend Test", 100000, "IDR", portfolio_db)
    event_id = add_event(event(status="RECEIVED"), dividend_db)
    post_received_dividend(event_id, dividend_db, portfolio_db)
    result = reconcile_dividend_settlements("DIV-TEST", dividend_db, portfolio_db)
    assert result.iloc[0]["Reconciliation"] == "MATCHED"
    assert result.iloc[0]["Ledger Cash"] == pytest.approx(900)
    assert account_snapshot("DIV-TEST", portfolio_db)["cash"] == pytest.approx(100900)


def test_received_but_unposted_is_reported_without_cash_mutation(tmp_path):
    dividend_db = tmp_path / "dividends.sqlite3"
    portfolio_db = tmp_path / "portfolio.sqlite3"
    create_account("DIV-TEST", "Dividend Test", 100000, "IDR", portfolio_db)
    add_event(event(status="RECEIVED"), dividend_db)
    before = account_snapshot("DIV-TEST", portfolio_db)["cash"]
    result = reconcile_dividend_settlements("DIV-TEST", dividend_db, portfolio_db)
    assert result.iloc[0]["Reconciliation"] == "RECEIVED_NOT_POSTED"
    assert account_snapshot("DIV-TEST", portfolio_db)["cash"] == before


def test_expected_cancelled_and_multiple_events_are_separated(tmp_path):
    dividend_db = tmp_path / "dividends.sqlite3"
    portfolio_db = tmp_path / "portfolio.sqlite3"
    create_account("DIV-TEST", "Dividend Test", 100000, "IDR", portfolio_db)
    add_event(event(status="EXPECTED"), dividend_db)
    add_event(event(symbol="TLKM.JK", status="CANCELLED"), dividend_db)
    result = reconcile_dividend_settlements("DIV-TEST", dividend_db, portfolio_db)
    assert set(result["Reconciliation"]) == {"EXPECTED_NOT_DUE", "CANCELLED"}


def test_currency_mismatch_and_missing_account_rejected(tmp_path):
    dividend_db = tmp_path / "dividends.sqlite3"
    portfolio_db = tmp_path / "portfolio.sqlite3"
    create_account("DIV-TEST", "Dividend Test", 100000, "IDR", portfolio_db)
    add_event({**event(status="RECEIVED"), "currency": "USD"}, dividend_db)
    with pytest.raises(ValueError, match="tidak ditemukan"):
        reconcile_dividend_settlements("MISSING", dividend_db, portfolio_db)
    result = reconcile_dividend_settlements("DIV-TEST", dividend_db, portfolio_db)
    assert result.iloc[0]["Reconciliation"] == "ACCOUNT_CURRENCY_MISMATCH"

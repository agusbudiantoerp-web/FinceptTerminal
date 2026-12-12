import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))

import pandas as pd
import pytest
from dividend_income import add_event, import_events, list_events, validate_event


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


def test_import_rejects_rows_for_other_selected_account(tmp_path):\n    frame = pd.DataFrame([event(account_id=\"PAPER-OTHER\")])\n    added, errors = import_events(frame, tmp_path / \"d.sqlite\", expected_account_id=\"PAPER-01\")\n    assert added == 0\n    assert len(errors) == 1\n    assert \"akun terpilih\" in errors[0]\n    assert list_events(path=tmp_path / \"d.sqlite\").empty\n\n\ndef test_currency_and_status_validation():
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

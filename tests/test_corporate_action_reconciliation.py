import pandas as pd
import pytest

from streamlit_app.corporate_action_reconciliation import reconcile_corporate_actions


def test_matches_merger_cash_and_stock_legs():
    register = pd.DataFrame([
        {"Reference":"EV-1","Symbol":"OLD.JK","Expected Quantity Delta":-10,"Expected Cash Delta":100},
        {"Reference":"EV-1","Symbol":"NEW.JK","Expected Quantity Delta":20,"Expected Cash Delta":0},
    ])
    tx = pd.DataFrame([
        {"order_id":"EV-1","symbol":"OLD.JK","side":"MERGER_OUT","quantity":10,"cash_delta":100},
        {"order_id":"EV-1","symbol":"NEW.JK","side":"MERGER_IN","quantity":20,"cash_delta":0},
    ])
    result = reconcile_corporate_actions(register, tx)
    assert set(result["Status"]) == {"MATCHED"}


def test_detects_missing_unregistered_and_mismatch():
    register = pd.DataFrame([
        {"Reference":"EV-2","Symbol":"MISS.JK","Expected Quantity Delta":5,"Expected Cash Delta":0},
        {"Reference":"EV-3","Symbol":"ERR.JK","Expected Quantity Delta":10,"Expected Cash Delta":0},
    ])
    tx = pd.DataFrame([
        {"order_id":"EV-3","symbol":"ERR.JK","side":"BUY","quantity":8,"cash_delta":-80},
        {"order_id":"EV-X","symbol":"EXTRA.JK","side":"SPLIT","quantity":0,"cash_delta":0},
    ])
    result = reconcile_corporate_actions(register, tx).set_index("Reference")
    assert result.loc["EV-2","Status"] == "MISSING_LEDGER_EVENT"
    assert result.loc["EV-3","Status"] == "QUANTITY_OR_CASH_MISMATCH"
    assert result.loc["EV-X","Status"] == "UNREGISTERED_LEDGER_EVENT"


def test_invalid_register_rejected():
    bad = pd.DataFrame([{"Reference":"","Symbol":"ABC","Expected Quantity Delta":"x","Expected Cash Delta":0}])
    with pytest.raises(ValueError):
        reconcile_corporate_actions(bad, pd.DataFrame(columns=[
            "order_id","symbol","side","quantity","cash_delta"
        ]))


def test_duplicate_register_key_rejected():
    register = pd.DataFrame([
        {"Reference":"EV","Symbol":"ABC","Expected Quantity Delta":1,"Expected Cash Delta":0},
        {"Reference":"EV","Symbol":"ABC","Expected Quantity Delta":1,"Expected Cash Delta":0},
    ])
    with pytest.raises(ValueError, match="kombinasi"):
        reconcile_corporate_actions(register, pd.DataFrame(columns=[
            "order_id","symbol","side","quantity","cash_delta"
        ]))

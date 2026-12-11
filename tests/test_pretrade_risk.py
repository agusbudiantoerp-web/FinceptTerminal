import pandas as pd
import pytest

from streamlit_app.pretrade_risk import evaluate_pretrade, validate_orders


def holdings():
    return pd.DataFrame([
        {"Symbol": "AAA", "Quantity": 10, "Market Price": 100},
        {"Symbol": "BBB", "Quantity": 20, "Market Price": 50},
    ])


def orders(rows):
    return pd.DataFrame(rows)


def evaluate(order_rows, **overrides):
    limits = dict(cash_available=10000, max_order_notional=5000,
                  max_gross_exposure=20000, max_symbol_concentration_pct=70,
                  max_adv_participation_pct=20)
    limits.update(overrides)
    return evaluate_pretrade(holdings(), orders(order_rows), **limits)


def test_approved_buy_reserves_cash_and_exposure():
    result, summary = evaluate([{"Symbol":"AAA","Side":"BUY","Quantity":5,"Reference Price":100,"ADV":1000}])
    assert result.iloc[0]["Decision"] == "APPROVE"
    assert summary["Approved"] == 1
    assert summary["Ending Cash Available"] == 9500


def test_restricted_symbol_rejected():
    result, _ = evaluate([{"Symbol":"XYZ","Side":"BUY","Quantity":1,"Reference Price":10}],
                         restricted_symbols=["xyz"])
    assert result.iloc[0]["Decision"] == "REJECT"
    assert "RESTRICTED_SYMBOL" in result.iloc[0]["Reasons"]


def test_notional_and_cash_limits_reject():
    result, _ = evaluate([{"Symbol":"AAA","Side":"BUY","Quantity":100,"Reference Price":100}],
                         cash_available=1000, max_order_notional=500)
    assert "ORDER_NOTIONAL_LIMIT" in result.iloc[0]["Reasons"]
    assert "INSUFFICIENT_CASH" in result.iloc[0]["Reasons"]


def test_sell_cannot_exceed_position():
    result, _ = evaluate([{"Symbol":"AAA","Side":"SELL","Quantity":11,"Reference Price":100}])
    assert "INSUFFICIENT_POSITION" in result.iloc[0]["Reasons"]


def test_adv_participation_limit():
    result, _ = evaluate([{"Symbol":"AAA","Side":"BUY","Quantity":30,"Reference Price":10,"ADV":100}])
    assert "ADV_PARTICIPATION_LIMIT" in result.iloc[0]["Reasons"]


def test_missing_adv_is_warning_not_silent_approval():
    result, summary = evaluate([{"Symbol":"AAA","Side":"BUY","Quantity":1,"Reference Price":10}])
    assert result.iloc[0]["Decision"] == "WARNING"
    assert summary["Warnings"] == 1


def test_allowlist_enforced():
    result, _ = evaluate([{"Symbol":"AAA","Side":"BUY","Quantity":1,"Reference Price":10}],
                         allowed_symbols=["BBB"])
    assert "NOT_ON_ALLOWLIST" in result.iloc[0]["Reasons"]


def test_sequential_cash_reservation_blocks_second_buy():
    result, summary = evaluate([
        {"Symbol":"AAA","Side":"BUY","Quantity":60,"Reference Price":100,"ADV":1000},
        {"Symbol":"BBB","Side":"BUY","Quantity":60,"Reference Price":100,"ADV":1000},
    ], cash_available=7000, max_order_notional=10000, max_gross_exposure=50000,
       max_symbol_concentration_pct=100)
    assert result.iloc[0]["Decision"] == "APPROVE"
    assert result.iloc[1]["Decision"] == "REJECT"
    assert summary["Rejected"] == 1


def test_invalid_side_rejected():
    with pytest.raises(ValueError):
        validate_orders(pd.DataFrame([{"Symbol":"AAA","Side":"HOLD","Quantity":1,"Reference Price":10}]))


def test_zero_order_quantity_rejected():
    with pytest.raises(ValueError):
        validate_orders(pd.DataFrame([{"Symbol":"AAA","Side":"BUY","Quantity":0,"Reference Price":10}]))


def test_approved_sell_releases_cash_for_later_buy():
    result, summary = evaluate([
        {"Symbol":"AAA","Side":"SELL","Quantity":5,"Reference Price":120},
        {"Symbol":"BBB","Side":"BUY","Quantity":5,"Reference Price":100},
    ], cash_available=0, max_order_notional=5000, max_gross_exposure=20000)
    assert result.iloc[0]["Decision"] == "WARNING"  # missing ADV remains an explicit warning
    assert result.iloc[1]["Decision"] == "REJECT"   # unapproved sale does not release cash
    assert summary["Ending Cash Available"] == 0


def test_approved_sell_uses_portfolio_mark_for_exposure_and_releases_proceeds():
    result, summary = evaluate([
        {"Symbol":"AAA","Side":"SELL","Quantity":5,"Reference Price":120,"ADV":1000},
    ], cash_available=0, max_order_notional=5000, max_gross_exposure=20000)
    assert result.iloc[0]["Decision"] == "APPROVE"
    assert result.iloc[0]["Projected Gross Exposure"] == 1500
    assert summary["Ending Cash Available"] == 600


def test_infinite_holding_values_are_rejected():
    bad = pd.DataFrame([{"Symbol":"AAA","Quantity":float("inf"),"Market Price":100}])
    with pytest.raises(ValueError):
        evaluate_pretrade(bad, orders([{"Symbol":"AAA","Side":"BUY","Quantity":1,"Reference Price":10}]),
                          cash_available=1000, max_order_notional=1000,
                          max_gross_exposure=10000, max_symbol_concentration_pct=100)


def test_sequential_sell_proceeds_fund_next_buy():
    result, summary = evaluate([
        {"Symbol":"AAA","Side":"SELL","Quantity":5,"Reference Price":100,"ADV":1000},
        {"Symbol":"BBB","Side":"BUY","Quantity":5,"Reference Price":100,"ADV":1000},
    ], cash_available=0, max_order_notional=5000, max_gross_exposure=20000,
       max_symbol_concentration_pct=100)
    assert list(result["Decision"]) == ["APPROVE", "APPROVE"]
    assert summary["Ending Cash Available"] == 0

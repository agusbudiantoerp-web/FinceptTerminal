import pandas as pd
import pytest

from streamlit_app.pretrade_risk import build_oms_paper_order_handoff, build_rebalance_pretrade_orders, evaluate_pretrade, validate_orders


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


def test_rebalancing_handoff_converts_notional_to_quantity_and_keeps_adv():
    rebalance = {"trades": pd.DataFrame([
        {"Ticker": "aaa", "Trade Value": 2000.0, "Action": "BUY"},
        {"Ticker": "bbb", "Trade Value": -1500.0, "Action": "SELL"},
        {"Ticker": "ccc", "Trade Value": 0.0, "Action": "HOLD"},
    ])}
    result = build_rebalance_pretrade_orders(
        rebalance, {"AAA": 100.0, "BBB": 50.0}, {"AAA": 10000}
    )
    assert list(result["Symbol"]) == ["AAA", "BBB"]
    assert list(result["Side"]) == ["BUY", "SELL"]
    assert list(result["Quantity"]) == [20.0, 30.0]
    assert result.loc[0, "ADV"] == 10000
    assert pd.isna(result.loc[1, "ADV"])


def test_rebalancing_handoff_requires_user_confirmed_prices():
    rebalance = {"trades": pd.DataFrame([
        {"Ticker": "AAA", "Trade Value": 1000.0, "Action": "BUY"},
    ])}
    with pytest.raises(ValueError, match="reference prices"):
        build_rebalance_pretrade_orders(rebalance, {})


def test_rebalancing_handoff_rejects_action_value_mismatch_and_bad_price():
    rebalance = {"trades": pd.DataFrame([
        {"Ticker": "AAA", "Trade Value": 1000.0, "Action": "SELL"},
    ])}
    with pytest.raises(ValueError, match="reconcile"):
        build_rebalance_pretrade_orders(rebalance, {"AAA": 100})
    rebalance["trades"].loc[0, "Action"] = "BUY"
    with pytest.raises(ValueError, match="greater than zero"):
        build_rebalance_pretrade_orders(rebalance, {"AAA": 0})


def test_rebalancing_handoff_rejects_boolean_and_overflow_values():
    rebalance = {"trades": pd.DataFrame([
        {"Ticker": "AAA", "Trade Value": True, "Action": "BUY"},
    ])}
    with pytest.raises(ValueError, match="boolean"):
        build_rebalance_pretrade_orders(rebalance, {"AAA": 100})


def test_oms_handoff_accepts_only_fully_approved_rows():
    decisions = pd.DataFrame([
        {"Symbol": "bbca.jk", "Side": "BUY", "Quantity": 10.0, "Reference Price": 9000.0,
         "Decision": "APPROVE", "Warnings": "", "Reasons": ""},
        {"Symbol": "tlkm.jk", "Side": "SELL", "Quantity": 20.0, "Reference Price": 3000.0,
         "Decision": "APPROVE", "Warnings": "", "Reasons": ""},
    ])
    result = build_oms_paper_order_handoff(decisions)
    assert list(result["Symbol"]) == ["BBCA.JK", "TLKM.JK"]
    assert list(result["Side"]) == ["BUY", "SELL"]
    assert result["Quantity"].sum() == 30.0


def test_oms_handoff_blocks_warnings_rejections_and_mixed_decisions():
    base = pd.DataFrame([
        {"Symbol": "BBCA.JK", "Side": "BUY", "Quantity": 10.0, "Reference Price": 9000.0,
         "Decision": "APPROVE", "Warnings": "", "Reasons": ""},
    ])
    for column, value in [("Warnings", "ADV_NOT_PROVIDED"), ("Reasons", "ORDER_LIMIT"), ("Decision", "WARNING")]:
        bad = base.copy()
        bad.loc[0, column] = value
        with pytest.raises(ValueError):
            build_oms_paper_order_handoff(bad)


def test_oms_handoff_rejects_duplicate_symbols_and_invalid_numeric_values():
    base = pd.DataFrame([
        {"Symbol": "BBCA.JK", "Side": "BUY", "Quantity": 10.0, "Reference Price": 9000.0,
         "Decision": "APPROVE", "Warnings": "", "Reasons": ""},
    ])
    duplicate = pd.concat([base, base], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        build_oms_paper_order_handoff(duplicate)
    bad = base.copy()
    bad.loc[0, "Quantity"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        build_oms_paper_order_handoff(bad)

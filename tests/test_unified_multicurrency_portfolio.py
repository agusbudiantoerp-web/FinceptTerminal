import pandas as pd
import pytest

from unified_multicurrency_portfolio import (build_unified_multicurrency_view, summarize_portfolio_ledger_activity, build_institutional_nav_bridge)


def sample(oms_cash=1000.0, fx_base=1000.0):
    oms = {"account":{"currency":"IDR"}, "cash":oms_cash, "positions":[]}
    fx = {"account":{"base_currency":"IDR"}, "balances":[
        {"currency":"IDR","quantity":fx_base,"base_cost":fx_base,"average_cost_to_base":1.0},
        {"currency":"USD","quantity":10.0,"base_cost":145000.0,"average_cost_to_base":14500.0}
    ]}
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000.0,"Valuation Date":"2026-12-12"}
    ])
    return oms, fx, rates



def test_ledger_activity_separates_external_flows_dividends_and_trades():
    oms = {"transactions": [
        {"side":"CASH_ADJUSTMENT","cash_delta":1000.0},
        {"side":"CASH_ADJUSTMENT","cash_delta":-250.0},
        {"side":"DIVIDEND","cash_delta":75.0},
        {"side":"BUY","cash_delta":-500.0},
        {"side":"SELL","cash_delta":300.0},
        {"side":"UNKNOWN","cash_delta":5.0},
    ]}
    result = summarize_portfolio_ledger_activity(oms)
    assert result["external_contributions"] == 1000.0
    assert result["external_withdrawals"] == 250.0
    assert result["net_external_flow"] == 750.0
    assert result["dividend_income"] == 75.0
    assert result["buy_cash_outflow"] == 500.0
    assert result["sell_cash_inflow"] == 300.0
    assert result["unclassified_cash"] == 5.0


def test_ledger_activity_rejects_invalid_or_nonfinite_transactions():
    with pytest.raises(ValueError, match="must be a list"):
        summarize_portfolio_ledger_activity({"transactions": None})
    with pytest.raises(ValueError, match="must be finite"):
        summarize_portfolio_ledger_activity({"transactions":[{"side":"DIVIDEND","cash_delta":float("inf")}]})

def test_cash_reconciliation_and_multicurrency_valuation():
    oms, fx, rates = sample()
    result = build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())
    assert result["cash_reconciliation"] == "MATCHED"
    assert result["fx_cash_market_value"] == pytest.approx(151000.0)
    assert result["fx_cash_unrealized"] == pytest.approx(5000.0)


def test_cash_mismatch_is_flagged_not_silently_merged():
    oms, fx, rates = sample(oms_cash=1200.0, fx_base=1000.0)
    result = build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())
    assert result["cash_reconciliation"] == "CASH_MISMATCH"
    assert result["cash_difference"] == pytest.approx(200.0)


def test_missing_fx_rate_and_non_unit_base_rate_rejected():
    oms, fx, rates = sample()
    with pytest.raises(ValueError, match="belum tersedia"):
        build_unified_multicurrency_view(oms, fx, rates[rates["Currency"] != "USD"], pd.Timestamp("2026-12-12").date())
    rates.loc[rates["Currency"] == "IDR", "Rate to Base"] = 2.0
    with pytest.raises(ValueError, match="harus 1.0"):
        build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())


def test_future_and_invalid_fx_marks_rejected():
    oms, fx, rates = sample()
    rates.loc[rates["Currency"] == "USD", "Valuation Date"] = "2026-12-13"
    with pytest.raises(ValueError, match="setelah tanggal valuasi"):
        build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())


def test_rejects_boolean_age_tolerance_and_nonfinite_fx_rate():
    oms, fx, rates = sample()
    with pytest.raises(ValueError, match="whole number"):
        build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date(), max_age_days=True)
    with pytest.raises(ValueError, match="tolerance"):
        build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date(), tolerance=float("inf"))
    rates.loc[rates["Currency"] == "USD", "Rate to Base"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())


def test_rejects_nonfinite_balance_and_valuation_overflow():
    oms, fx, rates = sample()
    fx["balances"][1]["quantity"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())
    oms, fx, rates = sample()
    fx["balances"][1]["quantity"] = 1e308
    rates.loc[rates["Currency"] == "USD", "Rate to Base"] = 1e308
    with pytest.raises(ValueError, match="overflowed"):
        build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())



def test_institutional_nav_uses_one_explicit_cash_source_without_double_counting():
    oms, fx, rates = sample()
    result = build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())
    nav = build_institutional_nav_bridge(
        "FX_CASH_LEDGER", result["oms_cash"], result["fx_cash_market_value"],
        250000.0, "IDR", result["cash_reconciliation"], result["fx_base_cash"],
    )
    assert nav["selected_cash"] == pytest.approx(151000.0)
    assert nav["omitted_alternative_cash"] == pytest.approx(1000.0)
    assert nav["nav"] == pytest.approx(401000.0)
    assert nav["double_counting_prevented"] is True
    assert nav["nav_control_status"] == "CONTROLLED"
    assert nav["cash_reconciliation_difference"] == pytest.approx(0.0)
    assert nav["components"].iloc[-1]["NAV Weight (%)"] == pytest.approx(100.0)


def test_institutional_nav_can_select_oms_cash_and_reject_invalid_inputs():
    nav = build_institutional_nav_bridge("OMS_LEDGER", 1000.0, 151000.0, 250000.0, "IDR")
    assert nav["nav"] == pytest.approx(251000.0)
    assert nav["omitted_alternative_cash"] == pytest.approx(151000.0)
    with pytest.raises(ValueError, match="Cash source"):
        build_institutional_nav_bridge("BOTH", 1000.0, 151000.0, 250000.0, "IDR")
    with pytest.raises(ValueError, match="finite"):
        build_institutional_nav_bridge("OMS_LEDGER", float("inf"), 151000.0, 250000.0, "IDR")
    with pytest.raises(ValueError, match="cannot be negative"):
        build_institutional_nav_bridge("OMS_LEDGER", 1000.0, 151000.0, -1.0, "IDR")


def test_institutional_nav_requires_review_when_cash_ledgers_do_not_match():
    nav = build_institutional_nav_bridge("OMS_LEDGER", 1200.0, 151000.0, 250000.0, "IDR", "CASH_MISMATCH", 1000.0)
    assert nav["nav_control_status"] == "REVIEW_REQUIRED"
    assert nav["cash_reconciliation_difference"] == pytest.approx(200.0)


def test_institutional_nav_marks_unchecked_reconciliation_for_review():
    nav = build_institutional_nav_bridge("FX_CASH_LEDGER", 1000.0, 1000.0, 250000.0, "IDR")
    assert nav["cash_reconciliation"] == "NOT_CHECKED"
    assert nav["nav_control_status"] == "REVIEW_REQUIRED"


def test_nav_cash_difference_uses_only_base_currency_cash_not_total_fx_cash():
    oms, fx, rates = sample()
    result = build_unified_multicurrency_view(oms, fx, rates, pd.Timestamp("2026-12-12").date())
    nav = build_institutional_nav_bridge(
        "FX_CASH_LEDGER", result["oms_cash"], result["fx_cash_market_value"],
        250000.0, "IDR", result["cash_reconciliation"], result["fx_base_cash"],
    )
    assert result["fx_cash_market_value"] == pytest.approx(151000.0)
    assert result["fx_base_cash"] == pytest.approx(1000.0)
    assert nav["cash_reconciliation_difference"] == pytest.approx(0.0)


def test_nav_cash_difference_is_none_when_fx_base_cash_not_supplied():
    nav = build_institutional_nav_bridge("OMS_LEDGER", 1000.0, 151000.0, 250000.0, "IDR")
    assert nav["cash_reconciliation_difference"] is None


def test_nav_cannot_be_controlled_without_explicit_base_cash_reconciliation_value():
    nav = build_institutional_nav_bridge("OMS_LEDGER", 1000.0, 151000.0, 250000.0, "IDR", "MATCHED")
    assert nav["nav_control_status"] == "REVIEW_REQUIRED"
    assert nav["cash_reconciliation_difference"] is None

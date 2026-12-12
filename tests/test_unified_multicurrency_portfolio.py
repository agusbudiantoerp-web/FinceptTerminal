import pandas as pd
import pytest

from unified_multicurrency_portfolio import build_unified_multicurrency_view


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

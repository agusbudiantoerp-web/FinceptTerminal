from datetime import date

import pandas as pd
import pytest

from institutional_fx_valuation import normalize_fx_rates, build_multicurrency_valuation


def test_fx_requires_base_rate_one():
    frame = pd.DataFrame([{"Currency":"USD","Rate to Base":15000,"Valuation Date":"2026-12-12"}])
    with pytest.raises(ValueError, match="IDR"):
        normalize_fx_rates(frame, "IDR", date(2026,12,12))


def test_fx_rejects_duplicate_and_nonpositive():
    duplicate = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
    ])
    with pytest.raises(ValueError, match="duplikasi|Duplikasi|satu FX rate"):
        normalize_fx_rates(duplicate, "IDR", date(2026,12,12))
    invalid = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":0,"Valuation Date":"2026-12-12"},
    ])
    with pytest.raises(ValueError, match="lebih besar"):
        normalize_fx_rates(invalid, "IDR", date(2026,12,12))


def test_multi_currency_position_valuation():
    account = {"currency":"IDR","cash":1000000}
    positions = [{"symbol":"AAPL","quantity":2,"average_cost":100}]
    marks = pd.DataFrame([{"Symbol":"AAPL","Price":120,"Currency":"USD","Valuation Date":"2026-12-12"}])
    fx = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000,"Valuation Date":"2026-12-12"},
    ])
    result = build_multicurrency_valuation(account, positions, marks, fx, date(2026,12,12))
    row = result["positions"].iloc[0]
    assert row["Market Value (Base)"] == 3600000
    assert row["Cost Basis at Current FX (Base)"] == 3000000
    assert row["Unrealized P&L (Base, current-FX translated)"] == 600000
    assert result["nav_base"] == 4600000


def test_missing_fx_and_future_marks_rejected():
    account = {"currency":"IDR","cash":100}
    positions = [{"symbol":"AAPL","quantity":1,"average_cost":10}]
    marks = pd.DataFrame([{"Symbol":"AAPL","Price":11,"Currency":"USD","Valuation Date":"2026-12-12"}])
    fx = pd.DataFrame([{"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"}])
    with pytest.raises(ValueError, match="USD"):
        build_multicurrency_valuation(account, positions, marks, fx, date(2026,12,12))
    future = marks.copy()
    future["Valuation Date"] = "2026-12-13"
    with pytest.raises(ValueError, match="setelah"):
        build_multicurrency_valuation(account, positions, future, pd.DataFrame([
            {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
            {"Currency":"USD","Rate to Base":15000,"Valuation Date":"2026-12-12"},
        ]), date(2026,12,12))


def test_stale_price_and_fx_flags():
    account = {"currency":"IDR","cash":100}
    positions = [{"symbol":"AAPL","quantity":1,"average_cost":10}]
    marks = pd.DataFrame([{"Symbol":"AAPL","Price":11,"Currency":"USD","Valuation Date":"2026-12-01"}])
    fx = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000,"Valuation Date":"2026-12-01"},
    ])
    result = build_multicurrency_valuation(account, positions, marks, fx, date(2026,12,12), 3)
    assert result["stale_price_count"] == 1
    assert result["stale_fx_count"] == 1


@pytest.mark.parametrize("bad", [True, False])
def test_fx_and_price_boolean_inputs_rejected(bad):
    fx = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":bad,"Valuation Date":"2026-12-12"},
    ])
    with pytest.raises(ValueError, match="boolean"):
        normalize_fx_rates(fx, "IDR", date(2026,12,12))
    marks = pd.DataFrame([{"Symbol":"AAPL","Price":bad,"Currency":"USD","Valuation Date":"2026-12-12"}])
    valid_fx = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000,"Valuation Date":"2026-12-12"},
    ])
    with pytest.raises(ValueError, match="boolean"):
        build_multicurrency_valuation({"currency":"IDR","cash":100}, [{"symbol":"AAPL","quantity":1,"average_cost":10}], marks, valid_fx, date(2026,12,12))


def test_position_boolean_and_overflow_rejected():
    marks = pd.DataFrame([{"Symbol":"AAPL","Price":120,"Currency":"USD","Valuation Date":"2026-12-12"}])
    fx = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000,"Valuation Date":"2026-12-12"},
    ])
    with pytest.raises(ValueError, match="boolean"):
        build_multicurrency_valuation({"currency":"IDR","cash":100}, [{"symbol":"AAPL","quantity":True,"average_cost":10}], marks, fx, date(2026,12,12))
    huge_marks = marks.copy()
    huge_marks["Price"] = 1e308
    with pytest.raises(ValueError, match="overflow|finite"):
        build_multicurrency_valuation({"currency":"IDR","cash":100}, [{"symbol":"AAPL","quantity":1e308,"average_cost":10}], huge_marks, fx, date(2026,12,12))


def test_invalid_age_and_nonfinite_fx_rejected():
    with pytest.raises(ValueError, match="integer"):
        normalize_fx_rates(pd.DataFrame([{"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"}]), "IDR", date(2026,12,12), True)
    frame = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":float("inf"),"Valuation Date":"2026-12-12"},
    ])
    with pytest.raises(ValueError, match="finite"):
        normalize_fx_rates(frame, "IDR", date(2026,12,12))

from datetime import date

import pandas as pd
import pytest

from institutional_nav_consolidation import build_consolidated_nav


def fixtures():
    oms = {"account":{"account_id":"O1","account_name":"OMS","currency":"IDR"},
           "cash":1000.0,"positions":[{"symbol":"AAPL","quantity":2,"average_cost":100.0}]}
    fx = {"account":{"account_id":"F1","base_currency":"IDR"},
          "balances":[{"currency":"IDR","quantity":1000.0,"base_cost":1000.0},
                      {"currency":"USD","quantity":1.0,"base_cost":15000.0}]}
    prices = pd.DataFrame([{"Symbol":"AAPL","Price":120,"Currency":"USD","Valuation Date":"2026-12-12"}])
    rates = pd.DataFrame([{"Currency":"IDR","Rate to Base":1,"Valuation Date":"2026-12-12"},
                          {"Currency":"USD","Rate to Base":16000,"Valuation Date":"2026-12-12"}])
    return oms,fx,prices,rates


def test_nav_uses_one_explicit_cash_source_and_avoids_double_counting(monkeypatch):
    import institutional_nav_consolidation as mod
    monkeypatch.setattr(mod, "audit_fx_cash_ledger", lambda account_id: {"status":"PASS"})
    oms,fx,prices,rates=fixtures()
    a=build_consolidated_nav(oms,fx,prices,rates,date(2026,12,12),"OMS")
    b=build_consolidated_nav(oms,fx,prices,rates,date(2026,12,12),"FX_LEDGER")
    assert a["nav"] == 1000 + 2*120*16000
    assert b["nav"] == 1000 + 2*120*16000 + 16000
    assert a["cash_value"] == 1000
    assert b["cash_value"] == 17000


def test_cash_mismatch_is_visible_but_not_summed(monkeypatch):
    import institutional_nav_consolidation as mod
    monkeypatch.setattr(mod, "audit_fx_cash_ledger", lambda account_id: {"status":"PASS"})
    oms,fx,prices,rates=fixtures()
    fx["balances"][0]["quantity"]=900
    result=build_consolidated_nav(oms,fx,prices,rates,date(2026,12,12),"FX_LEDGER")
    assert result["cash_reconciliation"] == "CASH_MISMATCH"
    assert result["cash_value"] == 900+16000


def test_fx_integrity_failure_blocks_nav(monkeypatch):
    import institutional_nav_consolidation as mod
    monkeypatch.setattr(mod, "audit_fx_cash_ledger", lambda account_id: {"status":"FAIL"})
    oms,fx,prices,rates=fixtures()
    with pytest.raises(ValueError,match="integrity"):
        build_consolidated_nav(oms,fx,prices,rates,date(2026,12,12),"OMS")


def test_missing_cash_fx_mark_blocks_fx_ledger_nav(monkeypatch):
    import institutional_nav_consolidation as mod
    monkeypatch.setattr(mod, "audit_fx_cash_ledger", lambda account_id: {"status":"PASS"})
    oms,fx,prices,rates=fixtures()
    fx["balances"].append({"currency":"SGD","quantity":10,"base_cost":100000})
    with pytest.raises(ValueError,match="SGD"):
        build_consolidated_nav(oms,fx,prices,rates,date(2026,12,12),"FX_LEDGER")

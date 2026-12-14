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


def snapshot_result():
    return {"base_currency":"IDR","cash_source":"OMS","cash_value":1000.0,"security_value":2000.0,
            "nav":3000.0,"total_cost":2500.0,"total_unrealized":500.0,
            "cash_reconciliation":"MATCHED","cash_difference":0.0,"stale_count":0}


def test_nav_snapshot_is_persisted_idempotently_and_hash_chain_verifies(tmp_path):
    from institutional_nav_consolidation import save_nav_snapshot, list_nav_snapshots, verify_nav_snapshot_chain
    db = tmp_path / "nav.sqlite3"
    first = save_nav_snapshot("O1","F1",date(2026,12,12),snapshot_result(),db)
    second = save_nav_snapshot("O1","F1",date(2026,12,12),snapshot_result(),db)
    assert first["status"] == "SAVED" and second["status"] == "EXISTS"
    assert len(list_nav_snapshots("O1","F1",db)) == 1
    assert verify_nav_snapshot_chain("O1","F1",db)["status"] == "PASS"


def test_nav_snapshot_hash_chain_detects_payload_tampering(tmp_path):
    import sqlite3
    from institutional_nav_consolidation import save_nav_snapshot, verify_nav_snapshot_chain
    db = tmp_path / "nav.sqlite3"
    save_nav_snapshot("O1","F1",date(2026,12,12),snapshot_result(),db)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE nav_snapshots SET payload_json=? WHERE snapshot_id=1", ('{"nav":999}',))
    result = verify_nav_snapshot_chain("O1","F1",db)
    assert result["status"] == "FAIL" and result["failed_record"] == 1


def test_nav_snapshot_rejects_conflicting_duplicate_and_nonfinite(tmp_path):
    from institutional_nav_consolidation import save_nav_snapshot
    db = tmp_path / "nav.sqlite3"
    save_nav_snapshot("O1","F1",date(2026,12,12),snapshot_result(),db)
    changed = snapshot_result(); changed["nav"] = 3500.0
    with pytest.raises(ValueError, match="different NAV values"):
        save_nav_snapshot("O1","F1",date(2026,12,12),changed,db)
    invalid = snapshot_result(); invalid["nav"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        save_nav_snapshot("O2","F2",date(2026,12,12),invalid,db)


def test_nav_snapshot_hash_chains_are_scoped_per_account_pair(tmp_path):
    from institutional_nav_consolidation import save_nav_snapshot, verify_nav_snapshot_chain
    db = tmp_path / "nav.sqlite3"
    save_nav_snapshot("O1","F1",date(2026,12,12),snapshot_result(),db)
    save_nav_snapshot("O2","F2",date(2026,12,12),snapshot_result(),db)
    assert verify_nav_snapshot_chain("O1","F1",db)["verified_records"] == 1
    assert verify_nav_snapshot_chain("O2","F2",db)["verified_records"] == 1

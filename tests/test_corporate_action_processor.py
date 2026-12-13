import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"streamlit_app"))
import pytest
from portfolio_ledger import account_snapshot,create_account,post_fill
from corporate_action_processor import apply_share_ratio

def order(oid,side,qty):
    return {"Order ID":oid,"Side":side,"Symbol":"BBCA.JK","Filled Quantity":qty}
def fill(qty,price):
    return {"Fill Quantity":qty,"Fill Price":price}

def test_stock_split_updates_quantity_and_average_cost_preserving_basis(tmp_path):
    db=tmp_path/"ledger.sqlite3"; create_account("A1","Test",100000,path=db)
    post_fill("A1",order("B1","BUY",100),fill(100,1000),path=db)
    result=apply_share_ratio("A1","BBCA.JK","BBCA-SPLIT-01","STOCK_SPLIT",2,path=db)
    snap=account_snapshot("A1",db)
    assert result["status"]=="posted"
    assert snap["positions"][0]["quantity"]==200
    assert snap["positions"][0]["average_cost"]==500
    assert snap["cash"]==0
    assert snap["transactions"][0]["side"]=="STOCK_SPLIT"

def test_bonus_issue_and_duplicate_are_idempotent(tmp_path):
    db=tmp_path/"ledger.sqlite3"; create_account("A1","Test",100000,path=db)
    post_fill("A1",order("B1","BUY",100),fill(100,1000),path=db)
    first=apply_share_ratio("A1","BBCA.JK","BBCA-BONUS-01","BONUS_ISSUE",1.1,path=db)
    second=apply_share_ratio("A1","BBCA.JK","BBCA-BONUS-01","BONUS_ISSUE",1.1,path=db)
    snap=account_snapshot("A1",db)
    assert first["status"]=="posted" and second["status"]=="duplicate"
    assert snap["positions"][0]["quantity"]==110
    assert snap["positions"][0]["average_cost"]==pytest.approx(1000/1.1, rel=1e-10)
    assert len([x for x in snap["transactions"] if x["side"]=="BONUS_ISSUE"])==1

def test_reject_missing_position_bad_ratio_and_reference_reuse(tmp_path):
    db=tmp_path/"ledger.sqlite3"; create_account("A1","Test",100000,path=db)
    with pytest.raises(ValueError,match="Tidak ada posisi"):
        apply_share_ratio("A1","BBCA.JK","REF1","STOCK_SPLIT",2,path=db)
    post_fill("A1",order("B1","BUY",10),fill(10,100),path=db)
    with pytest.raises(ValueError,match="Rasio"):
        apply_share_ratio("A1","BBCA.JK","REF2","STOCK_SPLIT",1,path=db)
    apply_share_ratio("A1","BBCA.JK","REF3","STOCK_SPLIT",2,path=db)
    with pytest.raises(ValueError,match="Reference"):
        apply_share_ratio("A1","TLKM.JK","REF3","STOCK_SPLIT",2,path=db)

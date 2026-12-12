import pandas as pd
import pytest

from settlement_custody import reconcile_settlements, reconcile_custody_positions


def trade():
    return pd.DataFrame([{"Trade Ref":"T1","Account":"A1","Settle Date":"2026-12-14","Symbol":"BBCA","Side":"BUY","Quantity":100,"Price":9000,"Currency":"IDR","Net Amount":900000}])


def custodian():
    return pd.DataFrame([{"Trade Ref":"T1","Account":"A1","Settle Date":"2026-12-14","Symbol":"BBCA","Side":"BUY","Quantity":100,"Price":9000,"Currency":"IDR","Net Amount":900000,"Settlement Status":"SETTLED"}])


def test_matched_settlement():
    result=reconcile_settlements(trade(),custodian())
    assert result.iloc[0]["Reconciliation Status"]=="MATCHED_SETTLED"


def test_pending_settlement_flagged():
    c=custodian()
    c.loc[0,"Settlement Status"]="FAILED"
    assert reconcile_settlements(trade(),c).iloc[0]["Reconciliation Status"]=="PENDING_OR_FAILED"


def test_missing_custodian_trade_flagged():
    c=custodian().iloc[0:0]
    assert reconcile_settlements(trade(),c).iloc[0]["Reconciliation Status"]=="MISSING_AT_CUSTODIAN"


def test_position_quantity_break():
    fields=["Account","Custodian","Symbol","Currency","Quantity","Market Value"]
    a=pd.DataFrame([["A1","C1","BBCA","IDR",100,900000]],columns=fields)
    b=pd.DataFrame([["A1","C1","BBCA","IDR",90,810000]],columns=fields)
    out=reconcile_custody_positions(a,b)
    assert out.iloc[0]["Reconciliation Status"]=="QUANTITY_BREAK"
    assert out.iloc[0]["Quantity Difference"]==10

import pandas as pd
import pytest
from datetime import date
from fund_investment_accounting import build_investment_accounting, validate_trades

TC=["Trade ID","Trade Date","Symbol","Side","Quantity","Price","Fees","Currency","FX to Base"]
MC=["Symbol","Mark Price","Currency","FX to Base","Valuation Date"]

def sample():
    t=pd.DataFrame([
        ["B1","2026-01-01","ABC","BUY",10,10,2,"USD",1],
        ["B2","2026-01-02","ABC","BUY",5,12,0,"USD",1],
        ["S1","2026-01-03","ABC","SELL",12,15,1,"USD",1],
    ],columns=TC)
    m=pd.DataFrame([["ABC",14,"USD",1,"2026-01-03"]],columns=MC)
    return t,m

def test_fifo_realized_and_open_lot_valuation():
    t,m=sample()
    r=build_investment_accounting(t,m,"USD",1000,as_of=date(2026,1,3))
    assert r["realized_pnl"]==53
    assert r["positions"].iloc[0]["Quantity"]==3
    assert r["positions"].iloc[0]["FIFO Cost Base"]==36
    assert r["unrealized_pnl"]==6
    assert r["cash"]==1000-102-60+179

def test_reject_sell_short_position():
    t,m=sample()
    t=t.iloc[[2]].copy()
    with pytest.raises(ValueError,match="exceeds available"):
        build_investment_accounting(t,m,"USD",100,as_of=date(2026,1,3))

def test_reject_duplicate_trade_id():
    t,m=sample()
    t=pd.concat([t,t.iloc[[0]]],ignore_index=True)
    with pytest.raises(ValueError,match="unique"):
        validate_trades(t)

def test_fx_translation_and_gl_bridge():
    t=pd.DataFrame([["B1","2026-01-01","XYZ","BUY",2,50,0,"EUR",1.1]],columns=TC)
    m=pd.DataFrame([["XYZ",60,"EUR",1.2,"2026-01-03"]],columns=MC)
    r=build_investment_accounting(t,m,"USD",200,10,5,gl_net_assets=239,as_of=date(2026,1,3))
    assert r["market_value"]==144
    assert r["nav"]==239
    assert r["gl_difference"]==0

def test_stale_mark_flag_and_future_mark_rejected():
    t,m=sample()
    m["Valuation Date"]="2025-12-20"
    r=build_investment_accounting(t,m,"USD",1000,as_of=date(2026,1,3),max_mark_age=3)
    assert r["stale_marks"]==1
    m["Valuation Date"]="2026-01-04"
    with pytest.raises(ValueError,match="after valuation"):
        build_investment_accounting(t,m,"USD",1000,as_of=date(2026,1,3))

def test_trades_after_valuation_date_are_not_booked():
    t,m=sample()
    t.loc[len(t)]=["B3","2026-02-01","XYZ","BUY",1,10,0,"USD",1]
    r=build_investment_accounting(t,m,"USD",1000,as_of=date(2026,1,3))
    assert r["cash"]==1017

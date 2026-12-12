import math
import pandas as pd
import pytest

from futures_forwards_analytics import (fair_futures_price,futures_basis_metrics,
    futures_position_pnl,margin_status,calendar_spread_metrics,
    futures_portfolio_risk,futures_scenario_grid)


def test_cost_of_carry_fair_value():
    assert fair_futures_price(100,0.05,1)==pytest.approx(100*math.exp(0.05))


def test_commodity_storage_and_convenience_yield():
    assert fair_futures_price(100,0.05,1,0.02,0.01)==pytest.approx(100*math.exp(0.06))


def test_basis_classifies_contango_and_backwardation():
    assert futures_basis_metrics(100,105,103)["market_state"]=="CONTANGO"
    assert futures_basis_metrics(100,95,98)["market_state"]=="BACKWARDATION"


def test_long_short_position_pnl():
    assert futures_position_pnl(100,110,2,10,"LONG")["unrealized_pnl"]==pytest.approx(200)
    assert futures_position_pnl(100,90,2,10,"SHORT")["unrealized_pnl"]==pytest.approx(200)


def test_margin_call_detection():
    result=margin_status(100,80,1,10,"LONG",1000,800,500)
    assert result["margin_call_flag"] is True
    assert result["status"]=="MARGIN CALL"


def test_calendar_spread():
    result=calendar_spread_metrics(100,104,0.25,0.75)
    assert result["calendar_spread_far_minus_near"]==pytest.approx(4)
    assert result["annualized_spread"]==pytest.approx(8)


def test_portfolio_and_scenario_grid():
    positions=pd.DataFrame([{"contract":"A","side":"LONG","quantity":2,"multiplier":10,"entry_price":100,"mark_price":105}])
    detail,total=futures_portfolio_risk(positions)
    assert total["total_unrealized_pnl"]==pytest.approx(100)
    assert len(futures_scenario_grid(100,105,2,10))==5


def test_invalid_contract_and_margin_inputs():
    with pytest.raises(ValueError): fair_futures_price(-1,0.04,1)
    with pytest.raises(ValueError): futures_position_pnl(100,101,0,10)
    with pytest.raises(ValueError): margin_status(100,101,1,10,"LONG",100,120,1000)

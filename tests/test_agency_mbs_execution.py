import pandas as pd
import pytest
from agency_mbs_execution import dollar_roll, specified_pool_analysis, tba_settlement_check, sample_pools

def test_dollar_roll_outputs_finite_metrics():
    r=dollar_roll(101.2,100.9,5.5,30,5.0,.02,.01)
    assert r["net_roll_cost_per_100"]>0
    assert r["implied_funding_rate_pct"]>0

def test_invalid_roll_days_rejected():
    with pytest.raises(ValueError): dollar_roll(101,100,5,0)

def test_specified_pool_payup_and_average_loan_size():
    r=specified_pool_analysis(sample_pools(),101.0,1_000_000)
    assert "payup_dollars" in r and (r.average_loan_size>0).all()

def test_missing_pool_column_rejected():
    with pytest.raises(ValueError): specified_pool_analysis(pd.DataFrame({"pool_id":["A"]}),100)

def test_tba_settlement_net_cash_signs():
    d=pd.DataFrame([{"trade_id":"B1","side":"BUY","face":100000,"price":101,"settlement_date":"2027-01-15","coupon_pct":5.5,"agency":"FNMA"},
                    {"trade_id":"S1","side":"SELL","face":50000,"price":100,"settlement_date":"2027-01-15","coupon_pct":5.5,"agency":"FNMA"}])
    r=tba_settlement_check(d)
    assert r.net_dollar.sum()<0

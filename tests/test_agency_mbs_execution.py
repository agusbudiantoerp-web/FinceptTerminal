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


def test_dollar_roll_rejects_boolean_and_nonfinite_inputs():
    with pytest.raises(ValueError):
        dollar_roll(True, 100, 5)
    with pytest.raises(ValueError):
        dollar_roll(101, 100, 5, days=30.5)
    with pytest.raises(ValueError):
        dollar_roll(101, 100, 5, annual_funding_pct=float("inf"))


def test_specified_pool_rejects_duplicate_columns_and_boolean_values():
    d=sample_pools()
    d["duplicate"]=d["price"]
    d.columns=list(sample_pools().columns)+["price"]
    with pytest.raises(ValueError, match="duplicate"):
        specified_pool_analysis(d, 101)
    d=sample_pools()
    d["upb"]=pd.Series([True, 87_000_000, 128_000_000], index=d.index, dtype=object)
    with pytest.raises(ValueError, match="booleans"):
        specified_pool_analysis(d, 101)


def test_specified_pool_rejects_fractional_terms_and_duplicate_pool_ids():
    d=sample_pools()
    d["wam_months"]=pd.Series([30.5, 286.0, 330.0], index=d.index, dtype=float)
    with pytest.raises(ValueError, match="whole number"):
        specified_pool_analysis(d, 101)
    d=sample_pools()
    d.loc[1,"pool_id"]=d.loc[0,"pool_id"]
    with pytest.raises(ValueError, match="unique"):
        specified_pool_analysis(d, 101)


def test_tba_blotter_rejects_boolean_cash_fields_and_duplicate_ids():
    d=pd.DataFrame([{"trade_id":"B1","side":"BUY","face":100000,"price":101,"settlement_date":"2027-01-15","coupon_pct":5.5,"agency":"FNMA"}])
    bad=d.copy()
    bad["face"]=pd.Series([True], index=bad.index, dtype=object)
    with pytest.raises(ValueError, match="booleans"):
        tba_settlement_check(bad)
    bad=pd.concat([d,d],ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        tba_settlement_check(bad)


def test_tba_blotter_rejects_invalid_dates_and_overflow():
    d=pd.DataFrame([{"trade_id":"B1","side":"BUY","face":1e308,"price":1e308,"settlement_date":"not-a-date","coupon_pct":5.5,"agency":"FNMA"}])
    with pytest.raises(ValueError):
        tba_settlement_check(d)
    d.loc[0,"settlement_date"]="2027-01-15"
    with pytest.raises(ValueError, match="overflow"):
        tba_settlement_check(d)

import numpy as np
import pandas as pd
import pytest
from institutional_portfolio_optimization import clean_returns,optimize_institutional_portfolio

def sample():
    rng=np.random.default_rng(8); n=100; dates=pd.date_range("2025-01-01",periods=n,freq="B")
    x=rng.normal(.0005,.01,n); y=.3*x+rng.normal(.0003,.008,n); z=-.1*x+rng.normal(.0004,.009,n)
    return pd.DataFrame({"Date":dates,"A":x,"B":y,"C":z})

def test_optimizer_allocations_and_frontier_are_feasible():
    r=optimize_institutional_portfolio(sample(),max_weight=.7,frontier_points=7,candidates=300)
    for col in ["A","B","C"]:
        assert (r["allocations"][col]>=-1e-8).all()
    assert np.allclose(r["allocations"][["A","B","C"]].sum(axis=1),1,atol=1e-5)
    assert len(r["frontier"])>=3

def test_risk_parity_and_weight_bounds():
    r=optimize_institutional_portfolio(sample(),max_weight=.6,min_weight=.05,frontier_points=5,candidates=300)
    assert r["risk_parity_weights"].sum()==pytest.approx(1,abs=1e-5)
    assert (r["risk_parity_weights"]>=.05-1e-5).all()
    assert (r["risk_parity_weights"]<=.6+1e-5).all()

def test_current_portfolio_rebalance_and_cost():
    r=optimize_institutional_portfolio(sample(),max_weight=.8,frontier_points=5,candidates=300,
        current_weights={"A":.5,"B":.3,"C":.2},transaction_cost_bps=20)
    x=r["current_rebalance"]
    assert x["one_way_turnover"]>=0
    assert x["estimated_cost_pct"]==pytest.approx(x["one_way_turnover"]*.002)

def test_bad_inputs_rejected():
    d=sample(); d.loc[0,"A"]=np.nan
    with pytest.raises(ValueError): clean_returns(d)
    with pytest.raises(ValueError): optimize_institutional_portfolio(sample(),min_weight=.4,max_weight=.5)
    with pytest.raises(ValueError): clean_returns(sample().head(10))

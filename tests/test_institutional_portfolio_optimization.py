import numpy as np
import pandas as pd
import pytest
from institutional_portfolio_optimization import clean_returns,optimize_institutional_portfolio,portfolio_historical_cvar_attribution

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


def test_allocation_metrics_reconcile_to_transaction_cost():
    r = optimize_institutional_portfolio(
        sample(),
        current_weights={"A": .70, "B": .20, "C": .10},
        transaction_cost_bps=35.0,
        frontier_points=7,
        candidates=150,
    )
    allocations = r["allocations"]
    expected = allocations["Gross Expected Return"] - (
        allocations["One-way Turnover"] * 35.0 / 10000.0
    )
    assert np.allclose(
        allocations["Expected Return (Net of Est. Cost)"], expected, atol=1e-12
    )
    assert np.isfinite(allocations.select_dtypes(include=[np.number])).all().all()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"periods_per_year": True}, "Frekuensi"),
        ({"frontier_points": 7.5}, "integer"),
        ({"candidates": True}, "integer"),
        ({"current_weights": {"A": np.nan, "B": .5, "C": .5}}, "Current weights"),
    ],
)
def test_optimizer_rejects_invalid_institutional_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        optimize_institutional_portfolio(sample(), **kwargs)


def test_clean_returns_handles_date_column_in_any_position():
    data = sample()
    shuffled = data[["A", "Date", "C", "B"]]
    cleaned = clean_returns(shuffled)
    assert cleaned.columns.tolist() == ["Date", "A", "C", "B"]
    assert pd.api.types.is_datetime64_any_dtype(cleaned["Date"])
    assert np.allclose(cleaned["A"], data["A"])


def test_clean_returns_rejects_boolean_values_and_case_collisions():
    data = sample().astype(object)
    data.loc[0, "A"] = True
    with pytest.raises(ValueError, match="boolean"):
        clean_returns(data)
    data = sample()
    data["a"] = data["A"]
    with pytest.raises(ValueError, match="unik"):
        clean_returns(data)


def test_optimizer_rejects_unknown_and_boolean_current_weights():
    with pytest.raises(ValueError, match="aset yang tidak ada"):
        optimize_institutional_portfolio(
            sample(), current_weights={"A": 0.5, "B": 0.3, "UNKNOWN": 0.2}
        )
    with pytest.raises(ValueError, match="boolean"):
        optimize_institutional_portfolio(
            sample(), current_weights={"A": True, "B": 0.3, "C": 0.2}
        )


def test_historical_cvar_attribution_reconciles_and_identifies_tail_hedge():
    returns = np.array([
        [-0.10, 0.08],
        [-0.08, 0.05],
        [-0.06, 0.02],
        [0.01, -0.01],
        [0.02, -0.02],
        [0.03, -0.03],
    ])
    weights = np.array([0.6, 0.4])
    result = portfolio_historical_cvar_attribution(weights, returns, 0.75, ["RISK", "HEDGE"])
    portfolio_losses = -(returns @ weights)
    threshold = np.quantile(portfolio_losses, 0.75, method="linear")
    expected = portfolio_losses[portfolio_losses >= threshold].mean()
    assert result["Component CVaR"].sum() == pytest.approx(expected)
    assert result.loc[result["Asset"] == "HEDGE", "Component CVaR"].iloc[0] < 0
    assert result["Tail Observations"].nunique() == 1


@pytest.mark.parametrize("weights, confidence", [
    ([0.4, 0.4], 0.95),
    ([0.5, 0.5], 1.0),
    ([0.5, np.nan], 0.95),
])
def test_historical_cvar_attribution_rejects_invalid_inputs(weights, confidence):
    with pytest.raises(ValueError):
        portfolio_historical_cvar_attribution(weights, np.zeros((5, 2)), confidence)

import numpy as np
import pandas as pd
import pytest

from strategy_attribution import calculate_strategy_attribution


def sample():
    rng=np.random.default_rng(12)
    idx=pd.date_range("2025-01-01",periods=100,freq="B")
    market=rng.normal(0.0003,0.01,100)
    return pd.DataFrame({"MOMENTUM":market+rng.normal(0,0.003,100),
                         "VALUE":0.4*market+rng.normal(0.0001,0.006,100),
                         "BENCHMARK":market},index=idx)


def test_strategy_attribution_reconciles_and_returns_rolling_risk():
    out=calculate_strategy_attribution(sample(),[0.6,0.4],benchmark="BENCHMARK")
    assert len(out["strategy_metrics"])==2
    assert "Rolling Volatility %" in out["rolling_metrics"]
    assert "Rolling Tracking Error %" in out["rolling_metrics"]
    assert np.isfinite(out["portfolio_metrics"]["Total Return %"])
    assert np.isclose(out["contribution"]["Arithmetic Contribution %"].sum(),
                      out["daily"]["Portfolio Return"].sum()*100)


def test_strategy_attribution_without_benchmark_still_calculates_rolling_sharpe():
    out=calculate_strategy_attribution(sample()[["MOMENTUM","VALUE"]],[0.5,0.5])
    assert "Rolling Sharpe" in out["rolling_metrics"]
    assert "Rolling Tracking Error %" not in out["rolling_metrics"]


def test_strategy_attribution_rejects_invalid_weights_and_benchmark():
    data=sample()
    with pytest.raises(ValueError,match="weights"):
        calculate_strategy_attribution(data,[0,-1],benchmark="BENCHMARK")
    with pytest.raises(ValueError,match="benchmark"):
        calculate_strategy_attribution(data,[0.5,0.5],benchmark="MISSING")


def test_strategy_attribution_rejects_missing_boolean_and_duplicate_observations():
    data = sample()
    data.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        calculate_strategy_attribution(data, [0.6, 0.4], benchmark="BENCHMARK")
    data = sample().astype(object)
    data.iloc[0, 0] = True
    with pytest.raises(ValueError, match="boolean"):
        calculate_strategy_attribution(data, [0.6, 0.4], benchmark="BENCHMARK")
    data = sample()
    data.index = list(data.index[:-1]) + [data.index[-2]]
    with pytest.raises(ValueError, match="unique"):
        calculate_strategy_attribution(data, [0.6, 0.4], benchmark="BENCHMARK")


def test_strategy_attribution_rejects_boolean_weights_and_parameters():
    with pytest.raises(ValueError, match="boolean"):
        calculate_strategy_attribution(sample(), [True, 0.4], benchmark="BENCHMARK")
    with pytest.raises(ValueError, match="Annualization"):
        calculate_strategy_attribution(sample(), [0.6, 0.4], benchmark="BENCHMARK", annualization=True)
    with pytest.raises(ValueError, match="risk-free"):
        calculate_strategy_attribution(sample(), [0.6, 0.4], benchmark="BENCHMARK", risk_free_rate=True)

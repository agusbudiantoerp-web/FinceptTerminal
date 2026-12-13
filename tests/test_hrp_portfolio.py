import numpy as np
import pandas as pd
import pytest

from hrp_portfolio import hierarchical_risk_parity


def sample_returns(n=120):
    rng = np.random.default_rng(2026)
    base = rng.normal(0, 0.01, n)
    return pd.DataFrame({
        "AAA": base + rng.normal(0, 0.004, n),
        "BBB": base * 0.7 + rng.normal(0, 0.006, n),
        "CCC": rng.normal(0, 0.012, n),
        "DDD": rng.normal(0, 0.008, n),
    })


def test_hrp_weights_are_long_only_fully_invested_and_ordered():
    result = hierarchical_risk_parity(sample_returns(), linkage_method="average")
    assert np.isclose(result["weights"].sum(), 1.0)
    assert np.all(result["weights"] >= 0)
    assert len(result["order"]) == 4
    assert np.isfinite(result["annualized_volatility"])
    assert np.isclose(result["allocation"]["HRP Weight %"].sum(), 100.0)


def test_hrp_maximum_weight_cap_is_respected():
    result = hierarchical_risk_parity(sample_returns(), max_weight=0.40)
    assert np.max(result["weights"]) <= 0.40 + 1e-8
    assert result["max_weight_applied"] is True


def test_hrp_rejects_infeasible_cap_and_invalid_ridge():
    data = sample_returns()
    with pytest.raises(ValueError, match="infeasible"):
        hierarchical_risk_parity(data, max_weight=0.20)
    with pytest.raises(ValueError, match="ridge"):
        hierarchical_risk_parity(data, ridge=-0.1)


def test_hrp_rejects_short_history_and_zero_volatility_asset():
    with pytest.raises(ValueError, match="60 complete"):
        hierarchical_risk_parity(sample_returns(50))
    constant = sample_returns()
    constant["ZERO"] = 0.0
    with pytest.raises(ValueError, match="non-zero return volatility"):
        hierarchical_risk_parity(constant)


def test_hrp_supports_all_documented_linkage_methods():
    data = sample_returns()
    for method in ["single", "complete", "average", "ward"]:
        result = hierarchical_risk_parity(data, linkage_method=method)
        assert np.isclose(result["weights"].sum(), 1.0)



def test_hrp_rejects_boolean_returns_and_controls():
    data = sample_returns()
    data.iloc[0, 0] = True
    with pytest.raises(ValueError, match="boolean"):
        hierarchical_risk_parity(data)
    data = sample_returns()
    with pytest.raises(ValueError, match="boolean"):
        hierarchical_risk_parity(data, max_weight=True)
    with pytest.raises(ValueError, match="boolean"):
        hierarchical_risk_parity(data, ridge=True)


def test_hrp_rejects_duplicate_observations_and_empty_asset_names():
    data = sample_returns()
    data.index = [0] * len(data)
    with pytest.raises(ValueError, match="index must be unique"):
        hierarchical_risk_parity(data)
    data = sample_returns()
    data.columns = ["AAA", "BBB", "CCC", " "]
    with pytest.raises(ValueError, match="non-empty"):
        hierarchical_risk_parity(data)


def test_hrp_rejects_nonfinite_covariance_overflow():
    data = sample_returns()
    data["EXTREME"] = np.linspace(1e200, 1.1e200, len(data))
    with pytest.raises(ValueError, match="covariance or correlation"):
        hierarchical_risk_parity(data)

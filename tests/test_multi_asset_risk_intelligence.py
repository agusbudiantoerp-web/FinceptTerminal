import numpy as np
import pandas as pd
import pytest
from multi_asset_risk_intelligence import normalize_asset_returns, calculate_multi_asset_risk

def sample():
    rng=np.random.default_rng(42); n=90; dates=pd.date_range("2025-01-01",periods=n,freq="B")
    a=rng.normal(0.0005,0.01,n); b=0.4*a+rng.normal(0.0003,0.008,n)
    return pd.DataFrame({"Date":dates,"A":a,"B":b})

def test_risk_contributions_reconcile():
    x=calculate_multi_asset_risk(sample(),{"A":60,"B":40})
    assert x["component_risk"].sum()==pytest.approx(x["portfolio_volatility"])
    assert x["risk_contribution_pct"].sum()==pytest.approx(1.0)

def test_var_and_es_nonnegative():
    x=calculate_multi_asset_risk(sample(),{"A":50,"B":50},confidence=.99)
    assert min(x["historical_var"],x["historical_es"],x["parametric_var"],x["parametric_es"])>=0

def test_invalid_weights_rejected():
    with pytest.raises(ValueError): calculate_multi_asset_risk(sample(),{"A":-1,"B":2})
    with pytest.raises(ValueError): calculate_multi_asset_risk(sample(),{"A":1})

def test_invalid_returns_and_dates_rejected():
    d=sample(); d.loc[0,"A"]=np.nan
    with pytest.raises(ValueError): normalize_asset_returns(d)
    d=sample(); d.loc[1,"Date"]=d.loc[0,"Date"]
    with pytest.raises(ValueError): normalize_asset_returns(d)

def test_factor_and_benchmark_analysis():
    d=sample(); factors=pd.DataFrame({"Date":d.Date,"Market":d.A,"Value":d.B})
    bench=pd.Series(d.A.values,index=pd.DatetimeIndex(d.Date))
    x=calculate_multi_asset_risk(d,{"A":.5,"B":.5},factor_frame=factors,benchmark=bench)
    assert x["factor"] is not None and x["factor"].attrs["r_squared"]>=0
    assert x["benchmark"]["tracking_error"]>=0

def test_return_boundary_and_short_history():
    d=sample(); d.loc[0,"A"]=-1
    with pytest.raises(ValueError): normalize_asset_returns(d)
    with pytest.raises(ValueError): normalize_asset_returns(sample().head(10))


def test_date_column_order_is_normalized_without_mislabeling():
    d = sample()[["A", "Date", "B"]]
    cleaned = normalize_asset_returns(d)
    assert cleaned.columns.tolist() == ["Date", "A", "B"]
    assert np.allclose(cleaned["A"], d["A"])
    assert np.allclose(cleaned["B"], d["B"])


def test_rejects_boolean_frequency_and_confidence():
    with pytest.raises(ValueError, match="integer"):
        calculate_multi_asset_risk(sample(), {"A": 50, "B": 50}, periods_per_year=True)
    with pytest.raises(ValueError, match="Confidence"):
        calculate_multi_asset_risk(sample(), {"A": 50, "B": 50}, confidence=True)


def test_rejects_overflowed_weight_total():
    with pytest.raises(ValueError, match="total positif"):
        calculate_multi_asset_risk(sample(), {"A": 1e308, "B": 1e308})


def test_rejects_invalid_benchmark_type():
    with pytest.raises(ValueError, match="pandas Series"):
        calculate_multi_asset_risk(sample(), {"A": 50, "B": 50}, benchmark=[0.01] * 90)


def test_rejects_duplicate_factor_dates():
    d = sample()
    factors = pd.DataFrame({"Date": d.Date, "Market": d.A})
    factors.loc[1, "Date"] = factors.loc[0, "Date"]
    with pytest.raises(ValueError, match="Tanggal faktor"):
        calculate_multi_asset_risk(d, {"A": 50, "B": 50}, factor_frame=factors)

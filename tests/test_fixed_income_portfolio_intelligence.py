import numpy as np
import pandas as pd
import pytest

from fixed_income_portfolio_intelligence import (
    analyze_bond_universe, bond_risk, curve_price, key_rate_durations,
    price_from_yield, stress_curve_portfolio, yield_from_price,
)


def test_price_yield_round_trip():
    p = price_from_yield(1000, 0.05, 5, 0.06, 2)
    assert yield_from_price(p, 1000, 0.05, 5, 2) == pytest.approx(0.06, abs=1e-9)


def test_duration_convexity_and_dv01_positive():
    r = bond_risk(1000, 0.05, 5, 0.06, 2)
    assert r["price"] > 0
    assert r["modified_duration"] > 0
    assert r["convexity"] > 0
    assert r["dv01_per_face"] > 0


def test_portfolio_aggregation_and_key_rate_dv01():
    bonds = pd.DataFrame([
        {"bond_id":"A", "coupon_rate":0.04, "maturity_years":2, "face_value":1000, "ytm":0.045, "frequency":2, "market_value":500000},
        {"bond_id":"B", "coupon_rate":0.06, "maturity_years":7, "face_value":1000, "ytm":0.065, "frequency":2, "market_value":500000},
    ])
    curve = pd.DataFrame({"tenor_years":[0.5,1,2,5,10], "zero_rate":[0.04,0.041,0.042,0.045,0.047]})
    detail, portfolio, krd = analyze_bond_universe(bonds, curve)
    assert portfolio["market_value"] == 1_000_000
    assert portfolio["portfolio_dv01"] > 0
    assert len(krd) == 5
    assert np.isfinite(krd.position_dv01).all()


def test_curve_repricing_falls_when_rates_rise():
    curve = pd.DataFrame({"tenor_years":[1,5,10], "zero_rate":[0.04,0.045,0.05]})
    p1 = curve_price(1000, 0.05, 5, 2, curve)
    bumped = curve.copy()
    bumped["zero_rate"] += 0.01
    p2 = curve_price(1000, 0.05, 5, 2, bumped)
    assert p2 < p1


def test_key_rate_duration_is_positive():
    curve = pd.DataFrame({"tenor_years":[1,3,5,10], "zero_rate":[0.03,0.035,0.04,0.045]})
    result = key_rate_durations(1000, 0.05, 5, 2, curve)
    assert (result.key_rate_duration >= 0).all()


def test_invalid_bond_inputs_rejected():
    with pytest.raises(ValueError):
        bond_risk(1000, 0.05, 5, -2.0, 2)


def test_stress_repricing_reports_losses_for_rate_and_spread_widening():
    bonds = [{"bond_id":"A", "coupon_rate":0.05, "maturity_years":5, "face_value":1000, "ytm":0.05, "frequency":2, "market_value":1000000, "credit_spread_bps":100}]
    curve = pd.DataFrame({"tenor_years":[1,5,10], "zero_rate":[0.03,0.035,0.04]})
    out = stress_curve_portfolio(bonds, curve, 100, 100)
    assert out.parallel_rate_shock_pnl.iloc[0] < 0
    assert out.credit_spread_shock_pnl.iloc[0] < 0


def test_bond_analytics_reject_boolean_numeric_inputs():
    with pytest.raises(ValueError, match="not boolean"):
        bond_risk(True, 0.05, 5, 0.06, 2)
    curve = pd.DataFrame({"tenor_years":[1,5], "zero_rate":[0.03,0.04]})
    curve["zero_rate"] = curve["zero_rate"].astype(object)
    curve.loc[0, "zero_rate"] = True
    with pytest.raises(ValueError, match="not boolean"):
        curve_price(1000, 0.05, 5, 2, curve)
    bonds = pd.DataFrame([{"bond_id":"X","coupon_rate":0.05,"maturity_years":5,
        "face_value":1000,"ytm":0.06,"frequency":True,"market_value":1000}])
    with pytest.raises(ValueError, match="boolean"):
        analyze_bond_universe(bonds)


def test_bond_stress_rejects_boolean_shocks_and_detects_overflow():
    curve = pd.DataFrame({"tenor_years":[1,5,10], "zero_rate":[0.03,0.035,0.04]})
    bonds = [{"bond_id":"A","coupon_rate":0.05,"maturity_years":5,
        "face_value":1000,"ytm":0.05,"frequency":2,"market_value":1000000,"credit_spread_bps":100}]
    with pytest.raises(ValueError, match="not boolean"):
        stress_curve_portfolio(bonds, curve, True, 100)
    huge = pd.DataFrame({"tenor_years":[1,5], "zero_rate":[-0.99,-0.99]})
    with pytest.raises(ValueError):
        curve_price(1e308, 0.05, 5, 2, huge)


def test_coupon_frequency_requires_whole_supported_integer():
    from fixed_income_portfolio_intelligence import bond_cashflows
    with pytest.raises(ValueError, match="whole number"):
        bond_cashflows(1000, 0.05, 5, 2.0)
    with pytest.raises(ValueError, match="whole number"):
        bond_cashflows(1000, 0.05, 5, True)

def test_stress_rejects_invalid_holding_schema_before_repricing():
    curve = pd.DataFrame({"tenor_years":[1,5,10], "zero_rate":[0.03,0.035,0.04]})
    with pytest.raises(ValueError, match="missing required columns"):
        stress_curve_portfolio([{"bond_id":"A","face_value":1000}], curve)

def test_curve_rejects_non_dataframe_and_duplicate_columns():
    from fixed_income_portfolio_intelligence import _validate_curve
    with pytest.raises(ValueError, match="DataFrame"):
        _validate_curve({"tenor_years":[1,5],"zero_rate":[0.03,0.04]})
    duplicate = pd.DataFrame([[1,0.03,0.04],[5,0.04,0.05]], columns=["tenor_years","zero_rate","zero_rate"])
    with pytest.raises(ValueError, match="unique"):
        _validate_curve(duplicate)

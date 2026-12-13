import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"streamlit_app"))
import pytest
from agency_mbs_rate_risk import price_pool,effective_risk,solve_oas

def test_price_positive_and_cashflows_nonnegative():
    p,cf=price_pool(1_000_000,6,300,24,5.5,4.5)
    assert p>0
    assert (cf.total_cashflow>=0).all()

def test_effective_risk_finite():
    r=effective_risk(1_000_000,6,300,24,5.5,4.5)
    assert r["base_price"]>0
    assert r["effective_duration"]>0

def test_oas_round_trip():
    args=(1_000_000,6,300,24,5.5,4.5,100,.35)
    target,_=price_pool(*args,spread_bp=125)
    assert solve_oas(target,*args)==pytest.approx(125,abs=.01)

def test_bad_rate_shock_rejected():
    with pytest.raises(ValueError): effective_risk(1_000_000,6,300,24,5.5,4.5,shock_bp=0)

def test_oas_unbracketed_rejected():
    with pytest.raises(ValueError): solve_oas(1e20,1_000_000,6,300,24,5.5,4.5)


@pytest.mark.parametrize("args", [
    (True, 6, 300, 24, 5.5, 4.5),
    (1_000_000, 6, 300.5, 24, 5.5, 4.5),
    (1_000_000, 6, 300, -1, 5.5, 4.5),
    (1_000_000, float("inf"), 300, 24, 5.5, 4.5),
])
def test_price_pool_rejects_invalid_numeric_inputs(args):
    with pytest.raises(ValueError):
        price_pool(*args)


def test_price_pool_rejects_invalid_discount_floor_and_overflow():
    with pytest.raises(ValueError):
        price_pool(1_000_000, 6, 300, 24, 5.5, -120)
    with pytest.raises(ValueError):
        price_pool(1e308, 100, 600, 0, 0, -99)


def test_effective_risk_rejects_boolean_or_invalid_shock():
    with pytest.raises(ValueError):
        effective_risk(1_000_000, 6, 300, 24, 5.5, 4.5, shock_bp=True)
    with pytest.raises(ValueError):
        effective_risk(1_000_000, 6, 300, 24, 5.5, 4.5, shock_bp=float("inf"))


def test_oas_rejects_boolean_bounds_and_invalid_tolerance():
    args=(1_000_000,6,300,24,5.5,4.5)
    with pytest.raises(ValueError):
        solve_oas(100_000,*args,low_bp=True)
    with pytest.raises(ValueError):
        solve_oas(100_000,*args,tolerance=0)

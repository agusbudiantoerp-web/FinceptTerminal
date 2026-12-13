import math
import pandas as pd
import pytest

from options_pricing_greeks import (black_scholes_price, black_scholes_greeks,
                                    implied_volatility, option_scenario_grid,
                                    aggregate_option_portfolio)


def test_put_call_parity_with_dividend_yield():
    call=black_scholes_price(100,100,1,0.05,0.02,0.2,"CALL")
    put=black_scholes_price(100,100,1,0.05,0.02,0.2,"PUT")
    assert call-put == pytest.approx(100*math.exp(-0.02)-100*math.exp(-0.05),abs=1e-9)


@pytest.mark.parametrize("kind",["CALL","PUT"])
def test_implied_volatility_round_trip(kind):
    price=black_scholes_price(105,100,0.75,0.04,0.015,0.32,kind)
    assert implied_volatility(price,105,100,0.75,0.04,0.015,kind) == pytest.approx(0.32,abs=1e-6)


def test_greeks_have_expected_signs():
    call=black_scholes_greeks(100,100,1,0.03,0,0.2,"CALL")
    put=black_scholes_greeks(100,100,1,0.03,0,0.2,"PUT")
    assert call["delta"] > 0 and put["delta"] < 0
    assert call["gamma"] > 0 and call["vega"] > 0
    assert call["theta_per_year"] < 0 and call["rho"] > 0
    assert put["rho"] < 0


def test_scenario_grid_size_and_base_case():
    frame=option_scenario_grid(100,100,0.5,0.03,0.01,0.2)
    assert len(frame)==45
    base=frame[(frame.spot_shock_pct==0)&(frame.vol_shock_points==0)&(frame.days_elapsed==0)].iloc[0]
    assert base.pnl_per_share == pytest.approx(0)


def test_portfolio_net_exposure_aggregation():
    positions=pd.DataFrame([{"option_type":"CALL","side":"LONG","quantity":2,"multiplier":100,
        "spot":100,"strike":100,"maturity_years":1,"risk_free_rate":0.03,"dividend_yield":0,
        "implied_volatility":0.2}])
    detail,total=aggregate_option_portfolio(positions)
    assert total["position_value"] == pytest.approx(detail.position_value.iloc[0])
    assert total["delta_exposure"] > 0


def test_invalid_inputs_and_market_price_rejected():
    with pytest.raises(ValueError):
        black_scholes_price(0,100,1,0.03,0,0.2)
    with pytest.raises(ValueError):
        implied_volatility(0.01,100,100,1,0.03,0,"CALL")


@pytest.mark.parametrize("value", [True, __import__("numpy").bool_(True)])
def test_black_scholes_rejects_boolean_pricing_inputs(value):
    with pytest.raises(ValueError, match="boolean"):
        black_scholes_price(value, 100, 1, 0.03, 0, 0.2)


def test_implied_volatility_validates_solver_controls():
    with pytest.raises(ValueError, match="tolerance"):
        implied_volatility(10, 100, 100, 1, 0.03, 0, tolerance=0)
    with pytest.raises(ValueError, match="max_iter"):
        implied_volatility(10, 100, 100, 1, 0.03, 0, max_iter=True)


def test_scenario_grid_rejects_invalid_shocks_and_elapsed_days():
    with pytest.raises(ValueError, match="spot shock"):
        option_scenario_grid(100, 100, 0.5, 0.03, 0, 0.2, spot_shocks=(-1.0,))
    with pytest.raises(ValueError, match="elapsed days"):
        option_scenario_grid(100, 100, 0.5, 0.03, 0, 0.2, day_steps=(True,))


def test_option_portfolio_rejects_boolean_contract_quantity():
    positions = pd.DataFrame([{"option_type":"CALL","side":"LONG","quantity":True,"multiplier":100,
        "spot":100,"strike":100,"maturity_years":1,"risk_free_rate":0.03,"dividend_yield":0,
        "implied_volatility":0.2}])
    with pytest.raises(ValueError, match="boolean"):
        aggregate_option_portfolio(positions)

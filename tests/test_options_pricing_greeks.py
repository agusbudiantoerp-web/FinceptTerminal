import math
import pandas as pd
import pytest

from options_pricing_greeks import (black_scholes_price, black_scholes_greeks,
                                    implied_volatility, option_scenario_grid,
                                    aggregate_option_portfolio,
                                    build_implied_volatility_surface,
                                    diagnose_option_surface,
                                    aggregate_option_portfolio_stress)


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



def _sample_option_chain():
    rows = []
    for maturity in (0.25, 0.5):
        for strike in (90.0, 100.0, 110.0):
            for kind in ("CALL", "PUT"):
                vol = 0.22 + abs(strike - 100.0) / 1000
                price = black_scholes_price(100, strike, maturity, 0.03, 0.0, vol, kind)
                rows.append({"option_type": kind, "strike": strike, "maturity_years": maturity,
                             "market_price": price, "spot": 100, "risk_free_rate": 0.03,
                             "dividend_yield": 0.0})
    return pd.DataFrame(rows)


def test_implied_volatility_surface_calibrates_chain_and_total_variance():
    surface = build_implied_volatility_surface(_sample_option_chain())
    assert len(surface) == 12
    assert surface["implied_volatility"].between(0.21, 0.24).all()
    assert (surface["total_variance"] > 0).all()
    assert surface["pricing_residual"].abs().max() < 1e-6
    assert surface["moneyness"].gt(0).all()


@pytest.mark.parametrize("bad_value", [True, __import__("numpy").bool_(True)])
def test_volatility_surface_rejects_boolean_numeric_inputs(bad_value):
    chain = _sample_option_chain()
    chain["market_price"] = chain["market_price"].astype(object)
    chain.loc[0, "market_price"] = bad_value
    with pytest.raises(ValueError, match="boolean"):
        build_implied_volatility_surface(chain)


def test_volatility_surface_rejects_duplicate_columns_and_expired_contracts():
    chain = _sample_option_chain()
    duplicated = pd.concat([chain, chain.iloc[:, [0]]], axis=1)
    duplicated.columns = list(chain.columns) + ["option_type"]
    with pytest.raises(ValueError, match="unique"):
        build_implied_volatility_surface(duplicated)
    chain.loc[0, "maturity_years"] = 0
    with pytest.raises(ValueError, match="positive"):
        build_implied_volatility_surface(chain)


def test_volatility_surface_rejects_extreme_maturity_and_rates():
    chain = _sample_option_chain()
    chain.loc[0, "maturity_years"] = 101
    with pytest.raises(ValueError, match="100 years"):
        build_implied_volatility_surface(chain)
    chain = _sample_option_chain()
    chain.loc[0, "risk_free_rate"] = 5.1
    with pytest.raises(ValueError, match="500%"):
        build_implied_volatility_surface(chain)



def test_surface_diagnostics_reject_boolean_values_and_tolerance():
    surface = build_implied_volatility_surface(_sample_option_chain())
    surface["total_variance"] = surface["total_variance"].astype(object)
    surface.loc[0, "total_variance"] = True
    with pytest.raises(ValueError, match="boolean"):
        diagnose_option_surface(surface)
    surface = build_implied_volatility_surface(_sample_option_chain())
    with pytest.raises(ValueError, match="boolean"):
        diagnose_option_surface(surface, calendar_tolerance=True)


def test_option_portfolio_stress_rejects_boolean_fields_and_fractional_days():
    positions = pd.DataFrame([{"option_type":"CALL","side":"LONG","quantity":1,"multiplier":100,
        "spot":100,"strike":100,"maturity_years":1,"risk_free_rate":0.03,"dividend_yield":0,
        "implied_volatility":0.2}])
    invalid = positions.copy()
    invalid["quantity"] = invalid["quantity"].astype(object)
    invalid.loc[0, "quantity"] = True
    with pytest.raises(ValueError, match="boolean"):
        aggregate_option_portfolio_stress(invalid)
    with pytest.raises(ValueError, match="whole number"):
        aggregate_option_portfolio_stress(positions, day_steps=(0, 1.5))

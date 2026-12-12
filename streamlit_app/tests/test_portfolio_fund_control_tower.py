import pandas as pd
import pytest

from portfolio_fund_control_tower import build_portfolio_control_tower


def sample():
    holdings = pd.DataFrame([
        {"Instrument":"AAA", "Asset Class":"Equity", "Issuer":"Issuer A", "Currency":"USD", "Market Value":70},
        {"Instrument":"BBB", "Asset Class":"Bonds", "Issuer":"Issuer B", "Currency":"USD", "Market Value":30},
    ])
    cash = pd.DataFrame([{"Currency":"USD", "Available Cash":10, "30D Inflows":5, "30D Outflows":20}])
    return holdings, cash


def test_detects_concentration_and_liquidity_breaches():
    h, c = sample()
    r = build_portfolio_control_tower(h, c, issuer_limit=.60, asset_class_limit=.60)
    assert len(r["exceptions"]) == 3


def test_cash_coverage_and_net_cash():
    h, c = sample()
    r = build_portfolio_control_tower(h, c)
    assert r["cash_ladder"].loc[0, "30D Net Cash"] == -5
    assert r["cash_ladder"].loc[0, "Coverage"] == .75


def test_control_register_exceptions():
    h, c = sample()
    controls = pd.DataFrame([{"Control":"NAV sign-off", "Status":"PENDING", "Reference":"Fund 1"}])
    r = build_portfolio_control_tower(h, c, controls)
    assert "NAV sign-off" in r["exceptions"]["Control"].values


def test_rejects_negative_market_value():
    h, c = sample()
    h.loc[0, "Market Value"] = -1
    with pytest.raises(ValueError):
        build_portfolio_control_tower(h, c)


def test_rejects_missing_cash_columns():
    h, _ = sample()
    with pytest.raises(ValueError):
        build_portfolio_control_tower(h, pd.DataFrame({"Currency":["USD"]}))


def test_limits_must_be_valid():
    h, c = sample()
    with pytest.raises(ValueError):
        build_portfolio_control_tower(h, c, issuer_limit=0)

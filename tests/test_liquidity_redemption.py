import pandas as pd
import pytest

from liquidity_redemption import analyze_liquidity, redemption_summary


def sample():
    return pd.DataFrame([
        {"Symbol":"AAA","Market Value":1_000_000,"Average Daily Value":500_000,"Spread bps":10,"Asset Class":"Equity"},
        {"Symbol":"BBB","Market Value":2_000_000,"Average Daily Value":1_000_000,"Spread bps":20,"Asset Class":"Bond"},
    ])


def test_capacity_and_days():
    out = analyze_liquidity(sample(), .1, .5, 2, 25, 5)
    assert out.loc[0, "Daily Liquidation Capacity"] == pytest.approx(25_000)
    assert out.loc[0, "Estimated Liquidation Days"] == pytest.approx(40)


def test_redemption_gap_and_coverage():
    out = analyze_liquidity(sample(), .1, .5, 2, 25, 5)
    summary = redemption_summary(out, 100_000, 5)
    assert summary["liquidation_capacity"] == pytest.approx(375_000)
    assert summary["funding_gap"] == 0
    assert summary["coverage"] > 1


def test_reject_invalid_inputs():
    with pytest.raises(ValueError):
        analyze_liquidity(sample(), 0, .5, 2, 25, 5)
    bad = sample()
    bad.loc[0, "Average Daily Value"] = 0
    with pytest.raises(ValueError):
        analyze_liquidity(bad)


def test_duplicate_symbol_rejected():
    bad = pd.concat([sample(), sample().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        analyze_liquidity(bad)


def test_liquidity_rejects_boolean_inputs_and_duplicate_columns():
    bad = sample(); bad["Market Value"] = bad["Market Value"].astype(object); bad.loc[0, "Market Value"] = True
    with pytest.raises(ValueError, match="boolean"):
        analyze_liquidity(bad)
    with pytest.raises(ValueError, match="boolean"):
        analyze_liquidity(sample(), participation_rate=True)
    duplicate = pd.DataFrame([[1, 2, 3, 4, 5]], columns=["Symbol", "Symbol", "Average Daily Value", "Spread bps", "Asset Class"])
    with pytest.raises(ValueError, match="unique"):
        analyze_liquidity(duplicate)


def test_liquidity_rejects_derived_overflow():
    huge = sample().astype({"Market Value": float, "Average Daily Value": float})
    huge.loc[0, "Market Value"] = 1e308
    huge.loc[0, "Average Daily Value"] = 1e308
    with pytest.raises(ValueError, match="overflowed"):
        analyze_liquidity(huge)

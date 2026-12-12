import numpy as np
import pandas as pd
import pytest

from cds_credit_derivatives import cds_portfolio, cds_survival_curve, cds_valuation, sample_cds_positions


def test_survival_curve_is_monotonic_and_starts_at_one():
    curve = cds_survival_curve(0.03, 5)
    assert curve.iloc[0]["survival_probability"] == pytest.approx(1.0)
    assert curve["survival_probability"].is_monotonic_decreasing


def test_zero_hazard_has_zero_par_spread_and_default_probability():
    value = cds_valuation(1_000_000, 5, 0.01, 0.0)
    assert value["par_spread_bps"] == pytest.approx(0.0)
    assert value["default_probability_to_maturity"] == pytest.approx(0.0)


def test_par_spread_increases_with_hazard_and_decreases_with_recovery():
    low = cds_valuation(1_000_000, 5, 0.01, 0.01, 0.4)
    high = cds_valuation(1_000_000, 5, 0.01, 0.04, 0.4)
    recovery = cds_valuation(1_000_000, 5, 0.01, 0.04, 0.6)
    assert high["par_spread_bps"] > low["par_spread_bps"]
    assert recovery["par_spread_bps"] < high["par_spread_bps"]


def test_upfront_sign_and_dv01_scale_with_notional():
    buyer = cds_valuation(1_000_000, 5, 0.005, 0.03)
    bigger = cds_valuation(2_000_000, 5, 0.005, 0.03)
    assert buyer["buyer_upfront"] > 0
    assert bigger["buyer_upfront"] == pytest.approx(2 * buyer["buyer_upfront"])
    assert bigger["spread_dv01"] == pytest.approx(2 * buyer["spread_dv01"])


def test_portfolio_directional_aggregation():
    detail, summary = cds_portfolio(sample_cds_positions())
    assert len(detail) == 2
    assert summary["gross_notional"] == pytest.approx(15_000_000)
    assert np.isfinite(summary["net_spread_dv01"])


def test_portfolio_rejects_invalid_direction():
    positions = pd.DataFrame([{"trade_id":"X","direction":"LONG","notional":1e6,"maturity":5,"coupon_rate":.01,"hazard_rate":.02,"recovery_rate":.4}])
    with pytest.raises(ValueError):
        cds_portfolio(positions)

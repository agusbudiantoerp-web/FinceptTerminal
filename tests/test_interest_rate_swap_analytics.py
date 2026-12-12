import pandas as pd
import pytest

from interest_rate_swap_analytics import price_vanilla_swap, swap_curve_scenarios


CURVE = pd.DataFrame({"tenor_years":[0.25,0.5,1,2,3,5,7,10,20,30],
                      "zero_rate":[0.04,0.041,0.042,0.043,0.044,0.045,0.046,0.047,0.048,0.049]})


def test_par_swap_rate_prices_at_near_zero_npv():
    _, first = price_vanilla_swap(CURVE, "2026-12-12", "2026-12-12", "2031-12-12",
                                  10000000, 0.04, 2, "PAY_FIXED")
    _, par = price_vanilla_swap(CURVE, "2026-12-12", "2026-12-12", "2031-12-12",
                                10000000, first["par_swap_rate"], 2, "PAY_FIXED")
    assert par["npv"] == pytest.approx(0.0, abs=1e-6)


def test_receive_and_pay_fixed_have_opposite_npvs():
    _, payer = price_vanilla_swap(CURVE, "2026-12-12", "2026-12-12", "2031-12-12",
                                  1000000, 0.06, 2, "PAY_FIXED")
    _, receiver = price_vanilla_swap(CURVE, "2026-12-12", "2026-12-12", "2031-12-12",
                                     1000000, 0.06, 2, "RECEIVE_FIXED")
    assert payer["npv"] == pytest.approx(-receiver["npv"])


def test_swap_dv01_is_finite_and_positive_for_payer():
    _, result = price_vanilla_swap(CURVE, "2026-12-12", "2026-12-12", "2031-12-12",
                                   10000000, 0.05, 2, "PAY_FIXED")
    assert result["parallel_curve_dv01"] > 0


def test_curve_scenario_outputs():
    scenarios = swap_curve_scenarios(CURVE, "2026-12-12", "2026-12-12", "2031-12-12",
                                     10000000, 0.05)
    assert len(scenarios) == 4
    assert scenarios.npv.notna().all()


def test_invalid_swap_dates_rejected():
    with pytest.raises(ValueError):
        price_vanilla_swap(CURVE, "2026-12-12", "2027-12-12", "2027-01-12",
                           1000000, 0.05)

import numpy as np
import pytest

from streamlit_app.native_active_management import calculate_active_return_diagnostics


def test_active_return_diagnostics_include_fee_and_relative_drawdown():
    portfolio = np.array([0.002, 0.001, -0.003, 0.004] * 10, dtype=float)
    benchmark = np.array([0.001, 0.001, -0.002, 0.002] * 10, dtype=float)
    result = calculate_active_return_diagnostics(portfolio, benchmark, annual_fee_bps=100)
    assert result["observations"] == 40
    assert result["annualized_net_active_return"] < result["annualized_gross_active_return"]
    assert result["annualized_tracking_error"] >= 0
    assert 0 <= result["net_active_hit_rate"] <= 1
    assert result["maximum_relative_drawdown"] <= 0
    assert result["annual_management_fee_bps"] == 100


def test_active_return_diagnostics_reject_misaligned_or_short_series():
    with pytest.raises(ValueError, match="equally sized"):
        calculate_active_return_diagnostics([0.01] * 30, [0.0] * 29)
    with pytest.raises(ValueError, match="at least 30"):
        calculate_active_return_diagnostics([0.01] * 29, [0.0] * 29)


@pytest.mark.parametrize("fee", [-1, float("nan"), float("inf"), True])
def test_active_return_diagnostics_reject_invalid_fees(fee):
    with pytest.raises(ValueError):
        calculate_active_return_diagnostics([0.01] * 30, [0.0] * 30, annual_fee_bps=fee)


@pytest.mark.parametrize("bad_return", [float("nan"), float("inf"), -1.0])
def test_active_return_diagnostics_reject_invalid_returns(bad_return):
    portfolio = [0.01] * 30
    portfolio[0] = bad_return
    with pytest.raises(ValueError):
        calculate_active_return_diagnostics(portfolio, [0.0] * 30)


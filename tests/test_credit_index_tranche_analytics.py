import numpy as np
import pandas as pd
import pytest

from credit_index_tranche_analytics import sample_tranche_positions, tranche_expected_loss, tranche_portfolio, tranche_sensitivity


def test_expected_tranche_loss_is_bounded_and_consistent():
    v = tranche_expected_loss(125, 0.025, 0.4, 0.2, 0.03, 0.07, 5)
    assert 0 <= v["expected_tranche_loss_fraction"] <= 1
    assert v["expected_tranche_loss_pct_of_pool"] == pytest.approx(v["expected_tranche_loss_pct"] * 0.04)


def test_equity_tranche_has_higher_loss_than_senior_tranche():
    equity = tranche_expected_loss(125, 0.03, 0.4, 0.2, 0.0, 0.03)
    senior = tranche_expected_loss(125, 0.03, 0.4, 0.2, 0.12, 0.22)
    assert equity["expected_tranche_loss_pct"] > senior["expected_tranche_loss_pct"]


def test_correlation_changes_tranche_loss_distribution():
    low = tranche_expected_loss(125, 0.03, 0.4, 0.05, 0.03, 0.07)
    high = tranche_expected_loss(125, 0.03, 0.4, 0.6, 0.03, 0.07)
    assert not np.isclose(low["expected_tranche_loss_pct"], high["expected_tranche_loss_pct"])


def test_higher_pd_increases_expected_tranche_loss():
    low = tranche_expected_loss(100, 0.01, 0.4, 0.2, 0.03, 0.07)
    high = tranche_expected_loss(100, 0.05, 0.4, 0.2, 0.03, 0.07)
    assert high["expected_tranche_loss_pct"] > low["expected_tranche_loss_pct"]


def test_portfolio_signs_and_aggregation():
    detail, summary = tranche_portfolio(sample_tranche_positions())
    assert len(detail) == 2
    assert summary["gross_notional"] == pytest.approx(15_000_000)
    assert detail.iloc[0]["signed_expected_loss_exposure"] > 0
    assert detail.iloc[1]["signed_expected_loss_exposure"] < 0


def test_invalid_attachment_and_direction_rejected():
    with pytest.raises(ValueError):
        tranche_expected_loss(100, 0.02, 0.4, 0.2, 0.1, 0.05)
    positions = sample_tranche_positions()
    positions.loc[0, "direction"] = "LONG"
    with pytest.raises(ValueError):
        tranche_portfolio(positions)

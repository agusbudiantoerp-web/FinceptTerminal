import numpy as np
import pandas as pd
import pytest

from black_litterman import black_litterman_posterior


def sample_inputs():
    rng = np.random.default_rng(2026)
    dates = pd.date_range('2025-01-01', periods=120, freq='B')
    returns = pd.DataFrame(rng.normal([0.0004, 0.0006, 0.0003], [0.01, 0.014, 0.008], size=(120, 3)), index=dates, columns=['AAA', 'BBB', 'CCC'])
    views = pd.DataFrame([
        {'View': 'Growth outperforms', 'Ticker': 'BBB', 'Exposure': 1.0, 'Expected Return %': 12.0, 'Confidence %': 70.0},
        {'View': 'Growth outperforms', 'Ticker': 'AAA', 'Exposure': -1.0, 'Expected Return %': 0.0, 'Confidence %': 70.0},
    ])
    return returns, np.array([0.4, 0.35, 0.25]), views


def test_black_litterman_returns_valid_posterior_and_fully_invested_weights():
    returns, market, views = sample_inputs()
    result = black_litterman_posterior(returns, market, views)
    assert np.isclose(result['weights'].sum(), 1.0)
    assert np.all(result['weights'] >= -1e-9)
    assert np.isfinite(result['posterior_returns']).all()
    assert result['allocation'].shape[0] == 3
    assert result['views'].shape[0] == 1
    assert np.isclose(result['allocation']['Black-Litterman Weight %'].sum(), 100.0)


def test_black_litterman_normalizes_market_weights():
    returns, _, views = sample_inputs()
    result = black_litterman_posterior(returns, [4, 3.5, 2.5], views)
    assert np.isclose(result['market_weights'].sum(), 1.0)


def test_black_litterman_rejects_invalid_confidence_and_unknown_ticker():
    returns, market, views = sample_inputs()
    invalid = views.copy()
    invalid.loc[0, 'Confidence %'] = 100.0
    with pytest.raises(ValueError, match='confidence'):
        black_litterman_posterior(returns, market, invalid)
    unknown = views.copy()
    unknown.loc[0, 'Ticker'] = 'MISSING'
    with pytest.raises(ValueError, match='not in the return dataset'):
        black_litterman_posterior(returns, market, unknown)


def test_black_litterman_requires_sixty_clean_observations():
    returns, market, views = sample_inputs()
    returns.iloc[:70, 0] = np.nan
    with pytest.raises(ValueError, match='60 complete aligned'):
        black_litterman_posterior(returns, market, views)


def test_black_litterman_rejects_duplicate_view_exposure():
    returns, market, views = sample_inputs()
    duplicate = pd.concat([views, views.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='Duplicate ticker exposure'):
        black_litterman_posterior(returns, market, duplicate)

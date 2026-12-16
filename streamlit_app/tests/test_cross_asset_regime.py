from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cross_asset_regime import build_cross_asset_snapshot


def test_macro_rows_are_normalized():
    macro = pd.DataFrame([
        {"Country": "Indonesia", "Indicator": "GDP growth (%)", "Year": 2024, "Value": 5.0},
        {"Country": "Indonesia", "Indicator": "GDP growth (%)", "Year": 2025, "Value": 5.1},
    ])
    result = build_cross_asset_snapshot(macro, pd.DataFrame(), pd.DataFrame())
    assert result.iloc[0]["Latest"] == 5.1
    assert result.iloc[0]["Change"] == pytest.approx(0.1)


def test_fx_rows_use_existing_metrics():
    fx = pd.DataFrame({"USD/IDR": [15000.0, 15100.0, 15200.0]},
                      index=pd.date_range("2026-01-01", periods=3))
    result = build_cross_asset_snapshot(pd.DataFrame(), fx, pd.DataFrame())
    assert result.iloc[0]["Asset Class"] == "FX"
    assert np.isfinite(result.iloc[0]["Change"])


def test_rates_rows_use_curve_snapshot():
    rates = pd.DataFrame({"2Y": [4.0, 4.1], "10Y": [4.2, 4.3]},
                         index=pd.date_range("2026-01-01", periods=2))
    result = build_cross_asset_snapshot(pd.DataFrame(), pd.DataFrame(), rates)
    assert set(result["Asset Class"]) == {"Rates"}
    assert len(result) == 2


def test_empty_sources_return_empty_schema():
    result = build_cross_asset_snapshot(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    assert list(result.columns) == ["Asset Class", "Market", "Indicator", "Latest", "Change", "Observation"]
    assert result.empty


def test_invalid_macro_schema_rejected():
    with pytest.raises(ValueError, match="Macro panel"):
        build_cross_asset_snapshot(pd.DataFrame({"Value": [1]}), pd.DataFrame(), pd.DataFrame())


def test_nonfinite_fx_values_do_not_leak():
    fx = pd.DataFrame({"USD/IDR": [15000.0, np.inf, 15200.0]},
                      index=pd.date_range("2026-01-01", periods=3))
    result = build_cross_asset_snapshot(pd.DataFrame(), fx, pd.DataFrame())
    assert np.isfinite(result["Latest"]).all()


def test_fx_rates_transmission_matrix_aligns_without_forward_fill():
    from cross_asset_regime import build_cross_asset_transmission_matrix
    index = pd.date_range("2026-01-01", periods=30)
    increments = np.linspace(0.0005, 0.0020, 30)
    fx = pd.DataFrame({"USD/IDR": 15000 * np.cumprod(1 + increments),
                       "EUR/USD": 1.1 * np.cumprod(1 - increments)}, index=index)
    rates = pd.DataFrame({"10Y": 4.0 + np.cumsum(increments * 10)}, index=index)
    result = build_cross_asset_transmission_matrix(fx, rates, min_observations=20)
    assert result.shape == (3, 3)
    assert result.loc["FX: USD/IDR return (%)", "Rates: 10Y change (bps)"] > 0.9


def test_fx_rates_transmission_requires_sufficient_aligned_history():
    from cross_asset_regime import build_cross_asset_transmission_matrix
    index = pd.date_range("2026-01-01", periods=10)
    fx = pd.DataFrame({"USD/IDR": np.linspace(15000, 15100, 10)}, index=index)
    rates = pd.DataFrame({"10Y": np.linspace(4.0, 4.1, 10)}, index=index)
    assert build_cross_asset_transmission_matrix(fx, rates, min_observations=20).empty
    with pytest.raises(ValueError, match="min_observations"):
        build_cross_asset_transmission_matrix(fx, rates, min_observations=2)

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from market_data_warehouse import ingest_bars, normalize_ohlcv
from performance_attribution import build_warehouse_performance_attribution


def _seed_warehouse(path, symbols=("AAA", "BBB", "IDX"), rows=75):
    dates = pd.date_range("2025-01-01", periods=rows, freq="B", tz="UTC")
    for offset, symbol in enumerate(symbols):
        close = 100.0 * np.cumprod(1.0 + 0.0005 + (offset + 1) * 0.0001 * np.sin(np.arange(rows) / 4))
        frame = pd.DataFrame({
            "Date": dates,
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": 1000.0,
        })
        normalized = normalize_ohlcv(frame, symbol, "1d", "TEST")
        ingest_bars(normalized, str(path))


def test_warehouse_performance_attribution_builds_aligned_nav_and_contributions(tmp_path):
    path = tmp_path / "warehouse.sqlite3"
    _seed_warehouse(path)

    nav, detail, summary = build_warehouse_performance_attribution(
        ["AAA", "BBB"], "IDX", path=str(path), min_observations=60
    )

    assert len(nav) == 74
    assert {"Date", "Portfolio NAV", "Benchmark NAV"}.issubset(nav.columns)
    assert detail.groupby("Date")["Weight"].sum().between(0.999999, 1.000001).all()
    assert set(summary["Symbol"]) == {"AAA", "BBB"}
    assert np.isfinite(nav[["Portfolio NAV", "Benchmark NAV"]].to_numpy()).all()
    assert (nav[["Portfolio NAV", "Benchmark NAV"]] > 0).all().all()


def test_warehouse_performance_attribution_rejects_boolean_weights(tmp_path):
    path = tmp_path / "warehouse.sqlite3"
    _seed_warehouse(path)
    with pytest.raises(ValueError, match="not boolean"):
        build_warehouse_performance_attribution(
            ["AAA", "BBB"], "IDX", weights={"AAA": True, "BBB": 0.0},
            path=str(path), min_observations=60,
        )


def test_warehouse_performance_attribution_requires_distinct_benchmark(tmp_path):
    path = tmp_path / "warehouse.sqlite3"
    _seed_warehouse(path)
    with pytest.raises(ValueError, match="separate"):
        build_warehouse_performance_attribution(
            ["AAA", "BBB"], "AAA", path=str(path), min_observations=60
        )


def test_warehouse_performance_attribution_rejects_insufficient_common_history(tmp_path):
    path = tmp_path / "warehouse.sqlite3"
    _seed_warehouse(path, rows=20)
    with pytest.raises(ValueError, match="synchronized return observations"):
        build_warehouse_performance_attribution(
            ["AAA", "BBB"], "IDX", path=str(path), min_observations=60
        )


def test_warehouse_performance_attribution_rejects_missing_instrument(tmp_path):
    path = tmp_path / "warehouse.sqlite3"
    _seed_warehouse(path, symbols=("AAA", "IDX"))
    with pytest.raises(ValueError, match="missing selected instruments"):
        build_warehouse_performance_attribution(
            ["AAA", "BBB"], "IDX", path=str(path), min_observations=2
        )

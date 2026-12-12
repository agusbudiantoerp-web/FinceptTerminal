import pandas as pd
import pytest
from data_sources import connector_health_grade, profile_market_data


def test_quality_profile_flags_duplicates_invalid_prices_and_ohlc():
    frame=pd.DataFrame({
        "timestamp":["2026-01-01","2026-01-01","2026-01-02","bad"],
        "close":[100,101,0,102],
        "low":[99,99,1,101],
        "high":[101,102,2,103],
    })
    metrics,annotated=profile_market_data(frame)
    assert metrics["rows"]==4
    assert metrics["duplicate_timestamp_rows"]==2
    assert metrics["invalid_prices"]==1
    assert metrics["invalid_timestamps"]==1
    assert "duplicate_timestamp" in annotated.loc[0,"quality_flags"]
    assert "invalid_or_nonpositive_close" in annotated.loc[2,"quality_flags"]


def test_quality_profile_requires_timestamp_and_close():
    with pytest.raises(ValueError):
        profile_market_data(pd.DataFrame({"symbol":["ABC"],"volume":[100]}))


def test_quality_profile_rejects_empty_input():
    with pytest.raises(ValueError):
        profile_market_data(pd.DataFrame())


def test_quality_profile_detects_large_gap_and_return_outlier():
    frame=pd.DataFrame({
        "date":["2026-01-01","2026-01-02","2026-01-20","2026-01-21"],
        "close":[100,101,140,141],
    })
    metrics,annotated=profile_market_data(frame)
    assert metrics["large_gap_count"]>=1
    assert metrics["return_outliers_over_25pct"]==1


def test_connector_health_grade():
    assert connector_health_grade({"checks":0,"passed":0})=="NOT TESTED"
    assert connector_health_grade({"checks":2,"passed":2})=="HEALTHY"
    assert connector_health_grade({"checks":2,"passed":1})=="DEGRADED"
    assert connector_health_grade({"checks":2,"passed":0})=="UNAVAILABLE"

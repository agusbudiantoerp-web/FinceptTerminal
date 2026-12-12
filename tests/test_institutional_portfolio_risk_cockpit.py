import pandas as pd
import pytest
from institutional_portfolio_risk_cockpit import normalize_performance_history, calculate_performance_risk


def sample():
    return pd.DataFrame({"Date":["2026-01-01","2026-01-02","2026-01-03","2026-01-04"],
                         "NAV":[100,110,99,108], "Benchmark NAV":[100,105,102,106]})


def test_metrics_and_benchmark():
    result = calculate_performance_risk(sample(), 252)
    assert result["observations"] == 3
    assert result["total_return"] == pytest.approx(0.08)
    assert result["max_drawdown"] == pytest.approx(-0.1)
    assert "benchmark_beta" in result


def test_rejects_duplicate_dates():
    data = sample()
    data.loc[1, "Date"] = data.loc[0, "Date"]
    with pytest.raises(ValueError, match="duplikat"):
        normalize_performance_history(data)


def test_rejects_non_positive_nav():
    data = sample()
    data.loc[2, "NAV"] = 0
    with pytest.raises(ValueError, match="positif"):
        calculate_performance_risk(data)


def test_rejects_invalid_risk_free_rate():
    data = sample()
    data["Risk Free Rate"] = [0.05, 1.2, 0.05, 0.05]
    with pytest.raises(ValueError, match="Risk Free Rate"):
        calculate_performance_risk(data)

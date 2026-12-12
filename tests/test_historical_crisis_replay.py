import pandas as pd
import pytest
from historical_crisis_replay import normalize_return_history, replay_historical_crises


def sample():
    dates = pd.date_range("2026-01-01", periods=40, freq="B")
    return pd.DataFrame({"Date": dates, "EQ": [0.01]*15 + [-0.05]*5 + [0.008]*20,
                         "BOND": [0.002]*40})


def test_replay_and_reverse_stress():
    result = replay_historical_crises(sample(), {"EQ": 0.6, "BOND": 0.4}, 5, 5, 15)
    assert result["worst_window_return"] < 0
    assert result["reverse_stress_reachable"]
    assert result["reverse_stress"]["Contribution to Target Loss (pp)"].sum() == pytest.approx(15)


def test_weights_are_normalized():
    result = replay_historical_crises(sample(), {"EQ": 60, "BOND": 40}, 5)
    assert result["weights"].sum() == pytest.approx(1)


def test_duplicate_dates_rejected():
    data = sample()
    data.loc[1, "Date"] = data.loc[0, "Date"]
    with pytest.raises(ValueError, match="unik"):
        normalize_return_history(data)


def test_missing_weights_rejected():
    with pytest.raises(ValueError, match="tepat"):
        replay_historical_crises(sample(), {"EQ": 1}, 5)

from datetime import date

import pandas as pd
import pytest

from institutional_fx_attribution import build_fx_attribution


def sample():
    return pd.DataFrame([{
        "Symbol": "AAPL", "Currency": "USD", "Quantity": 10,
        "Cost per Unit (Local)": 100, "Current Price (Local)": 110,
        "Acquisition FX to Base": 15000, "Current FX to Base": 16000,
        "Acquisition Date": "2026-01-02", "Price Date": "2026-12-12",
        "FX Date": "2026-12-12",
    }])


def test_price_fx_decomposition_reconciles_exactly():
    result = build_fx_attribution(sample(), date(2026, 12, 12))
    row = result["positions"].iloc[0]
    assert row["Local Price P&L (Base)"] == 1_500_000
    assert row["FX P&L (Base)"] == 1_100_000
    assert row["Total P&L (Base)"] == 2_600_000
    assert abs(row["Attribution Check"]) < 1e-7
    assert result["summary"]["total_return_pct"] == pytest.approx(2600000 / 15000000 * 100)


def test_fx_only_move_has_zero_local_price_pnl():
    frame = sample()
    frame["Current Price (Local)"] = 100
    result = build_fx_attribution(frame, date(2026, 12, 12))
    assert result["summary"]["price_pnl"] == 0
    assert result["summary"]["fx_pnl"] == 1_000_000


def test_rejects_invalid_rates_and_future_dates():
    frame = sample()
    frame["Current FX to Base"] = 0
    with pytest.raises(ValueError, match="FX rate"):
        build_fx_attribution(frame, date(2026, 12, 12))
    frame = sample()
    frame["FX Date"] = "2026-12-13"
    with pytest.raises(ValueError, match="setelah"):
        build_fx_attribution(frame, date(2026, 12, 12))


def test_stale_marks_are_flagged():
    frame = sample()
    frame["Price Date"] = "2026-12-01"
    frame["FX Date"] = "2026-12-10"
    result = build_fx_attribution(frame, date(2026, 12, 12), max_age_days=3)
    assert result["summary"]["stale_price_count"] == 1
    assert result["summary"]["stale_fx_count"] == 0


@pytest.mark.parametrize("column", [
    "Quantity", "Cost per Unit (Local)", "Current Price (Local)",
    "Acquisition FX to Base", "Current FX to Base",
])
def test_boolean_numeric_inputs_are_rejected(column):
    frame = sample()
    frame[column] = True
    with pytest.raises(ValueError, match="boolean"):
        build_fx_attribution(frame, date(2026, 12, 12))


def test_rejects_invalid_dataframe_and_age_arguments():
    with pytest.raises(ValueError, match="DataFrame"):
        build_fx_attribution(None, date(2026, 12, 12))
    with pytest.raises(ValueError, match="integer"):
        build_fx_attribution(sample(), date(2026, 12, 12), True)
    with pytest.raises(ValueError, match="date"):
        build_fx_attribution(sample(), "2026-12-12")


def test_arithmetic_overflow_is_rejected():
    frame = sample()
    frame["Quantity"] = 1e308
    frame["Cost per Unit (Local)"] = 1e308
    with pytest.raises(ValueError, match="overflow|non-finite"):
        build_fx_attribution(frame, date(2026, 12, 12))

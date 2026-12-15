import pandas as pd
import pytest

from collateral_intraday_control import (
    analyze_intraday_cash_control,
    optimize_collateral_allocation,
)


def test_collateral_allocation_respects_haircut_deadline_and_currency_silos():
    assets = pd.DataFrame([
        {"Entity":"A","Currency":"USD","Asset ID":"UST","Asset Class":"Govt","Market Value":1000,"Haircut %":10,"Transfer Cost bps":1,"Available At":"2026-01-01 08:00","Encumbered":"No","Eligible":"Yes"},
        {"Entity":"A","Currency":"USD","Asset ID":"LATE","Asset Class":"Govt","Market Value":500,"Haircut %":0,"Transfer Cost bps":0,"Available At":"2026-01-01 12:00","Encumbered":"No","Eligible":"Yes"},
        {"Entity":"A","Currency":"IDR","Asset ID":"IDR-1","Asset Class":"Govt","Market Value":10000,"Haircut %":0,"Transfer Cost bps":0,"Available At":"2026-01-01 08:00","Encumbered":"No","Eligible":"Yes"},
        {"Entity":"A","Currency":"USD","Asset ID":"ENC","Asset Class":"Govt","Market Value":900,"Haircut %":0,"Transfer Cost bps":0,"Available At":"2026-01-01 08:00","Encumbered":"Yes","Eligible":"Yes"},
    ])
    calls = pd.DataFrame([
        {"Entity":"A","Currency":"USD","Margin Call ID":"M1","Deadline":"2026-01-01 10:00","Required Credit":1000},
        {"Entity":"A","Currency":"IDR","Margin Call ID":"M2","Deadline":"2026-01-01 10:00","Required Credit":1000},
    ])
    result = optimize_collateral_allocation(assets, calls)
    usd = result["margin_calls"].set_index("Margin Call ID").loc["M1"]
    idr = result["margin_calls"].set_index("Margin Call ID").loc["M2"]
    assert usd["Allocated Credit"] == pytest.approx(900)
    assert usd["Unfunded Margin Gap"] == pytest.approx(100)
    assert idr["Allocated Credit"] == pytest.approx(1000)
    assert set(result["allocations"]["Asset ID"]) == {"UST", "IDR-1"}
    assert result["allocations"].loc[result["allocations"]["Asset ID"].eq("UST"), "Allocated Market Value"].iloc[0] == pytest.approx(1000)


def test_collateral_assets_cannot_be_double_allocated_across_calls():
    assets = pd.DataFrame([{"Entity":"A","Currency":"USD","Asset ID":"BOND","Asset Class":"Bond","Market Value":100,"Haircut %":0,"Transfer Cost bps":2,"Available At":"2026-01-01","Encumbered":"No","Eligible":"Yes"}])
    calls = pd.DataFrame([
        {"Entity":"A","Currency":"USD","Margin Call ID":"M1","Deadline":"2026-01-01 09:00","Required Credit":80},
        {"Entity":"A","Currency":"USD","Margin Call ID":"M2","Deadline":"2026-01-01 10:00","Required Credit":80},
    ])
    result = optimize_collateral_allocation(assets, calls)
    assert result["total_allocated"] == pytest.approx(100)
    assert result["total_gap"] == pytest.approx(60)
    assert result["allocations"]["Allocated Credit"].sum() <= 100


def test_intraday_ladder_tracks_minimum_cash_cutoff_and_currency_separately():
    events = pd.DataFrame([
        {"Entity":"A","Currency":"USD","Event ID":"E1","Timestamp":"2026-01-01 09:00","Direction":"OUTFLOW","Amount":150,"Cutoff":"2026-01-01 12:00"},
        {"Entity":"A","Currency":"USD","Event ID":"E2","Timestamp":"2026-01-01 13:00","Direction":"INFLOW","Amount":100,"Cutoff":"2026-01-01 12:00"},
        {"Entity":"A","Currency":"IDR","Event ID":"E3","Timestamp":"2026-01-01 10:00","Direction":"OUTFLOW","Amount":50,"Cutoff":"2026-01-01 12:00"},
    ])
    opening = pd.DataFrame([
        {"Entity":"A","Currency":"USD","Opening Cash":100},
        {"Entity":"A","Currency":"IDR","Opening Cash":1000},
    ])
    result = analyze_intraday_cash_control(events, opening)
    usd = result["summary"].set_index("Currency").loc["USD"]
    idr = result["summary"].set_index("Currency").loc["IDR"]
    assert usd["Minimum Intraday Cash"] == pytest.approx(-50)
    assert usd["Events After Cutoff"] == 1
    assert bool(usd["Negative Balance Breach"])
    assert idr["Ending Cash"] == pytest.approx(950)
    assert result["cutoff_breach_count"] == 1


def test_intraday_rejects_duplicate_event_ids_and_missing_opening_balance():
    events = pd.DataFrame([
        {"Entity":"A","Currency":"USD","Event ID":"E1","Timestamp":"2026-01-01 09:00","Direction":"OUTFLOW","Amount":1,"Cutoff":"2026-01-01 12:00"},
        {"Entity":"A","Currency":"USD","Event ID":"E1","Timestamp":"2026-01-01 10:00","Direction":"INFLOW","Amount":1,"Cutoff":"2026-01-01 12:00"},
    ])
    opening = pd.DataFrame([{"Entity":"A","Currency":"USD","Opening Cash":100}])
    with pytest.raises(ValueError, match="unique"):
        analyze_intraday_cash_control(events, opening)
    events = events.iloc[:1].copy()
    opening = pd.DataFrame([{"Entity":"A","Currency":"IDR","Opening Cash":100}])
    with pytest.raises(ValueError, match="opening balance"):
        analyze_intraday_cash_control(events, opening)

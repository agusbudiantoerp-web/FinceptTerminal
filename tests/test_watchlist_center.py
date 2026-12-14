import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
from watchlist_center import (
    add_symbol, remove_symbol, get_watchlist, add_price_alert,
    remove_price_alert, get_price_alerts, evaluate_price_alerts, get_alert_history,
    import_watchlist_csv, set_price_alert_enabled, build_watchlist_performance,
)


def test_watchlist_add_normalizes_and_prevents_duplicates(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    assert add_symbol(" bbca.jk ", "IDX", "Bank", db)
    assert not add_symbol("BBCA.JK", "IDX", "duplicate", db)
    items = get_watchlist(db)
    assert items.iloc[0]["Symbol"] == "BBCA.JK"
    assert items.iloc[0]["Group"] == "IDX"


def test_watchlist_rejects_invalid_symbols_and_notes(tmp_path):
    with pytest.raises(ValueError):
        add_symbol("BAD SYMBOL", db_path=tmp_path / "db.sqlite3")
    with pytest.raises(ValueError):
        add_symbol("A", notes="x" * 501, db_path=tmp_path / "db.sqlite3")


def test_price_alert_only_records_threshold_crossing_once_per_transition(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    add_symbol("BBCA.JK", db_path=db)
    alert_id = add_price_alert("BBCA.JK", "ABOVE", 100, db)
    assert alert_id > 0
    first = evaluate_price_alerts({"BBCA.JK": 101}, db)
    assert first.empty  # first quote establishes a baseline
    repeated = evaluate_price_alerts({"BBCA.JK": 105}, db)
    assert repeated.empty
    evaluate_price_alerts({"BBCA.JK": 98}, db)
    crossed_again = evaluate_price_alerts({"BBCA.JK": 102}, db)
    assert len(crossed_again) == 1
    assert len(get_alert_history(db_path=db)) == 1


def test_below_alert_and_invalid_price_inputs(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    add_symbol("SPY", db_path=db)
    add_price_alert("SPY", "BELOW", 500, db)
    first = evaluate_price_alerts({"SPY": 499, "BAD": np.nan}, db)
    assert first.empty  # first quote establishes a baseline
    evaluate_price_alerts({"SPY": 501}, db)
    events = evaluate_price_alerts({"SPY": 499}, db)
    assert len(events) == 1
    with pytest.raises(ValueError):
        add_price_alert("MISSING", "ABOVE", 1, db)
    with pytest.raises(ValueError):
        add_price_alert("SPY", "SIDEWAYS", 1, db)


def test_removing_symbol_cascades_alerts_and_history(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    add_symbol("TLKM.JK", db_path=db)
    alert_id = add_price_alert("TLKM.JK", "BELOW", 1000, db)
    evaluate_price_alerts({"TLKM.JK": 900}, db)
    assert remove_symbol("TLKM.JK", db)
    assert get_watchlist(db).empty
    assert get_price_alerts(db).empty
    assert get_alert_history(db_path=db).empty
    assert not remove_price_alert(alert_id, db)


def test_bulk_import_normalizes_groups_and_skips_duplicates(tmp_path):
    db=tmp_path/"watchlist.sqlite3"
    frame=pd.DataFrame([
        {"Symbol":" bbca.jk ","Group":"IDX","Notes":"Bank"},
        {"Symbol":"AAPL","Group":"US","Notes":"Tech"},
        {"Symbol":"BBCA.JK","Group":"IDX","Notes":"Duplicate"},
        {"Symbol":"","Group":"IDX","Notes":"Blank"},
    ])
    result=import_watchlist_csv(frame,db)
    assert result=={"added":2,"skipped":2}
    items=get_watchlist(db)
    assert set(items["Symbol"])=={"BBCA.JK","AAPL"}
    assert set(items["Group"])=={"IDX","US"}


def test_bulk_import_requires_symbol_column(tmp_path):
    with pytest.raises(ValueError):
        import_watchlist_csv(pd.DataFrame({"Ticker":["AAPL"]}),tmp_path/"db.sqlite3")


def test_alert_can_be_disabled_and_reenabled(tmp_path):
    db=tmp_path/"watchlist.sqlite3"
    add_symbol("BBCA.JK",db_path=db)
    alert_id=add_price_alert("BBCA.JK","ABOVE",100,db)
    assert set_price_alert_enabled(alert_id,False,db)
    assert int(get_price_alerts(db).iloc[0]["Enabled"])==0
    assert evaluate_price_alerts({"BBCA.JK":110},db).empty
    assert set_price_alert_enabled(alert_id,True,db)
    assert evaluate_price_alerts({"BBCA.JK":110},db).empty  # re-enable resets baseline
    evaluate_price_alerts({"BBCA.JK":90},db)
    assert len(evaluate_price_alerts({"BBCA.JK":110},db))==1
    assert not set_price_alert_enabled(99999,True,db)


def test_bulk_import_is_atomic_when_later_row_is_invalid(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    frame = pd.DataFrame({"Symbol": ["AAPL", "BAD SYMBOL"], "Group": ["US", "IDX"]})
    with pytest.raises(ValueError, match="Invalid ticker"):
        import_watchlist_csv(frame, db)
    assert get_watchlist(db).empty


def test_bulk_import_rejects_ambiguous_columns_and_oversized_file(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    duplicate = pd.DataFrame([["AAPL", "MSFT"]], columns=["Symbol", " symbol "])
    with pytest.raises(ValueError, match="ambiguous"):
        import_watchlist_csv(duplicate, db)
    with pytest.raises(ValueError, match="10,000"):
        import_watchlist_csv(pd.DataFrame({"Symbol": ["AAPL"] * 10001}), db)


@pytest.mark.parametrize("symbol", ["BAD SYMBOL", "AAPL;DROP", "../AAPL", "AAPL/US", ""])
def test_add_symbol_rejects_unsafe_ticker_characters(tmp_path, symbol):
    with pytest.raises(ValueError):
        add_symbol(symbol, db_path=tmp_path / "watchlist.sqlite3")


@pytest.mark.parametrize("threshold", [True, False, float("nan"), float("inf"), 0, -1, "not-a-number"])
def test_alert_threshold_rejects_boolean_and_invalid_numbers(tmp_path, threshold):
    db = tmp_path / "watchlist.sqlite3"
    add_symbol("AAPL", db_path=db)
    with pytest.raises(ValueError):
        add_price_alert("AAPL", "ABOVE", threshold, db)


def test_boolean_quote_is_ignored_and_does_not_set_alert_baseline(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    add_symbol("AAPL", db_path=db)
    add_price_alert("AAPL", "ABOVE", 100, db)
    assert evaluate_price_alerts({"AAPL": True}, db).empty
    assert evaluate_price_alerts({"AAPL": 90}, db).empty
    assert len(evaluate_price_alerts({"AAPL": 110}, db)) == 1


def test_alert_history_limit_is_strictly_bounded(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    with pytest.raises(ValueError):
        get_alert_history(limit=True, db_path=db)
    with pytest.raises(ValueError):
        get_alert_history(limit=1001, db_path=db)


def test_alert_toggle_rejects_non_boolean_state(tmp_path):
    db = tmp_path / "watchlist.sqlite3"
    add_symbol("AAPL", db_path=db)
    alert_id = add_price_alert("AAPL", "ABOVE", 100, db)
    with pytest.raises(ValueError):
        set_price_alert_enabled(alert_id, "false", db)
    with pytest.raises(ValueError):
        set_price_alert_enabled(True, True, db)


def test_watchlist_performance_calculates_returns_volatility_drawdown_and_trend():
    index = pd.bdate_range("2025-01-01", periods=280)
    prices = pd.Series(np.linspace(100.0, 200.0, 280), index=index)
    result = build_watchlist_performance({"bbca.jk": prices})
    row = result.iloc[0]
    assert row["Symbol"] == "BBCA.JK"
    assert row["1M Return %"] > 0
    assert row["3M Return %"] > 0
    assert row["Annualized Volatility %"] > 0
    assert row["Maximum Drawdown %"] == pytest.approx(0.0)
    assert bool(row["Above MA20"])
    assert bool(row["Above MA50"])
    assert int(row["Observations"]) == 280


def test_watchlist_performance_detects_peak_to_trough_drawdown():
    index = pd.bdate_range("2025-01-01", periods=280)
    values = np.concatenate([np.linspace(100.0, 200.0, 140), np.linspace(200.0, 120.0, 140)])
    result = build_watchlist_performance({"TEST": pd.Series(values, index=index)})
    assert result.iloc[0]["Maximum Drawdown %"] < -35.0


def test_watchlist_performance_marks_insufficient_history_as_missing():
    index = pd.bdate_range("2025-01-01", periods=100)
    prices = pd.Series(np.linspace(100.0, 120.0, 100), index=index)
    result = build_watchlist_performance({"SHORT": prices})
    assert np.isnan(result.iloc[0]["Distance to 1Y High %"])
    assert result.iloc[0]["Above MA50"] is None
    assert np.isnan(result.iloc[0]["1M Return %"])


def test_watchlist_performance_relative_return_uses_aligned_benchmark():
    index = pd.bdate_range("2025-01-01", periods=80)
    asset = pd.Series(np.linspace(100.0, 130.0, 80), index=index)
    benchmark = pd.Series(np.linspace(100.0, 110.0, 80), index=index)
    result = build_watchlist_performance({"ASSET": asset}, benchmark)
    assert result.iloc[0]["Relative Return vs Benchmark %"] > 0


def test_watchlist_performance_rejects_empty_or_invalid_histories():
    with pytest.raises(ValueError, match="at least one"):
        build_watchlist_performance({})
    with pytest.raises(ValueError, match="No symbols"):
        build_watchlist_performance({"BAD": pd.Series([0.0, np.nan])})


def test_watchlist_performance_filters_invalid_prices_and_ranks_symbols():
    index = pd.date_range("2026-01-01", periods=30)
    rising = pd.Series(np.linspace(100.0, 130.0, 30), index=index)
    rising.iloc[10] = np.inf
    falling = pd.Series(np.linspace(130.0, 90.0, 30), index=index)
    result = build_watchlist_performance({"DOWN": falling, "UP": rising})
    assert result.iloc[0]["Symbol"] == "UP"
    assert int(result.loc[result["Symbol"] == "UP", "Observations"].iloc[0]) == 3

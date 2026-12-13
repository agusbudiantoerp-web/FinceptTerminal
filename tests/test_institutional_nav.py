from datetime import date
import sqlite3

import pandas as pd
import pytest

from institutional_nav import build_nav_snapshot, save_nav_snapshot, load_nav_history


def marks():
    return pd.DataFrame([
        {"Symbol": "BBCA", "Price": 9500, "Currency": "IDR", "Valuation Date": "2026-12-12"},
        {"Symbol": "TLKM", "Price": 3000, "Currency": "IDR", "Valuation Date": "2026-12-12"},
    ])


def account():
    return {"account_id": "A1", "account_name": "Test", "currency": "IDR"}


def positions():
    return [
        {"symbol": "BBCA", "quantity": 10, "average_cost": 9000},
        {"symbol": "TLKM", "quantity": 20, "average_cost": 2800},
    ]


def test_nav_snapshot_and_weights_are_calculated_without_mutating_ledger():
    result = build_nav_snapshot(account(), positions(), 100000, marks(), date(2026, 12, 12))
    assert result["market_value"] == 155000
    assert result["nav"] == 255000
    assert result["unrealized_pnl"] == 9000
    assert round(result["positions"]["Weight (%)"].sum(), 6) == round(155000 / 255000 * 100, 6)


def test_missing_price_mark_and_currency_mismatch_are_rejected():
    with pytest.raises(ValueError, match="belum tersedia"):
        build_nav_snapshot(account(), positions(), 100000, marks().iloc[:1], date(2026, 12, 12))
    wrong = marks()
    wrong.loc[0, "Currency"] = "USD"
    with pytest.raises(ValueError, match="berbeda"):
        build_nav_snapshot(account(), positions(), 100000, wrong, date(2026, 12, 12))


def test_future_invalid_and_duplicate_marks_are_rejected():
    future = marks()
    future.loc[0, "Valuation Date"] = "2026-12-13"
    with pytest.raises(ValueError, match="setelah"):
        build_nav_snapshot(account(), positions(), 100000, future, date(2026, 12, 12))
    duplicate = pd.concat([marks(), marks().iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="satu price mark"):
        build_nav_snapshot(account(), positions(), 100000, duplicate, date(2026, 12, 12))


def test_stale_marks_and_snapshot_history_are_persisted_idempotently(tmp_path):
    old = marks()
    old["Valuation Date"] = "2026-12-01"
    result = build_nav_snapshot(account(), positions(), 100000, old, date(2026, 12, 12), 3)
    assert result["stale_mark_count"] == 2
    path = tmp_path / "nav.sqlite3"
    save_nav_snapshot(result, path)
    save_nav_snapshot(result, path)
    history = load_nav_history("A1", path)
    assert len(history) == 1
    assert float(history.iloc[0]["nav"]) == 255000


def test_nav_rejects_boolean_numeric_inputs_duplicate_columns_and_overflow():
    with pytest.raises(ValueError, match="boolean"):
        build_nav_snapshot(account(), positions(), True, marks(), date(2026, 12, 12))
    bad = marks(); bad.loc[0, "Price"] = True
    with pytest.raises(ValueError, match="boolean"):
        build_nav_snapshot(account(), positions(), 100000, bad, date(2026, 12, 12))
    duplicate = pd.DataFrame([[ "BBCA", 9500, "IDR", "2026-12-12", "extra" ]], columns=["Symbol", "Price", "Currency", "Valuation Date", "Symbol"])
    with pytest.raises(ValueError, match="unique"):
        build_nav_snapshot(account(), positions(), 100000, duplicate, date(2026, 12, 12))
    with pytest.raises(ValueError, match="bilangan bulat"):
        build_nav_snapshot(account(), positions(), 100000, marks(), date(2026, 12, 12), True)

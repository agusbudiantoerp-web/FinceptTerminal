import pandas as pd
import pytest

from fund_consolidated_reporting import (
    build_nav_bridge, reconcile_subledger_to_gl, translate_balances_to_base,
    build_capital_activity_bridge, build_consolidated_report,
)


def test_nav_bridge_roll_forward():
    result = build_nav_bridge(100, 10, 5, 2, 20, 3, -1, 0)
    assert result["closing_nav"] == 129


def test_nav_bridge_rejects_negative_redemption():
    with pytest.raises(ValueError):
        build_nav_bridge(100, 0, redemptions=-1)


def test_gl_reconciliation_flags_break_and_missing():
    sub = pd.DataFrame({"Account": ["A", "B"], "Amount": [10, 20]})
    gl = pd.DataFrame({"Account": ["A", "C"], "Amount": [9, 5]})
    out = reconcile_subledger_to_gl(sub, gl, ["Account"])
    assert set(out["Status"]) == {"VALUE_BREAK", "MISSING_IN_GL", "MISSING_IN_SUBLEDGER"}


def test_fx_translation_flags_stale_rate():
    frame = pd.DataFrame({"Account": ["Cash"], "Currency": ["EUR"], "Local Balance": [10],
                          "FX to Base": [1.1], "FX Date": ["2026-01-01"]})
    out = translate_balances_to_base(frame, "USD", stale_after_days=2, as_of="2026-01-10")
    assert out.loc[0, "FX Status"] == "STALE_RATE"
    assert out.loc[0, "Base Balance"] == 11


def test_investor_capital_bridge():
    opening = pd.DataFrame({"Investor ID": ["I1"], "Opening Capital": [100]})
    activity = pd.DataFrame({"Investor ID": ["I1", "I1"], "Activity Type": ["SUBSCRIPTION", "REDEMPTION"], "Amount": [20, 5]})
    out = build_capital_activity_bridge(opening, activity)
    assert out.loc[0, "Closing Capital"] == 115


def test_consolidated_pack_summary():
    nav = build_nav_bridge(100, 5)
    gl = pd.DataFrame({"Status": ["MATCHED", "VALUE_BREAK"]})
    fx = pd.DataFrame({"FX Status": ["CURRENT", "STALE_RATE"]})
    cap = pd.DataFrame({"Closing Capital": [80]})
    report = build_consolidated_report(nav, gl, fx, cap)
    assert report["summary"].loc[1, "Value"] == 1
    assert report["summary"].loc[4, "Value"] == 25

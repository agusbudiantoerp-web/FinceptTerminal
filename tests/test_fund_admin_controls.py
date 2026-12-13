import pandas as pd
import pytest

from fund_admin_controls import (
    reconcile_fund_administrator,
    assess_nav_restatement,
    build_regulatory_reporting_pack,
    profile_institutional_data_sources,
)


def test_reconciliation_detects_difference_and_missing_rows():
    internal = pd.DataFrame({"ID": ["A", "B"], "NAV": [10.0, 11.0]})
    admin = pd.DataFrame({"ID": ["A", "C"], "NAV": [10.2, 12.0]})
    out = reconcile_fund_administrator(internal, admin, ["ID"], ["NAV"], {"NAV": 0.1})
    assert set(out["Status"]) == {"BREAK"}
    assert "NAV_DIFFERENCE" in out.loc[out["ID"].eq("A"), "Breaks"].iloc[0]
    assert len(out) == 3


def test_reconciliation_rejects_duplicate_keys():
    frame = pd.DataFrame({"ID": ["A", "A"], "NAV": [1.0, 1.0]})
    with pytest.raises(ValueError):
        reconcile_fund_administrator(frame, frame, ["ID"], ["NAV"])


def test_nav_restatement_calculates_investor_impact():
    summary, investors = assess_nav_restatement(10.0, 9.5, 100.0, 0.1, pd.DataFrame({"Investor ID": ["I1"], "Units": [20]}))
    assert summary.loc[0, "Fund-Level Impact"] == pytest.approx(-50.0)
    assert investors.loc[0, "Investor Impact"] == pytest.approx(-10.0)
    assert summary.loc[0, "Review Flag"] == "REVIEW_REQUIRED"


def test_reporting_pack_completeness_and_exposure():
    p = pd.DataFrame({"Fund": ["F"], "Asset Class": ["Equity"], "Country": ["ID"], "Market Value": [100.0]})
    i = pd.DataFrame({"Investor ID": ["I"], "Fund": ["F"], "Units": [10.0]})
    c = pd.DataFrame({"Fund": ["F"], "Currency": ["IDR"], "Balance": [5.0]})
    checks, exposure = build_regulatory_reporting_pack(p, i, c)
    assert checks["Status"].eq("PASS").all()
    assert exposure.loc[0, "Fund Exposure %"] == pytest.approx(100.0)


def test_source_profile_flags_duplicate_keys():
    frame = pd.DataFrame({"ID": ["A", "A"], "Value": [1, 2]})
    out = profile_institutional_data_sources({"Admin": frame}, {"Admin": ["ID"]})
    assert out.loc[0, "Duplicate Key Rows"] == 1
    assert out.loc[0, "Status"] == "REVIEW"


def test_reconciliation_rejects_duplicate_columns_boolean_tolerance_and_overlap():
    base = pd.DataFrame({"ID": ["A"], "NAV": [10.0]})
    duplicate = pd.DataFrame([[ "A", "A", 10.0 ]], columns=["ID", "ID", "NAV"])
    with pytest.raises(ValueError, match="unique"):
        reconcile_fund_administrator(duplicate, base, ["ID"], ["NAV"])
    with pytest.raises(ValueError, match="boolean"):
        reconcile_fund_administrator(base, base, ["ID"], ["NAV"], {"NAV": True})
    with pytest.raises(ValueError, match="overlapping"):
        reconcile_fund_administrator(base, base, ["ID"], ["ID"])


def test_nav_restatement_rejects_boolean_and_overflow():
    with pytest.raises(ValueError, match="boolean"):
        assess_nav_restatement(True, 10.0, 1.0, 0.1)
    with pytest.raises(ValueError, match="overflowed"):
        assess_nav_restatement(1.0, 1e308, 1e308, 0.1)

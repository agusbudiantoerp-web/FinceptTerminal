import pandas as pd
import pytest

from streamlit_app.excel_workbench import (
    _safe_sheet_name, _profile_frame, _build_pivot, _merge_sheets, _export_workbook
)


def test_sheet_name_validation_and_duplicate_detection():
    assert _safe_sheet_name("Summary", ["Data"]) == "Summary"
    with pytest.raises(ValueError):
        _safe_sheet_name("Bad/Name")
    with pytest.raises(ValueError):
        _safe_sheet_name("A" * 32)
    with pytest.raises(ValueError):
        _safe_sheet_name("summary", ["Summary"])


def test_profile_reports_missing_and_distinct_values():
    frame = pd.DataFrame({"Desk": ["A", "A", None], "PnL": [10.0, 20.0, None]})
    result = _profile_frame(frame).set_index("Column")
    assert result.loc["Desk", "Missing"] == 1
    assert result.loc["Desk", "Distinct"] == 1
    assert result.loc["PnL", "Missing %"] == pytest.approx(100 / 3)


def test_pivot_table_aggregates_values():
    frame = pd.DataFrame({
        "Desk": ["A", "A", "B"],
        "Asset": ["Equity", "Bond", "Equity"],
        "PnL": [10, 5, 7],
    })
    result = _build_pivot(frame, ["Desk"], ["PnL"], "sum", "Asset")
    assert set(result["Desk"]) == {"A", "B"}
    row = result.loc[result[("Desk", "")] == "A"].select_dtypes(include="number")
    assert row.to_numpy().sum() == 15


def test_merge_sheets_tracks_join_origin():
    left = pd.DataFrame({"Ticker": ["BBCA", "BBRI"], "Qty": [10, 20]})
    right = pd.DataFrame({"Code": ["BBCA"], "Sector": ["Bank"]})
    result = _merge_sheets(left, right, "Ticker", "Code", "left")
    assert result.loc[result["Ticker"] == "BBCA", "_merge"].iloc[0] == "both"
    assert result.loc[result["Ticker"] == "BBRI", "_merge"].iloc[0] == "left_only"


def test_workbook_export_creates_xlsx_bytes():
    payload = _export_workbook({"Holdings": pd.DataFrame({"Ticker": ["BBCA"]})})
    assert payload[:2] == b"PK"

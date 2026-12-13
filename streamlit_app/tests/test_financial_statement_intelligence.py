import pandas as pd
import pytest

from streamlit_app.financial_statement_intelligence import (
    SUPPORTED_STANDARDS, _statement_payload, validate_ticker,
)


@pytest.mark.parametrize("symbol,expected", [
    (" bbca.jk ", "BBCA.JK"),
    ("^GSPC", "^GSPC"),
    ("BTC-USD", "BTC-USD"),
    ("GC=F", "GC=F"),
])
def test_validate_supported_yahoo_symbols(symbol, expected):
    assert validate_ticker(symbol) == expected


@pytest.mark.parametrize("symbol", ["", "   ", "BBCA JK", "BBCA/JK", "X" * 33, None])
def test_reject_invalid_yahoo_symbols(symbol):
    with pytest.raises(ValueError, match="Ticker tidak valid"):
        validate_ticker(symbol)


def test_statement_payload_preserves_periods_and_finite_values():
    frame = pd.DataFrame(
        {"2025-12-31": [100.0, float("inf"), None], "2024-12-31": [80.0, 5.0, 2.0]},
        index=["Total Revenue", "Bad Metric", "Missing Metric"],
    )
    payload = _statement_payload(frame)
    assert payload["2025-12-31"] == {"Total Revenue": 100.0}
    assert payload["2024-12-31"] == {"Total Revenue": 80.0, "Bad Metric": 5.0, "Missing Metric": 2.0}


def test_reporting_standards_are_explicit_choices_not_hardcoded_us_gaap():
    assert SUPPORTED_STANDARDS == ("LOCAL_GAAP", "IFRS", "US_GAAP")

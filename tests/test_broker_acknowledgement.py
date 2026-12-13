import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
from broker_acknowledgement import normalize_broker_acknowledgements


def oms():
    return pd.DataFrame([
        {"Order ID": "O-1", "Quantity": 100, "Symbol": "BBCA.JK", "Side": "BUY"},
        {"Order ID": "O-2", "Quantity": 50, "Symbol": "BBRI.JK", "Side": "SELL"},
    ])


def test_normalizes_acknowledged_partial_and_filled_statuses():
    ack = pd.DataFrame([
        {"Client Order ID": "O-1", "Broker Order ID": "B-1", "Status": "New"},
        {"Client Order ID": "O-2", "Broker Order ID": "B-2", "Status": "PartiallyFilled",
         "Cumulative Filled Qty": 20, "Leaves Qty": 30, "Average Fill Price": 5000},
    ])
    result, report = normalize_broker_acknowledgements(ack, oms())
    assert result["Normalized Status"].tolist() == ["ACKNOWLEDGED", "PARTIALLY_FILLED"]
    assert report["Validated"] == 2
    assert report["Broker Routed"] is False


def test_filled_ack_requires_full_quantity():
    ack = pd.DataFrame([{
        "Client Order ID": "O-1", "Broker Order ID": "B-1", "Status": "Filled",
        "Cumulative Filled Qty": 99,
    }])
    with pytest.raises(ValueError, match="must equal OMS quantity"):
        normalize_broker_acknowledgements(ack, oms())


@pytest.mark.parametrize("field,value", [
    ("Client Order ID", "UNKNOWN"),
    ("Broker Order ID", ""),
    ("Status", "MysteryStatus"),
])
def test_rejects_unknown_or_empty_acknowledgement_identity(field, value):
    ack = pd.DataFrame([{
        "Client Order ID": "O-1", "Broker Order ID": "B-1", "Status": "New",
        field: value,
    }])
    with pytest.raises(ValueError):
        normalize_broker_acknowledgements(ack, oms())


def test_rejects_duplicate_broker_order_ids_and_overfill():
    duplicate = pd.DataFrame([
        {"Client Order ID": "O-1", "Broker Order ID": "B-1", "Status": "New"},
        {"Client Order ID": "O-2", "Broker Order ID": "B-1", "Status": "New"},
    ])
    with pytest.raises(ValueError, match="Duplicate Broker Order ID"):
        normalize_broker_acknowledgements(duplicate, oms())
    overfill = pd.DataFrame([{
        "Client Order ID": "O-1", "Broker Order ID": "B-1", "Status": "PartiallyFilled",
        "Cumulative Filled Qty": 101,
    }])
    with pytest.raises(ValueError, match="exceeds OMS quantity"):
        normalize_broker_acknowledgements(overfill, oms())


def test_rejects_inconsistent_leaves_and_boolean_numeric_values():
    leaves = pd.DataFrame([{
        "Client Order ID": "O-1", "Broker Order ID": "B-1", "Status": "New",
        "Cumulative Filled Qty": 0, "Leaves Qty": 99,
    }])
    with pytest.raises(ValueError, match="Leaves Qty"):
        normalize_broker_acknowledgements(leaves, oms())
    boolean = pd.DataFrame([{
        "Client Order ID": "O-1", "Broker Order ID": "B-1", "Status": "New",
        "Cumulative Filled Qty": True,
    }])
    with pytest.raises(ValueError, match="boolean"):
        normalize_broker_acknowledgements(boolean, oms())


def test_allows_cancelled_order_with_prior_partial_fills():
    ack = pd.DataFrame([{
        "Client Order ID": "O-2", "Broker Order ID": "B-2", "Status": "Cancelled",
        "Cumulative Filled Qty": 20, "Leaves Qty": 30, "Average Fill Price": 5000,
    }])
    result, _ = normalize_broker_acknowledgements(ack, oms())
    assert result.loc[0, "Normalized Status"] == "CANCELLED"
    assert result.loc[0, "Cumulative Filled Qty"] == 20


def test_positive_fill_requires_average_fill_price():
    ack = pd.DataFrame([{
        "Client Order ID": "O-2", "Broker Order ID": "B-2", "Status": "PartiallyFilled",
        "Cumulative Filled Qty": 20, "Leaves Qty": 30,
    }])
    with pytest.raises(ValueError, match="Average Fill Price"):
        normalize_broker_acknowledgements(ack, oms())

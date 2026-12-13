import pandas as pd
import pytest

from streamlit_app.node_editor import execute_workflow, validate_workflow_config


def test_workflow_executes_sequential_filter_and_aggregation():
    source = pd.DataFrame({
        "Desk": ["A", "A", "B"],
        "PnL": [10.0, -2.0, 7.0],
        "Ticker": ["BBCA", "BBRI", "BMRI"],
    })
    steps = [
        {"operation": "Filter rows", "column": "PnL", "operator": "greater than", "value": "0"},
        {"operation": "Group and aggregate", "group": "Desk", "value_column": "PnL", "aggregation": "sum"},
    ]
    output, log = execute_workflow(source, steps)
    assert output.to_dict("records") == [{"Desk": "A", "PnL": 10.0}, {"Desk": "B", "PnL": 7.0}]
    assert len(log) == 3


def test_workflow_config_rejects_unknown_operations_and_oversized_pipeline():
    with pytest.raises(ValueError, match="unsupported operation"):
        validate_workflow_config({
            "format": "ulil-workflow-v1", "name": "bad",
            "operations": [{"operation": "Run arbitrary Python"}],
        })
    with pytest.raises(ValueError, match="50"):
        validate_workflow_config({
            "format": "ulil-workflow-v1", "name": "too long",
            "operations": [{"operation": "Sort rows"}] * 51,
        })


def test_workflow_filter_treats_contains_as_literal_text():
    source = pd.DataFrame({"Symbol": ["A.B", "AXB", "ABC"]})
    output, _ = execute_workflow(source, [{
        "operation": "Filter rows", "column": "Symbol",
        "operator": "contains", "value": ".",
    }])
    assert output["Symbol"].tolist() == ["A.B"]


def test_workflow_rejects_unsupported_aggregation_and_invalid_calculation():
    source = pd.DataFrame({"Desk": ["A"], "PnL": [1.0], "Qty": [2.0]})
    with pytest.raises(ValueError, match="Unsupported aggregation"):
        execute_workflow(source, [{
            "operation": "Group and aggregate", "group": "Desk",
            "value_column": "PnL", "aggregation": "__import__",
        }])
    with pytest.raises(ValueError, match="Unsupported calculated-column operator"):
        execute_workflow(source, [{
            "operation": "Create calculated column", "left": "PnL",
            "right": "Qty", "operator": "execute", "new_column": "X",
        }])

import pandas as pd
import pytest

from streamlit_app.block_trade_allocation import allocate_block_fills


def sample():
    fills = pd.DataFrame([{"Trade Ref":"T1","Symbol":"BBCA.JK","Side":"BUY","Filled Quantity":1000,
                           "Average Price":9000,"Commission":10000,"Currency":"IDR"}])
    instructions = pd.DataFrame([
        {"Trade Ref":"T1","Account":"A","Allocation %":60,"Priority":1,"Lot Size":100},
        {"Trade Ref":"T1","Account":"B","Allocation %":40,"Priority":2,"Lot Size":100},
    ])
    return fills, instructions


def test_pro_rata_allocation_reconciles_exact_quantity():
    fills, instructions = sample()
    result = allocate_block_fills(fills, instructions)
    assert result["total_filled_quantity"] == result["total_allocated_quantity"] == 1000
    assert result["allocations"]["Allocated Quantity"].tolist() == [600, 400]
    assert result["summary"].iloc[0]["Status"] == "ALLOCATED"


def test_commission_allocated_by_notional():
    fills, instructions = sample()
    result = allocate_block_fills(fills, instructions)
    assert result["total_commission"] == pytest.approx(10000)
    assert result["allocations"]["Allocated Commission"].sum() == pytest.approx(10000)


def test_rejects_percentages_not_equal_to_one_hundred():
    fills, instructions = sample()
    instructions.loc[1, "Allocation %"] = 30
    with pytest.raises(ValueError, match="expected 100"):
        allocate_block_fills(fills, instructions)


def test_rejects_missing_trade_instructions():
    fills, instructions = sample()
    instructions = instructions[instructions["Account"] == "A"]
    with pytest.raises(ValueError, match="Trade Ref mismatch"):
        allocate_block_fills(fills, instructions)


def test_lot_aware_largest_remainder_allocation():
    fills, instructions = sample()
    fills.loc[0, "Filled Quantity"] = 1001
    with pytest.raises(ValueError, match="residual"):
        allocate_block_fills(fills, instructions)


def test_rejects_duplicate_accounts_per_trade():
    fills, instructions = sample()
    instructions.loc[1, "Account"] = "A"
    with pytest.raises(ValueError, match="unique"):
        allocate_block_fills(fills, instructions)


def test_rejects_duplicate_input_columns():
    fills, instructions = sample()
    fills.columns = ["Trade Ref", "Symbol", "Side", "Filled Quantity", "Average Price", "Average Price", "Currency"]
    with pytest.raises(ValueError, match="columns must be unique"):
        allocate_block_fills(fills, instructions)


def test_rejects_null_identifiers_before_string_normalization():
    fills, instructions = sample()
    fills.loc[0, "Trade Ref"] = None
    with pytest.raises(ValueError, match="cannot be null"):
        allocate_block_fills(fills, instructions)


def test_rejects_boolean_numeric_fields():
    fills, instructions = sample()
    fills["Filled Quantity"] = fills["Filled Quantity"].astype(object)
    fills.loc[0, "Filled Quantity"] = True
    with pytest.raises(ValueError, match="boolean"):
        allocate_block_fills(fills, instructions)


def test_rejects_boolean_allocation_tolerance():
    fills, instructions = sample()
    with pytest.raises(ValueError, match="finite non-negative"):
        allocate_block_fills(fills, instructions, True)


def test_rejects_overflowed_allocated_notional():
    fills, instructions = sample()
    fills.loc[0, "Filled Quantity"] = 2
    fills.loc[0, "Average Price"] = 1e308
    instructions["Allocation %"] = [50, 50]
    instructions["Lot Size"] = [1, 1]
    with pytest.raises(ValueError, match="notional overflowed"):
        allocate_block_fills(fills, instructions)

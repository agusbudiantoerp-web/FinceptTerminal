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



def test_multi_currency_and_instrument_summaries_stay_separate():
    fills, instructions = sample()
    second_fill = fills.iloc[0].copy()
    second_fill["Trade Ref"] = "T2"
    second_fill["Symbol"] = "BBRI.JK"
    second_fill["Currency"] = "USD"
    second_fill["Commission"] = 25
    second_instruction = instructions.copy()
    second_instruction["Trade Ref"] = "T2"
    fills = pd.concat([fills, second_fill.to_frame().T], ignore_index=True)
    instructions = pd.concat([instructions, second_instruction], ignore_index=True)

    result = allocate_block_fills(fills, instructions)
    currencies = result["currency_summary"].set_index("Currency")
    assert set(currencies.index) == {"IDR", "USD"}
    assert currencies.loc["IDR", "allocated_commission"] == pytest.approx(10000)
    assert currencies.loc["USD", "allocated_commission"] == pytest.approx(25)
    instruments = result["instrument_summary"]
    assert set(instruments["Symbol"]) == {"BBCA.JK", "BBRI.JK"}
    assert instruments["filled_quantity"].sum() == pytest.approx(2000)
    accounts = result["account_summary"].set_index(["Account", "Symbol", "Side", "Currency"])
    assert accounts.loc[("A", "BBCA.JK", "BUY", "IDR"), "allocated_notional"] == pytest.approx(5_400_000)
    assert accounts.loc[("A", "BBRI.JK", "BUY", "USD"), "allocated_notional"] == pytest.approx(5_400_000)
    assert accounts.loc[("A", "BBCA.JK", "BUY", "IDR"), "weighted_average_price"] == pytest.approx(9000)


def test_currency_summary_reconciles_commission_to_block_summary():
    fills, instructions = sample()
    result = allocate_block_fills(fills, instructions)
    assert result["currency_summary"]["allocated_commission"].sum() == pytest.approx(
        result["summary"]["Allocated Commission"].sum()
    )


def test_rejects_percentages_not_equal_to_one_hundred():
    fills, instructions = sample()
    instructions.loc[1, "Allocation %"] = 30
    with pytest.raises(ValueError, match="expected 100"):
        allocate_block_fills(fills, instructions)


def test_rejects_missing_trade_instructions():
    fills, instructions = sample()
    instructions = instructions.copy()
    instructions["Trade Ref"] = "T2"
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
    fills["Filled Quantity"] = fills["Filled Quantity"].astype(float)
    fills["Average Price"] = fills["Average Price"].astype(float)
    fills.loc[0, "Filled Quantity"] = 2.0
    fills.loc[0, "Average Price"] = 1e308
    instructions["Allocation %"] = [50, 50]
    instructions["Lot Size"] = [1, 1]
    with pytest.raises(ValueError, match="notional overflowed"):
        allocate_block_fills(fills, instructions)


def test_account_weighted_average_price_never_blends_different_instruments():
    fills, instructions = sample()
    second_fill = fills.iloc[0].copy()
    second_fill["Trade Ref"] = "T2"
    second_fill["Symbol"] = "BBRI.JK"
    second_fill["Average Price"] = 5000
    second_instructions = instructions.copy()
    second_instructions["Trade Ref"] = "T2"
    fills = pd.concat([fills, second_fill.to_frame().T], ignore_index=True)
    instructions = pd.concat([instructions, second_instructions], ignore_index=True)

    result = allocate_block_fills(fills, instructions)
    accounts = result["account_summary"].set_index(["Account", "Symbol", "Side", "Currency"])
    assert accounts.loc[("A", "BBCA.JK", "BUY", "IDR"), "weighted_average_price"] == pytest.approx(9000)
    assert accounts.loc[("A", "BBRI.JK", "BUY", "IDR"), "weighted_average_price"] == pytest.approx(5000)


def test_rejects_fractional_filled_quantity_before_lot_rounding():
    fills, instructions = sample()
    fills["Filled Quantity"] = fills["Filled Quantity"].astype(object)
    fills.loc[0, "Filled Quantity"] = 1000.5
    with pytest.raises(ValueError, match="whole number"):
        allocate_block_fills(fills, instructions)


def test_rejects_fractional_priority_instead_of_silently_truncating():
    fills, instructions = sample()
    instructions["Priority"] = instructions["Priority"].astype(object)
    instructions.loc[0, "Priority"] = 1.5
    with pytest.raises(ValueError, match="Priority must be a non-negative integer"):
        allocate_block_fills(fills, instructions)


def test_rejects_string_allocation_tolerance_as_invalid_type():
    fills, instructions = sample()
    with pytest.raises(ValueError, match="finite non-negative"):
        allocate_block_fills(fills, instructions, "0.01")


def test_rejects_overflowed_allocation_percentage_total():
    fills, instructions = sample()
    instructions["Allocation %"] = [1e308, 1e308]
    with pytest.raises(ValueError, match="percentage total must be finite"):
        allocate_block_fills(fills, instructions)

def test_account_execution_quality_uses_instrument_fill_vwap_benchmark():
    fills, instructions = sample()
    fills.loc[0, "Average Price"] = 9000
    second_fill = fills.iloc[0].copy()
    second_fill["Trade Ref"] = "T2"
    second_fill["Average Price"] = 10000
    second_fill["Commission"] = 20000
    second_instructions = pd.DataFrame([
        {"Trade Ref": "T2", "Account": "A", "Allocation %": 40, "Priority": 1, "Lot Size": 100},
        {"Trade Ref": "T2", "Account": "B", "Allocation %": 60, "Priority": 2, "Lot Size": 100},
    ])
    result = allocate_block_fills(
        pd.concat([fills, second_fill.to_frame().T], ignore_index=True),
        pd.concat([instructions, second_instructions], ignore_index=True),
    )
    accounts = result["account_summary"].set_index("Account")
    assert accounts.loc["A", "instrument_vwap"] == pytest.approx(9500)
    assert accounts.loc["B", "instrument_vwap"] == pytest.approx(9500)
    assert accounts.loc["A", "weighted_average_price"] == pytest.approx(9400)
    assert accounts.loc["B", "weighted_average_price"] == pytest.approx(9600)
    assert accounts.loc["A", "execution_price_deviation_bps"] == pytest.approx((9400 / 9500 - 1) * 10000)
    assert accounts.loc["B", "execution_price_deviation_bps"] == pytest.approx((9600 / 9500 - 1) * 10000)
    assert accounts["allocated_notional_share_pct"].sum() == pytest.approx(100.0)
    assert (accounts["commission_bps"] > 0).all()



def test_execution_cost_is_direction_normalized_for_buy_and_sell():
    fills, instructions = sample()
    fills.loc[0, "Average Price"] = 110
    fills.loc[0, "Side"] = "BUY"
    buy = allocate_block_fills(fills, instructions)["account_summary"].iloc[0]
    assert buy["instrument_vwap"] == pytest.approx(110)
    assert buy["execution_cost_bps"] == pytest.approx(0)
    assert buy["execution_cost_notional"] == pytest.approx(0)
    assert buy["execution_quality"] == "AT VWAP"

    fills.loc[0, "Average Price"] = 90
    fills.loc[0, "Side"] = "SELL"
    sell = allocate_block_fills(fills, instructions)["account_summary"].iloc[0]
    assert sell["execution_cost_bps"] == pytest.approx(0)
    assert sell["execution_quality"] == "AT VWAP"


def test_adverse_execution_cost_has_positive_sign_for_buy_and_sell():
    fills, instructions = sample()
    second_fill = fills.iloc[0].copy()
    second_fill["Trade Ref"] = "T2"
    second_fill["Average Price"] = 100
    second_fill["Side"] = "BUY"
    second_instructions = instructions.copy()
    second_instructions["Trade Ref"] = "T2"
    second_instructions["Allocation %"] = [40, 60]
    combined_fills = pd.concat([fills, second_fill.to_frame().T], ignore_index=True)
    combined_instructions = pd.concat([instructions, second_instructions], ignore_index=True)
    result = allocate_block_fills(combined_fills, combined_instructions)
    buy = result["account_summary"].query("Side == 'BUY'").set_index("Account")
    assert buy.loc["A", "execution_cost_bps"] > 0
    assert buy.loc["A", "execution_quality"] == "ADVERSE"
    assert buy.loc["B", "execution_cost_bps"] < 0
    assert buy.loc["B", "execution_quality"] == "FAVORABLE"

    sell_fills = combined_fills.copy()
    sell_fills["Side"] = "SELL"
    sell_result = allocate_block_fills(sell_fills, combined_instructions)
    sell = sell_result["account_summary"].query("Side == 'SELL'").set_index("Account")
    assert sell.loc["A", "execution_cost_bps"] < 0
    assert sell.loc["A", "execution_quality"] == "FAVORABLE"
    assert sell.loc["B", "execution_cost_bps"] > 0
    assert sell.loc["B", "execution_quality"] == "ADVERSE"


def test_allocation_fairness_deviation_reconciles_to_instruction():
    fills, instructions = sample()
    # 1,000 shares split by 60/40 in exact 100-share lots: no mandate deviation.
    result = allocate_block_fills(fills, instructions)
    detail = result["allocations"].set_index("Account")
    assert detail.loc["A", "Allocation Weight Actual %"] == pytest.approx(60.0)
    assert detail.loc["B", "Allocation Weight Actual %"] == pytest.approx(40.0)
    assert detail["Allocation Deviation (pp)"].abs().max() == pytest.approx(0.0)
    assert set(detail["Fairness Status"]) == {"WITHIN 1 PP"}


def test_account_level_fairness_uses_expected_notional_across_blocks():
    fills, instructions = sample()
    second_fill = fills.iloc[0].copy()
    second_fill["Trade Ref"] = "T2"
    second_fill["Average Price"] = 10000
    second_instructions = instructions.copy()
    second_instructions["Trade Ref"] = "T2"
    second_instructions["Allocation %"] = [40, 60]
    result = allocate_block_fills(
        pd.concat([fills, second_fill.to_frame().T], ignore_index=True),
        pd.concat([instructions, second_instructions], ignore_index=True),
    )
    accounts = result["account_summary"].set_index("Account")
    assert accounts.loc["A", "expected_allocation_notional"] == pytest.approx(
        0.6 * 9_000_000 + 0.4 * 10_000_000
    )
    assert accounts.loc["B", "expected_allocation_notional"] == pytest.approx(
        0.4 * 9_000_000 + 0.6 * 10_000_000
    )
    assert accounts["allocation_vs_mandate_deviation_pct"].abs().max() < 1e-9

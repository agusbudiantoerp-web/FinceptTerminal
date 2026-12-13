import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
from tax_lot_analytics import calculate_tax_lots, ledger_trade_transactions, translate_tax_lot_analytics_to_base


def sample():
    return pd.DataFrame([
        {"transaction_id":1,"timestamp_utc":"2026-01-01T00:00:00Z","symbol":"ABC","side":"BUY","quantity":10,"price":10,"fees":10},
        {"transaction_id":2,"timestamp_utc":"2026-01-02T00:00:00Z","symbol":"ABC","side":"BUY","quantity":10,"price":20,"fees":0},
        {"transaction_id":3,"timestamp_utc":"2026-01-03T00:00:00Z","symbol":"ABC","side":"SELL","quantity":12,"price":30,"fees":12},
    ])


def test_fifo_lifo_hifo_cost_basis_and_realized():
    fifo, fifo_open = calculate_tax_lots(sample(), "FIFO")
    lifo, _ = calculate_tax_lots(sample(), "LIFO")
    hifo, _ = calculate_tax_lots(sample(), "HIFO")
    assert fifo["Quantity"].tolist() == [10.0, 2.0]
    assert lifo["Buy Price"].tolist() == [20.0, 10.0]
    assert hifo["Buy Price"].tolist() == [20.0, 10.0]
    assert fifo["Cost Basis"].sum() == pytest.approx(150.0)
    assert fifo["Net Proceeds"].sum() == pytest.approx(348.0)
    assert fifo["Realized Gain/Loss"].sum() == pytest.approx(198.0)
    assert fifo_open["Remaining Quantity"].sum() == pytest.approx(8.0)


def test_sell_more_than_open_lots_rejected():
    tx = sample().iloc[:2].copy()
    tx.loc[len(tx)] = {"transaction_id":3,"timestamp_utc":"2026-01-03T00:00:00Z","symbol":"ABC","side":"SELL","quantity":21,"price":30,"fees":0}
    with pytest.raises(ValueError, match="melebihi lot tersedia"):
        calculate_tax_lots(tx)


def test_invalid_side_and_negative_fees_rejected():
    tx = sample()
    tx.loc[0, "side"] = "SHORT"
    with pytest.raises(ValueError, match="Side"):
        calculate_tax_lots(tx)
    tx = sample()
    tx.loc[0, "fees"] = -1
    with pytest.raises(ValueError, match="fees"):
        calculate_tax_lots(tx)


def test_multiple_symbols_are_isolated():
    tx = sample().iloc[:2].copy()
    tx.loc[len(tx)] = {"transaction_id":3,"timestamp_utc":"2026-01-03T00:00:00Z","symbol":"XYZ","side":"BUY","quantity":2,"price":5,"fees":0}
    realized, open_lots = calculate_tax_lots(tx)
    assert realized.empty
    assert set(open_lots["Symbol"]) == {"ABC", "XYZ"}


def test_ledger_trade_bridge_excludes_dividend_and_cash_movements():
    snapshot = {"transactions": [
        {"transaction_id": 4, "timestamp_utc": "2026-01-04T00:00:00Z", "symbol": "CASH",
         "side": "CASH_ADJUSTMENT", "quantity": 0, "price": 0, "fees": 0},
        {"transaction_id": 3, "timestamp_utc": "2026-01-03T00:00:00Z", "symbol": "CASH",
         "side": "DIVIDEND", "quantity": 0, "price": 0, "fees": 0},
        {"transaction_id": 2, "timestamp_utc": "2026-01-02T00:00:00Z", "symbol": "ABC",
         "side": "SELL", "quantity": 2, "price": 12, "fees": 1},
        {"transaction_id": 1, "timestamp_utc": "2026-01-01T00:00:00Z", "symbol": "ABC",
         "side": "BUY", "quantity": 2, "price": 10, "fees": 1},
    ]}
    trades = ledger_trade_transactions(snapshot)
    assert trades["side"].tolist() == ["SELL", "BUY"]
    realized, open_lots = calculate_tax_lots(trades.sort_values("transaction_id"))
    assert len(realized) == 1
    assert realized.iloc[0]["Realized Gain/Loss"] == pytest.approx(2.0)
    assert open_lots.empty


def test_ledger_trade_bridge_rejects_invalid_snapshot():
    with pytest.raises(ValueError, match="snapshot"):
        ledger_trade_transactions({})


def test_tax_lots_translate_to_base_currency_with_explicit_current_fx():
    realized, opened = calculate_tax_lots(sample(), "FIFO")
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000.0,"Valuation Date":"2026-12-12"},
    ])
    result = translate_tax_lot_analytics_to_base(
        realized, opened, "USD", "IDR", rates, pd.Timestamp("2026-12-12").date()
    )
    assert result["fx_rate_to_base"] == 15000.0
    assert result["realized_gain_loss_base"] == pytest.approx(198.0 * 15000.0)
    assert result["open_cost_basis_base"] == pytest.approx(8.0 * 20.0 * 15000.0)
    assert result["fx_status"] == "CURRENT"


def test_tax_lot_fx_rejects_missing_stale_future_and_non_unit_base_marks():
    realized, opened = calculate_tax_lots(sample(), "FIFO")
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000.0,"Valuation Date":"2026-12-01"},
    ])
    args = (realized, opened, "USD", "IDR")
    with pytest.raises(ValueError, match="stale"):
        translate_tax_lot_analytics_to_base(*args, rates, pd.Timestamp("2026-12-12").date(), max_age_days=3)
    with pytest.raises(ValueError, match="missing"):
        translate_tax_lot_analytics_to_base(*args, rates[rates["Currency"] == "IDR"], pd.Timestamp("2026-12-12").date())
    rates.loc[rates["Currency"] == "USD", "Valuation Date"] = "2026-12-13"
    with pytest.raises(ValueError, match="after valuation"):
        translate_tax_lot_analytics_to_base(*args, rates, pd.Timestamp("2026-12-12").date())
    rates.loc[rates["Currency"] == "USD", "Valuation Date"] = "2026-12-12"
    rates.loc[rates["Currency"] == "IDR", "Rate to Base"] = 2.0
    with pytest.raises(ValueError, match="equal to 1.0"):
        translate_tax_lot_analytics_to_base(*args, rates, pd.Timestamp("2026-12-12").date())



def test_open_tax_lots_mark_to_market_with_dated_prices():
    from tax_lot_analytics import mark_open_tax_lots
    _, opened = calculate_tax_lots(sample(), "FIFO")
    marks = pd.DataFrame([{"Symbol":"ABC","Price":25.0,"Valuation Date":"2026-12-12"}])
    result = mark_open_tax_lots(opened, marks, pd.Timestamp("2026-12-12").date())
    assert result["market_value"] == pytest.approx(200.0)
    assert result["unrealized_gain_loss"] == pytest.approx(40.0)
    assert result["lots"].iloc[0]["Holding Days"] == 344
    assert result["quote_status"] == "CURRENT"


def test_open_tax_lots_reject_missing_stale_future_and_invalid_marks():
    from tax_lot_analytics import mark_open_tax_lots
    _, opened = calculate_tax_lots(sample(), "FIFO")
    as_of = pd.Timestamp("2026-12-12").date()
    with pytest.raises(ValueError, match="Missing market-price"):
        mark_open_tax_lots(opened, pd.DataFrame(columns=["Symbol","Price","Valuation Date"]), as_of)
    marks = pd.DataFrame([{"Symbol":"ABC","Price":25.0,"Valuation Date":"2026-12-01"}])
    with pytest.raises(ValueError, match="Stale"):
        mark_open_tax_lots(opened, marks, as_of, 3)
    marks.loc[0, "Valuation Date"] = "2026-12-13"
    with pytest.raises(ValueError, match="after valuation"):
        mark_open_tax_lots(opened, marks, as_of)
    marks.loc[0, "Valuation Date"] = "2026-12-12"
    marks.loc[0, "Price"] = float("inf")
    with pytest.raises(ValueError, match="finite and positive"):
        mark_open_tax_lots(opened, marks, as_of)


def test_open_tax_lots_reject_duplicate_price_symbols():
    from tax_lot_analytics import mark_open_tax_lots
    _, opened = calculate_tax_lots(sample(), "FIFO")
    marks = pd.DataFrame([
        {"Symbol":"ABC","Price":25.0,"Valuation Date":"2026-12-12"},
        {"Symbol":"ABC","Price":26.0,"Valuation Date":"2026-12-12"},
    ])
    with pytest.raises(ValueError, match="unique"):
        mark_open_tax_lots(opened, marks, pd.Timestamp("2026-12-12").date())


def test_consolidated_portfolio_pnl_income_is_grouped_by_currency():
    from tax_lot_analytics import build_portfolio_pnl_income_summary
    realized = pd.DataFrame([{"Realized Gain/Loss": 125.0}])
    marked = pd.DataFrame([{"Market Value": 500.0, "Unrealized Gain/Loss": 50.0}])
    dividends = pd.DataFrame([
        {"account_id":"P1","currency":"IDR","gross_amount":100.0,"withholding":10.0,"net_amount":90.0,"status":"RECEIVED"},
        {"account_id":"P1","currency":"USD","gross_amount":20.0,"withholding":2.0,"net_amount":18.0,"status":"EXPECTED"},
        {"account_id":"P2","currency":"IDR","gross_amount":999.0,"withholding":0.0,"net_amount":999.0,"status":"RECEIVED"},
    ])
    result = build_portfolio_pnl_income_summary(realized, marked, dividends, "P1", "IDR")
    idr = result[result["Currency"] == "IDR"].iloc[0]
    usd = result[result["Currency"] == "USD"].iloc[0]
    assert idr["Realized Gain/Loss"] == pytest.approx(125.0)
    assert idr["Unrealized Gain/Loss"] == pytest.approx(50.0)
    assert idr["Received Dividend Net"] == pytest.approx(90.0)
    assert usd["Realized Gain/Loss"] is None or pd.isna(usd["Realized Gain/Loss"])
    assert usd["Expected Dividend Net"] == pytest.approx(18.0)



def test_consolidated_pnl_handles_empty_dividend_ledger():
    from tax_lot_analytics import build_portfolio_pnl_income_summary
    realized = pd.DataFrame(columns=["Realized Gain/Loss"])
    result = build_portfolio_pnl_income_summary(realized, None, pd.DataFrame(), "P1", "IDR")
    assert result["Currency"].tolist() == ["IDR"]
    assert result.iloc[0]["Received Dividend Net"] == 0.0
    assert result.iloc[0]["Expected Dividend Net"] == 0.0

def test_consolidated_pnl_rejects_nonfinite_accounting_amounts():
    from tax_lot_analytics import build_portfolio_pnl_income_summary
    realized = pd.DataFrame([{"Realized Gain/Loss": float("inf")}])
    dividends = pd.DataFrame(columns=["account_id","currency","gross_amount","withholding","net_amount","status"])
    with pytest.raises(ValueError, match="Non-finite"):
        build_portfolio_pnl_income_summary(realized, None, dividends, "P1", "IDR")


def test_consolidated_pnl_requires_marked_open_lot_columns():
    from tax_lot_analytics import build_portfolio_pnl_income_summary
    realized = pd.DataFrame(columns=["Realized Gain/Loss"])
    dividends = pd.DataFrame(columns=["account_id","currency","gross_amount","withholding","net_amount","status"])
    with pytest.raises(ValueError, match="Market Value"):
        build_portfolio_pnl_income_summary(realized, pd.DataFrame([{"Price":1}]), dividends, "P1", "IDR")

def test_tax_lot_fx_rejects_nonfinite_and_boolean_age():
    realized, opened = calculate_tax_lots(sample(), "FIFO")
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":float("inf"),"Valuation Date":"2026-12-12"},
    ])
    with pytest.raises(ValueError, match="finite"):
        translate_tax_lot_analytics_to_base(realized, opened, "USD", "IDR", rates, pd.Timestamp("2026-12-12").date())
    rates.loc[rates["Currency"] == "USD", "Rate to Base"] = 15000.0
    with pytest.raises(ValueError, match="whole number"):
        translate_tax_lot_analytics_to_base(realized, opened, "USD", "IDR", rates, pd.Timestamp("2026-12-12").date(), True)

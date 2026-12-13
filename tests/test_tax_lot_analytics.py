import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
from tax_lot_analytics import calculate_tax_lots, ledger_trade_transactions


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
    assert realized.iloc[0]["Realized Gain/Loss"] == pytest.approx(1.0)
    assert open_lots.empty


def test_ledger_trade_bridge_rejects_invalid_snapshot():
    with pytest.raises(ValueError, match="snapshot"):
        ledger_trade_transactions({})

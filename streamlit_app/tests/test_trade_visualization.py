from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trade_visualization import build_trade_blotter_analytics


def test_fifo_realized_unrealized_fees_and_open_position():
    trades = pd.DataFrame([
        {"Date": "2026-01-01", "Side": "BUY", "Quantity": 10, "Price": 100},
        {"Date": "2026-01-02", "Side": "BUY", "Quantity": 5, "Price": 120},
        {"Date": "2026-01-03", "Side": "SELL", "Quantity": 12, "Price": 130},
    ])
    ledger, summary = build_trade_blotter_analytics(trades, mark_price=125, fee_bps=10)
    assert summary["Open quantity"] == pytest.approx(3)
    assert summary["Open cost basis"] == pytest.approx(360)
    assert summary["Realized P&L (gross)"] == pytest.approx(320)
    assert summary["Unrealized P&L (gross)"] == pytest.approx(15)
    assert summary["Fees"] == pytest.approx(3.56)
    assert summary["Net P&L after fees"] == pytest.approx(331.44)
    assert ledger.loc[2, "Realized P&L"] == pytest.approx(320)


def test_fifo_rejects_oversell_and_invalid_values():
    trades = pd.DataFrame([{"Date": "2026-01-01", "Side": "SELL", "Quantity": 1, "Price": 10}])
    with pytest.raises(ValueError, match="exceeds prior BUY"):
        build_trade_blotter_analytics(trades, 10)
    trades.loc[0, "Side"] = "BUY"
    trades.loc[0, "Quantity"] = float("inf")
    with pytest.raises(ValueError, match="finite and positive"):
        build_trade_blotter_analytics(trades, 10)


def test_fifo_requires_schema_and_valid_fee():
    with pytest.raises(ValueError, match="must contain"):
        build_trade_blotter_analytics(pd.DataFrame({"Date": []}), 10)
    trades = pd.DataFrame([{"Date": "2026-01-01", "Side": "BUY", "Quantity": 1, "Price": 10}])
    with pytest.raises(ValueError, match="fee_bps"):
        build_trade_blotter_analytics(trades, 10, -1)

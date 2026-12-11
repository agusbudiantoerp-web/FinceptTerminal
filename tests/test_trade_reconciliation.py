import pandas as pd
import pytest

from streamlit_app.trade_reconciliation import reconcile_trades


def frame(rows):
    return pd.DataFrame(rows, columns=["Order ID","Symbol","Side","Quantity","Price"])


def test_matches_split_fills_by_order_and_flags_price_and_quantity():
    broker = frame([
        ["O1","BBCA.JK","BUY",4,100],
        ["O1","BBCA.JK","BUY",6,102],
        ["O2","TLKM.JK","SELL",5,50],
        ["O3","ASII.JK","BUY",2,10],
    ])
    ledger = frame([
        ["O1","BBCA.JK","BUY",10,101.2],
        ["O2","TLKM.JK","SELL",4,50],
        ["O4","UNTR.JK","BUY",1,20],
    ])
    result = reconcile_trades(broker, ledger, price_tolerance_bps=5)
    statuses = dict(zip(result["Order ID"], result["Status"]))
    assert statuses["O1"] == "MATCHED"
    assert statuses["O2"] == "QTY_MISMATCH"
    assert statuses["O3"] == "BROKER_ONLY"
    assert statuses["O4"] == "LEDGER_ONLY"


def test_flags_price_mismatch():
    broker = frame([["O1","BBCA.JK","BUY",10,102]])
    ledger = frame([["O1","BBCA.JK","BUY",10,100]])
    result = reconcile_trades(broker, ledger, price_tolerance_bps=10)
    assert result.iloc[0]["Status"] == "PRICE_MISMATCH"
    assert result.iloc[0]["Price Difference (bps)"] == 200


def test_invalid_csv_schema_and_values_rejected():
    with pytest.raises(ValueError, match="kolom wajib"):
        reconcile_trades(pd.DataFrame({"Symbol":["BBCA.JK"]}), frame([]))
    invalid = frame([["O1","BBCA.JK","BUY",0,100]])
    with pytest.raises(ValueError, match="harus positif"):
        reconcile_trades(invalid, frame([]))

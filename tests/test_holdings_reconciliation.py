import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"streamlit_app"))
import pandas as pd
import pytest
from holdings_reconciliation import normalize_holdings,reconcile_holdings
def frame(rows): return pd.DataFrame(rows)
def test_matching_and_quantity_exception():
    a=frame([{"Symbol":"BBCA.JK","Quantity":100,"Average Cost":9000},{"Symbol":"TLKM.JK","Quantity":50,"Average Cost":3000}])
    b=frame([{"Symbol":"BBCA.JK","Quantity":100,"Average Cost":9000},{"Symbol":"TLKM.JK","Quantity":45,"Average Cost":3000},{"Symbol":"ASII.JK","Quantity":10,"Average Cost":5000}])
    r=reconcile_holdings(a,b).set_index("Symbol")
    assert r.loc["BBCA.JK","Status"]=="MATCHED"
    assert r.loc["TLKM.JK","Status"]=="QTY_MISMATCH"
    assert r.loc["ASII.JK","Status"]=="EXTERNAL_ONLY"
def test_ledger_only_and_cost_mismatch():
    a=frame([{"Symbol":"BBCA.JK","Quantity":10,"Average Cost":100}]); b=frame([{"Symbol":"BBCA.JK","Quantity":10,"Average Cost":102}])
    assert reconcile_holdings(a,b,cost_tolerance_pct=1).iloc[0]["Status"]=="COST_MISMATCH"
    r=reconcile_holdings(a,frame([{"Symbol":"TLKM.JK","Quantity":1}]))
    assert set(r["Status"])=={"LEDGER_ONLY","EXTERNAL_ONLY"}
def test_rejects_duplicate_symbols_and_invalid_quantities():
    with pytest.raises(ValueError,match="sekali"): normalize_holdings(frame([{"Symbol":"BBCA","Quantity":1},{"Symbol":"BBCA","Quantity":2}]),"test")
    with pytest.raises(ValueError,match="tidak negatif"): normalize_holdings(frame([{"Symbol":"BBCA","Quantity":-1}]),"test")
def test_tolerance_validation():
    with pytest.raises(ValueError,match="Tolerance"): reconcile_holdings(frame([{"Symbol":"BBCA","Quantity":1}]),frame([{"Symbol":"BBCA","Quantity":1}]),quantity_tolerance=-1)

import pandas as pd
import pytest

from collateral_settlement_control import (
    analyze_margin_call_disputes,
    optimize_settlement_queue,
    reconcile_collateral_movements,
)


def test_collateral_reconciliation_flags_missing_unexpected_and_amount_breaks():
    expected = pd.DataFrame([
        {"Allocation Ref":"A1","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Asset ID":"UST-1","Allocated Credit":100,"Value Date":"2026-01-01"},
        {"Allocation Ref":"A2","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Asset ID":"UST-2","Allocated Credit":200,"Value Date":"2026-01-01"},
    ])
    actual = pd.DataFrame([
        {"Allocation Ref":"A1","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Asset ID":"UST-1","Received Credit":90,"Value Date":"2026-01-01","Settlement Status":"SETTLED"},
        {"Allocation Ref":"A3","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Asset ID":"UST-3","Received Credit":50,"Value Date":"2026-01-01","Settlement Status":"SETTLED"},
    ])
    result = reconcile_collateral_movements(expected, actual)
    statuses = result["detail"].set_index("Allocation Ref")["Reconciliation Status"]
    assert statuses["A1"] == "BREAK"
    assert statuses["A2"] == "MISSING_AT_CUSTODIAN"
    assert statuses["A3"] == "UNEXPECTED_CUSTODIAN_MOVEMENT"
    assert result["breaks"] == 3


def test_margin_dispute_monitor_tracks_overdue_and_resolved_items():
    disputes = pd.DataFrame([
        {"Dispute ID":"D1","Margin Call ID":"M1","Entity":"FUND-A","Counterparty":"BANK-A","Currency":"USD","Disputed Amount":1000,"Reason":"Price","Opened At":"2026-01-01","Response Due":"2026-01-02","Owner":"OPS","Status":"OPEN","Resolution":""},
        {"Dispute ID":"D2","Margin Call ID":"M2","Entity":"FUND-A","Counterparty":"BANK-B","Currency":"USD","Disputed Amount":500,"Reason":"Quantity","Opened At":"2026-01-01","Response Due":"2026-01-02","Owner":"OPS","Status":"RESOLVED","Resolution":"Agreed"},
    ])
    result = analyze_margin_call_disputes(disputes, "2026-01-03")
    assert result["open_count"] == 1
    assert result["overdue_count"] == 1
    assert result["open_disputed_amount"] == pytest.approx(1000)


def test_settlement_netting_requires_legal_confirmation_and_preserves_currency_silos():
    obligations = pd.DataFrame([
        {"Obligation ID":"P1","Entity":"A","Counterparty":"BANK-A","Currency":"USD","Netting Set":"CSA-1","Value Date":"2026-01-01","Direction":"PAY","Amount":100,"Legal Netting Confirmed":"Yes","Priority":1,"Payment Cutoff":"2026-01-01 10:00"},
        {"Obligation ID":"R1","Entity":"A","Counterparty":"BANK-A","Currency":"USD","Netting Set":"CSA-1","Value Date":"2026-01-01","Direction":"RECEIVE","Amount":40,"Legal Netting Confirmed":"Yes","Priority":1,"Payment Cutoff":"2026-01-01 10:00"},
        {"Obligation ID":"P2","Entity":"A","Counterparty":"BANK-B","Currency":"USD","Netting Set":"CSA-2","Value Date":"2026-01-01","Direction":"PAY","Amount":80,"Legal Netting Confirmed":"No","Priority":2,"Payment Cutoff":"2026-01-01 11:00"},
        {"Obligation ID":"P3","Entity":"A","Counterparty":"BANK-C","Currency":"IDR","Netting Set":"CSA-3","Value Date":"2026-01-01","Direction":"PAY","Amount":500,"Legal Netting Confirmed":"Yes","Priority":1,"Payment Cutoff":"2026-01-01 10:00"},
    ])
    cash = pd.DataFrame([{"Entity":"A","Currency":"USD","Available Cash":100},{"Entity":"A","Currency":"IDR","Available Cash":300}])
    result = optimize_settlement_queue(obligations, cash)
    usd_netted = result["queue"].query("Counterparty == 'BANK-A'").iloc[0]
    usd_unnetted = result["queue"].query("Counterparty == 'BANK-B'").iloc[0]
    idr = result["queue"].query("Currency == 'IDR'").iloc[0]
    assert usd_netted["Net Pay"] == pytest.approx(60)
    assert bool(usd_netted["Netting Applied"])
    assert usd_unnetted["Net Pay"] == pytest.approx(80)
    assert not bool(usd_unnetted["Netting Applied"])
    assert idr["Payment Amount Prioritized"] == pytest.approx(300)
    assert idr["Funding Shortfall"] == pytest.approx(200)


def test_settlement_queue_rejects_duplicate_obligations_and_missing_cash():
    obligations = pd.DataFrame([
        {"Obligation ID":"P1","Entity":"A","Counterparty":"BANK-A","Currency":"USD","Netting Set":"CSA-1","Value Date":"2026-01-01","Direction":"PAY","Amount":100,"Legal Netting Confirmed":"No","Priority":1,"Payment Cutoff":"2026-01-01 10:00"},
        {"Obligation ID":"P1","Entity":"A","Counterparty":"BANK-A","Currency":"USD","Netting Set":"CSA-1","Value Date":"2026-01-01","Direction":"PAY","Amount":100,"Legal Netting Confirmed":"No","Priority":1,"Payment Cutoff":"2026-01-01 10:00"},
    ])
    cash = pd.DataFrame([{"Entity":"A","Currency":"USD","Available Cash":100}])
    with pytest.raises(ValueError, match="unique"):
        optimize_settlement_queue(obligations, cash)
    obligations = obligations.iloc[:1]
    cash = pd.DataFrame([{"Entity":"A","Currency":"IDR","Available Cash":100}])
    with pytest.raises(ValueError, match="requires an available cash"):
        optimize_settlement_queue(obligations, cash)

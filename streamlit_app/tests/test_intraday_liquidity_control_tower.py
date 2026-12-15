import pandas as pd
import pytest

from intraday_liquidity_control_tower import build_intraday_liquidity_control_tower


def _inputs():
    obligations = pd.DataFrame([
        {"Obligation ID":"P1","Entity":"A","Currency":"USD","Counterparty":"BANK-1","Direction":"PAY","Amount":80,"Event At":"2026-01-01 10:00","Priority":1,"Status":"CONFIRMED"},
        {"Obligation ID":"R1","Entity":"A","Currency":"USD","Counterparty":"BANK-2","Direction":"RECEIVE","Amount":50,"Event At":"2026-01-01 11:00","Priority":1,"Status":"CONFIRMED"},
        {"Obligation ID":"P2","Entity":"A","Currency":"USD","Counterparty":"BANK-3","Direction":"PAY","Amount":60,"Event At":"2026-01-01 12:00","Priority":2,"Status":"CONFIRMED"},
        {"Obligation ID":"R2","Entity":"A","Currency":"USD","Counterparty":"BANK-4","Direction":"RECEIVE","Amount":100,"Event At":"2026-01-01 09:00","Priority":1,"Status":"PENDING"},
    ])
    cash = pd.DataFrame([{"Entity":"A","Currency":"USD","Opening Cash":50}])
    funding = pd.DataFrame([
        {"Entity":"A","Currency":"USD","Funding Source":"LINE","Capacity":40,"Available At":"2026-01-01 11:30","Cost (bps)":50,"Confirmed":"YES","Available":"YES"},
        {"Entity":"A","Currency":"USD","Funding Source":"LATE REPO","Capacity":100,"Available At":"2026-01-01 13:00","Cost (bps)":100,"Confirmed":"YES","Available":"YES"},
        {"Entity":"A","Currency":"USD","Funding Source":"UNCONFIRMED","Capacity":100,"Available At":"2026-01-01 09:00","Cost (bps)":10,"Confirmed":"NO","Available":"YES"},
    ])
    return obligations, cash, funding


def test_control_tower_does_not_use_future_funding_or_pending_receipts():
    obligations, cash, funding = _inputs()
    result = build_intraday_liquidity_control_tower(obligations, cash, funding)
    payments = result["event_ladder"]
    payments = payments[payments["Event Type"] == "PAYMENT"].set_index("Reference")
    assert payments.loc["P1", "Unfunded Amount"] == pytest.approx(30)
    assert payments.loc["P2", "Funding Drawn"] == pytest.approx(10)
    assert payments.loc["P2", "Unfunded Amount"] == pytest.approx(0)
    assert result["summary"].iloc[0]["Confirmed Receipts"] == pytest.approx(50)
    assert result["funding_allocations"]["Funding Source"].tolist() == ["LINE"]


def test_control_tower_sequences_same_time_payments_by_priority_and_id():
    obligations, cash, funding = _inputs()
    extra = pd.DataFrame([
        {"Obligation ID":"P0","Entity":"A","Currency":"USD","Counterparty":"BANK-0","Direction":"PAY","Amount":20,"Event At":"2026-01-01 10:00","Priority":0,"Status":"CONFIRMED"}
    ])
    obligations = pd.concat([obligations, extra], ignore_index=True)
    result = build_intraday_liquidity_control_tower(obligations, cash, funding)
    events = result["event_ladder"]
    at_ten = events[(events["Event Type"] == "PAYMENT") & (events["Event At"] == pd.Timestamp("2026-01-01 10:00"))]
    assert at_ten["Reference"].tolist() == ["P0", "P1"]
    assert at_ten.iloc[0]["Paid Amount"] == pytest.approx(20)
    assert at_ten.iloc[1]["Paid Amount"] == pytest.approx(30)


def test_control_tower_preserves_entity_and_currency_silos():
    obligations, cash, funding = _inputs()
    obligations = pd.concat([obligations, pd.DataFrame([
        {"Obligation ID":"P-IDR","Entity":"B","Currency":"IDR","Counterparty":"BANK-X","Direction":"PAY","Amount":500,"Event At":"2026-01-01 10:00","Priority":1,"Status":"CONFIRMED"}
    ])], ignore_index=True)
    cash = pd.concat([cash, pd.DataFrame([{"Entity":"B","Currency":"IDR","Opening Cash":100},{"Entity":"A","Currency":"EUR","Opening Cash":0}])], ignore_index=True)
    funding = pd.concat([funding, pd.DataFrame([
        {"Entity":"A","Currency":"EUR","Funding Source":"OTHER-CURRENCY","Capacity":1000,"Available At":"2026-01-01 09:00","Cost (bps)":0,"Confirmed":"YES","Available":"YES"}
    ])], ignore_index=True)
    result = build_intraday_liquidity_control_tower(obligations, cash, funding)
    summary = result["summary"].set_index(["Entity", "Currency"])
    assert summary.loc[("B", "IDR"), "Unfunded Obligations"] == pytest.approx(400)
    assert summary.loc[("A", "USD"), "Unfunded Obligations"] > 0


def test_control_tower_rejects_duplicate_ids_and_missing_opening_cash():
    obligations, cash, funding = _inputs()
    with pytest.raises(ValueError, match="unique"):
        build_intraday_liquidity_control_tower(pd.concat([obligations, obligations.iloc[[0]]]), cash, funding)
    with pytest.raises(ValueError, match="Missing opening cash"):
        build_intraday_liquidity_control_tower(obligations, cash.assign(Currency="IDR"), funding)

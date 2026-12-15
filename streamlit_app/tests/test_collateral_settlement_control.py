import pandas as pd
import pytest

from collateral_settlement_control import (
    analyze_margin_call_disputes,
    analyze_settlement_receipt_liquidity,
    simulate_intraday_liquidity_stress,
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



def test_receipt_liquidity_credits_only_confirmed_receipts_at_available_time():
    obligations = pd.DataFrame([
        {"Obligation ID":"P1","Entity":"A","Currency":"USD","Counterparty":"BANK-A","Direction":"PAY",
         "Amount":80000,"Payment Cutoff":"2026-01-01 10:00","Receipt Status":"N/A",
         "Receipt Available At":"2026-01-01 09:00","Priority":1},
        {"Obligation ID":"R1","Entity":"A","Currency":"USD","Counterparty":"BANK-B","Direction":"RECEIVE",
         "Amount":50000,"Payment Cutoff":"2026-01-01 12:00","Receipt Status":"CONFIRMED",
         "Receipt Available At":"2026-01-01 11:00","Priority":1},
        {"Obligation ID":"R2","Entity":"A","Currency":"USD","Counterparty":"BANK-C","Direction":"RECEIVE",
         "Amount":40000,"Payment Cutoff":"2026-01-01 13:00","Receipt Status":"PENDING",
         "Receipt Available At":"2026-01-01 09:30","Priority":2},
    ])
    opening = pd.DataFrame([{"Entity":"A","Currency":"USD","Opening Cash":60000}])
    result = analyze_settlement_receipt_liquidity(obligations, opening)
    events = result["events"].set_index("Obligation ID")
    assert events.loc["P1", "Closing Cash"] == pytest.approx(-20000)
    assert events.loc["R1", "Closing Cash"] == pytest.approx(30000)
    assert events.loc["R2", "Closing Cash"] == pytest.approx(30000)
    assert result["total_peak_funding_shortfall"] == pytest.approx(20000)
    assert result["confirmed_receipt_count"] == 1
    assert result["pending_receipt_count"] == 1


def test_receipt_liquidity_keeps_entity_and_currency_silos():
    obligations = pd.DataFrame([
        {"Obligation ID":"P-USD","Entity":"A","Currency":"USD","Counterparty":"BANK-A","Direction":"PAY",
         "Amount":100,"Payment Cutoff":"2026-01-01 10:00","Receipt Status":"N/A",
         "Receipt Available At":"2026-01-01 09:00","Priority":1},
        {"Obligation ID":"R-IDR","Entity":"A","Currency":"IDR","Counterparty":"BANK-B","Direction":"RECEIVE",
         "Amount":1000,"Payment Cutoff":"2026-01-01 11:00","Receipt Status":"SETTLED",
         "Receipt Available At":"2026-01-01 09:00","Priority":1},
    ])
    opening = pd.DataFrame([
        {"Entity":"A","Currency":"USD","Opening Cash":50},
        {"Entity":"A","Currency":"IDR","Opening Cash":0},
    ])
    result = analyze_settlement_receipt_liquidity(obligations, opening)
    summary = result["summary"].set_index("Currency")
    assert summary.loc["USD", "Peak Funding Shortfall"] == pytest.approx(50)
    assert summary.loc["IDR", "Ending Cash"] == pytest.approx(1000)


def test_receipt_liquidity_rejects_duplicate_ids_invalid_status_fields_and_missing_opening():
    base = {"Obligation ID":"P1","Entity":"A","Currency":"USD","Counterparty":"BANK-A","Direction":"PAY",
            "Amount":100,"Payment Cutoff":"2026-01-01 10:00","Receipt Status":"N/A",
            "Receipt Available At":"2026-01-01 09:00","Priority":1}
    opening = pd.DataFrame([{"Entity":"A","Currency":"USD","Opening Cash":100}])
    duplicate = pd.DataFrame([base, base])
    with pytest.raises(ValueError, match="unique"):
        analyze_settlement_receipt_liquidity(duplicate, opening)
    invalid = pd.DataFrame([{**base, "Direction":"IN"}])
    with pytest.raises(ValueError, match="Direction"):
        analyze_settlement_receipt_liquidity(invalid, opening)
    missing_cash = pd.DataFrame([{"Entity":"A","Currency":"IDR","Opening Cash":100}])
    with pytest.raises(ValueError, match="opening cash"):
        analyze_settlement_receipt_liquidity(pd.DataFrame([base]), missing_cash)


def test_intraday_stress_models_receipt_delay_acceleration_and_payment_shock():
    obligations = pd.DataFrame([
        {"Obligation ID":"PAY1","Entity":"A","Currency":"USD","Counterparty":"BANK-A","Direction":"PAY",
         "Amount":100,"Payment Cutoff":"2026-01-01 10:00","Receipt Status":"N/A",
         "Receipt Available At":"2026-01-01 10:00","Priority":1},
        {"Obligation ID":"REC1","Entity":"A","Currency":"USD","Counterparty":"BANK-B","Direction":"RECEIVE",
         "Amount":100,"Payment Cutoff":"2026-01-01 12:00","Receipt Status":"CONFIRMED",
         "Receipt Available At":"2026-01-01 11:00","Priority":1},
    ])
    opening = pd.DataFrame([{"Entity":"A","Currency":"USD","Opening Cash":50}])
    scenarios = pd.DataFrame([
        {"Scenario":"BASE","Receipt Delay Hours":0,"Payment Acceleration Hours":0,"Receipt Failure (%)":0,"Payment Shock (%)":0},
        {"Scenario":"DELAY","Receipt Delay Hours":3,"Payment Acceleration Hours":0,"Receipt Failure (%)":0,"Payment Shock (%)":0},
        {"Scenario":"COMBINED","Receipt Delay Hours":3,"Payment Acceleration Hours":1,"Receipt Failure (%)":50,"Payment Shock (%)":20},
    ])
    result = simulate_intraday_liquidity_stress(obligations, opening, scenarios)
    summary = result["scenario_summary"]
    assert summary.loc[summary["Scenario"] == "BASE", "Peak Funding Shortfall"].iloc[0] == pytest.approx(50)
    assert summary.loc[summary["Scenario"] == "DELAY", "Peak Funding Shortfall"].iloc[0] == pytest.approx(50)
    assert summary.loc[summary["Scenario"] == "COMBINED", "Peak Funding Shortfall"].iloc[0] == pytest.approx(70)
    assert result["worst_peak_funding_shortfall"] == pytest.approx(70)


def test_intraday_stress_full_receipt_failure_excludes_receipt_and_validates_scenarios():
    obligations = pd.DataFrame([
        {"Obligation ID":"REC1","Entity":"A","Currency":"USD","Counterparty":"BANK-B","Direction":"RECEIVE",
         "Amount":100,"Payment Cutoff":"2026-01-01 12:00","Receipt Status":"CONFIRMED",
         "Receipt Available At":"2026-01-01 11:00","Priority":1},
    ])
    opening = pd.DataFrame([{"Entity":"A","Currency":"USD","Opening Cash":10}])
    scenario = pd.DataFrame([
        {"Scenario":"FAIL","Receipt Delay Hours":0,"Payment Acceleration Hours":0,"Receipt Failure (%)":100,"Payment Shock (%)":0}
    ])
    result = simulate_intraday_liquidity_stress(obligations, opening, scenario)
    assert result["scenario_summary"].iloc[0]["Ending Cash"] == pytest.approx(10)
    invalid = scenario.assign(**{"Receipt Failure (%)":101})
    with pytest.raises(ValueError, match="between 0 and 100"):
        simulate_intraday_liquidity_stress(obligations, opening, invalid)

import pandas as pd
import pytest

from streamlit_app.payment_recovery_orchestration import orchestrate_payment_recovery


def payment(**overrides):
    row = {"Payment ID":"P-1","Transaction ID":"T-1","Entity":"FUND-A","Currency":"USD",
           "Counterparty":"BANK-A","Amount":100.0,"Due At":"2026-12-15 09:00",
           "Payment Status":"FAILED","Attempt Count":1,"Max Attempts":3,
           "Next Retry At":"2026-12-15 09:30","Retry Window End":"2026-12-15 16:00",
           "Idempotency Key":"KEY-1","Recovery Route":"SAME_RAIL_REPAIR"}
    row.update(overrides)
    return pd.DataFrame([row])


def rail(**overrides):
    row = {"Transaction ID":"T-1","Payment ID":"P-1","Entity":"FUND-A","Currency":"USD",
           "Counterparty":"BANK-A","Amount":100.0,"Observed At":"2026-12-15 09:05","Rail Status":"FAILED"}
    row.update(overrides)
    return pd.DataFrame([row])


def test_retry_is_proposed_only_when_all_gates_pass():
    result = orchestrate_payment_recovery(payment(), rail(), "2026-12-15 10:00")
    row = result["retry_plan"].iloc[0]
    assert row["Retry Eligible"]
    assert row["Proposed Attempt"] == 2
    assert result["summary"]["retry_amount"] == 100.0


@pytest.mark.parametrize("changes,reason", [
    ({"Payment Status":"SETTLED"}, "TERMINAL_STATUS"),
    ({"Attempt Count":3}, "MAX_ATTEMPTS_REACHED"),
    ({"Next Retry At":"2026-12-15 11:00"}, "RETRY_NOT_YET_DUE"),
    ({"Retry Window End":"2026-12-15 09:45"}, "RETRY_WINDOW_EXPIRED"),
    ({"Next Retry At":""}, "RETRY_TIME_NOT_SET"),
])
def test_retry_gates_block_ineligible_payments(changes, reason):
    result = orchestrate_payment_recovery(payment(**changes), rail(), "2026-12-15 10:00")
    assert not result["retry_plan"].iloc[0]["Retry Eligible"]
    assert reason in result["retry_plan"].iloc[0]["Blocked By"]


def test_reconciliation_flags_counterparty_currency_amount_and_status_breaks():
    r = rail(Counterparty="BANK-B", Currency="IDR", Amount=101.0, **{"Rail Status":"SETTLED"})
    result = orchestrate_payment_recovery(payment(), r, "2026-12-15 10:00")
    assert result["reconciliation"].iloc[0]["Reconciliation Status"] == "IDENTITY_OR_AMOUNT_BREAK"
    assert "Counterparty" in result["reconciliation"].iloc[0]["Exception"]


def test_entity_and_currency_are_not_net_or_cross_matched():
    p = pd.concat([payment(), payment(**{"Payment ID":"P-2","Transaction ID":"T-2","Entity":"FUND-B","Currency":"IDR","Counterparty":"BANK-B","Idempotency Key":"KEY-2"})], ignore_index=True)
    r = pd.concat([rail(), rail(**{"Transaction ID":"T-2","Payment ID":"P-2","Entity":"FUND-B","Currency":"IDR","Counterparty":"BANK-B"})], ignore_index=True)
    result = orchestrate_payment_recovery(p, r, "2026-12-15 10:00")
    assert result["reconciliation"]["Reconciliation Status"].tolist() == ["MATCHED", "MATCHED"]
    assert set(result["retry_plan"]["Currency"]) == {"USD", "IDR"}


def test_duplicate_ids_and_idempotency_keys_are_rejected():
    with pytest.raises(ValueError, match="Idempotency Key"):
        orchestrate_payment_recovery(payment(), rail(), "2026-12-15 10:00")
    p = pd.concat([payment(), payment(**{"Payment ID":"P-2","Transaction ID":"T-2"})], ignore_index=True)
    with pytest.raises(ValueError, match="Idempotency Key"):
        orchestrate_payment_recovery(p, rail(), "2026-12-15 10:00")

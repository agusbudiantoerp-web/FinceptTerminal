import pandas as pd
import pytest

from streamlit_app.corporate_action_event_intelligence import (
    estimate_event_impact, normalize_event_register,
)

def row(**overrides):
    data = dict(event_id="EV-1", symbol="BBCA.JK", event_type="DIVIDEND",
                announcement_date="2026-01-01", ex_date="2026-02-01",
                record_date="2026-02-02", payment_date="2026-02-20",
                status="CONFIRMED", currency="IDR", cash_per_share=100)
    data.update(overrides)
    return data

def test_normalize_register_dates_and_optional_numeric_columns():
    out = normalize_event_register(pd.DataFrame([row()]))
    assert out.iloc[0]["event_id"] == "EV-1"
    assert out.iloc[0]["cash_per_share"] == 100
    assert out.iloc[0]["stock_ratio"] == 0

def test_duplicate_event_ids_rejected():
    with pytest.raises(ValueError, match="unik"):
        normalize_event_register(pd.DataFrame([row(), row(symbol="TLKM.JK")]))

def test_invalid_date_and_type_rejected():
    with pytest.raises(ValueError, match="tanggal"):
        normalize_event_register(pd.DataFrame([row(ex_date="not-a-date")]))
    with pytest.raises(ValueError, match="tidak didukung"):
        normalize_event_register(pd.DataFrame([row(event_type="FAKE_EVENT")]))

def test_dividend_rights_and_merger_estimates():
    assert estimate_event_impact(row(), 100)["estimated_cash"] == pytest.approx(10000)
    rights = estimate_event_impact(row(event_type="RIGHTS_ISSUE", rights_ratio=0.2,
                                       subscription_price=500), 100)
    assert rights["estimated_subscription_funding"] == pytest.approx(10000)
    assert rights["estimated_shares_after"] == pytest.approx(120)
    merger = estimate_event_impact(row(event_type="MERGER", stock_ratio=0.5,
                                       cash_per_share=200), 100)
    assert merger["estimated_shares_after"] == pytest.approx(50)
    assert merger["estimated_cash"] == pytest.approx(20000)

def test_split_offer_and_spin_off_estimates():
    split = estimate_event_impact(row(event_type="SPLIT", stock_ratio=5), 100)
    assert split["estimated_shares_after"] == pytest.approx(500)
    offer = estimate_event_impact(row(event_type="TENDER_OFFER", offer_price=1200), 100)
    assert offer["estimated_offer_value"] == pytest.approx(120000)
    spin = estimate_event_impact(row(event_type="SPIN_OFF", child_shares_per_parent=0.25), 100)
    assert spin["estimated_child_shares"] == pytest.approx(25)

def test_negative_or_nonfinite_inputs_rejected():
    with pytest.raises(ValueError, match="tidak negatif"):
        normalize_event_register(pd.DataFrame([row(cash_per_share=-1)]))
    with pytest.raises(ValueError, match="finite"):
        estimate_event_impact(row(), float("inf"))

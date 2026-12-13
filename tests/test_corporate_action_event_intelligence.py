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

def test_rejects_non_iso_and_non_chronological_dates():
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        normalize_event_register(pd.DataFrame([row(ex_date="02/01/2026")]))
    with pytest.raises(ValueError, match="kronologis"):
        normalize_event_register(pd.DataFrame([row(record_date="2026-01-15")]))

def test_rejects_invalid_numeric_text_and_missing_event_terms():
    with pytest.raises(ValueError, match="numerik tidak valid"):
        normalize_event_register(pd.DataFrame([row(cash_per_share="one hundred")]))
    with pytest.raises(ValueError, match="Terms numerik"):
        normalize_event_register(pd.DataFrame([row(cash_per_share=0)]))

def test_rejects_invalid_source_url():
    with pytest.raises(ValueError, match="HTTP"):
        normalize_event_register(pd.DataFrame([row(source_url="javascript:alert(1)")]))


def test_impact_rejects_boolean_and_overflowing_share_quantities():
    with pytest.raises(ValueError, match="finite"):
        estimate_event_impact(row(), True)
    with pytest.raises(ValueError, match="rentang numerik"):
        estimate_event_impact(row(event_type="DIVIDEND", cash_per_share=1e308), 1e308)


def test_impact_rejects_boolean_event_terms():
    event = row()
    event["cash_per_share"] = True
    with pytest.raises(ValueError, match="angka finite"):
        estimate_event_impact(event, 100)

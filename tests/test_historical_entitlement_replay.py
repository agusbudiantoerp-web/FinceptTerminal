import pytest

from streamlit_app.portfolio_ledger import create_account
from streamlit_app.rights_subscription import apply_rights_subscription
from streamlit_app.corporate_action_processor import apply_share_ratio
from streamlit_app.cash_in_lieu import post_cash_in_lieu
from streamlit_app.historical_entitlement_replay import reconstruct_historical_position


def test_replay_rights_split_and_cash_in_lieu(tmp_path):
    db = tmp_path / "replay.sqlite3"
    create_account("REPLAY", "Replay Test", 100000, "IDR", db)
    apply_rights_subscription("REPLAY", "R-1", "BBCA.JK", 10, 100, "IDR", 0, db)
    apply_share_ratio("REPLAY", "BBCA.JK", "S-1", "STOCK_SPLIT", 2, db)
    post_cash_in_lieu("REPLAY", "C-1", "BBCA.JK", 1, 120, "IDR", 0, db)

    result = reconstruct_historical_position("REPLAY", "BBCA.JK", "2099-12-31", db)
    assert result["reliable"] is True
    assert result["quantity"] == pytest.approx(19)
    assert result["transaction_count"] == 3


def test_replay_respects_as_of_date(tmp_path):
    db = tmp_path / "replay.sqlite3"
    create_account("REPLAY", "Replay Test", 100000, "IDR", db)
    apply_rights_subscription("REPLAY", "R-1", "BBCA.JK", 10, 100, "IDR", 0, db)
    result = reconstruct_historical_position("REPLAY", "BBCA.JK", "2000-01-01", db)
    assert result["reliable"] is True
    assert result["quantity"] == pytest.approx(0)
    assert result["transaction_count"] == 0


def test_replay_rejects_unknown_transaction_type_as_unreliable(tmp_path):
    from streamlit_app.portfolio_ledger import _db, _now, initialize_ledger
    import json

    db = tmp_path / "replay.sqlite3"
    create_account("REPLAY", "Replay Test", 100000, "IDR", db)
    initialize_ledger(db)
    with _db(db) as conn:
        conn.execute(
            """INSERT INTO portfolio_transactions
               (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,fees,cash_delta,realized_pnl,payload_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            ("U-1", "REPLAY", "U-1", _now(), "BBCA.JK", "UNKNOWN_ACTION", 5, 0, 0, 0, 0, json.dumps({})),
        )
    result = reconstruct_historical_position("REPLAY", "BBCA.JK", "2099-12-31", db)
    assert result["reliable"] is False
    assert result["quantity"] is None
    assert result["unsupported_events"][0]["side"] == "UNKNOWN_ACTION"


def test_invalid_date_and_account_rejected(tmp_path):
    db = tmp_path / "replay.sqlite3"
    create_account("REPLAY", "Replay Test", 100000, "IDR", db)
    with pytest.raises(ValueError, match="ISO"):
        reconstruct_historical_position("REPLAY", "BBCA.JK", "not-a-date", db)
    with pytest.raises(ValueError, match="tidak ditemukan"):
        reconstruct_historical_position("MISSING", "BBCA.JK", "2099-12-31", db)

import sqlite3

from fx_cash_ledger import create_account, post_cash_movement, post_fx_conversion
from fx_cash_reconciliation import audit_fx_cash_ledger


def test_balances_reconcile_to_journal_after_fx_activity(tmp_path):
    db = tmp_path / "fx.sqlite"
    create_account("A", "Global", "IDR", db)
    post_cash_movement("A", "fund", "IDR", 1500000, 1, "DEPOSIT", "funding", db)
    post_fx_conversion("A", "conv", "IDR", 1500000, "USD", 100, 1, 15000, 0, "convert", db)
    result = audit_fx_cash_ledger("A", db)
    assert result["status"] == "PASS"
    assert result["exceptions"].empty
    assert set(result["balances"]["status"]) == {"MATCHED"}


def test_incomplete_conversion_pair_is_flagged(tmp_path):
    db = tmp_path / "fx.sqlite"
    create_account("A", "Global", "IDR", db)
    with sqlite3.connect(db) as conn:
        conn.execute("""INSERT INTO fx_cash_journal
            (reference_key,account_id,timestamp_utc,event_type,currency,quantity_delta,
             base_cost_delta,base_value,realized_fx,description,payload_json)
            VALUES ('broken:OUT','A','2026-12-12T00:00:00+00:00','FX_CONVERSION_OUT',
                    'USD',-1,-15000,15000,0,'broken','{}')""")
    result = audit_fx_cash_ledger("A", db)
    assert result["status"] == "EXCEPTIONS"
    assert "INCOMPLETE_CONVERSION" in set(result["exceptions"]["type"])


def test_balance_table_corruption_is_flagged(tmp_path):
    db = tmp_path / "fx.sqlite"
    create_account("A", "Global", "IDR", db)
    post_cash_movement("A", "fund", "USD", 10, 15000, "DEPOSIT", "funding", db)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE fx_cash_balances SET quantity=9 WHERE account_id='A' AND currency='USD'")
    result = audit_fx_cash_ledger("A", db)
    assert result["status"] == "EXCEPTIONS"
    assert "BALANCE_MISMATCH" in set(result["exceptions"]["type"])


def test_audit_normalizes_account_and_validates_tolerance(tmp_path):
    db = tmp_path / "fx.sqlite"
    create_account("A", "Global", "IDR", db)
    post_cash_movement("A", "fund", "USD", 10, 15000, "DEPOSIT", "funding", db)
    assert audit_fx_cash_ledger(" a ", db)["status"] == "PASS"
    for tolerance in (True, -1, float("inf"), float("nan")):
        try:
            audit_fx_cash_ledger("A", db, tolerance=tolerance)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid tolerance should be rejected")


def test_invalid_nonfinite_journal_row_is_reported(tmp_path):
    db = tmp_path / "fx.sqlite"
    create_account("A", "Global", "IDR", db)
    with sqlite3.connect(db) as conn:
        conn.execute("""INSERT INTO fx_cash_journal
            (reference_key,account_id,timestamp_utc,event_type,currency,quantity_delta,
             base_cost_delta,base_value,realized_fx,description,payload_json)
            VALUES ('bad','A','2026-12-12T00:00:00+00:00','DEPOSIT',
                    'USD',1e999,15000,15000,0,'bad','{}')""")
    result = audit_fx_cash_ledger("A", db)
    assert result["status"] == "EXCEPTIONS"
    assert "INVALID_JOURNAL_ROW" in set(result["exceptions"]["type"])


def test_blank_account_id_is_rejected(tmp_path):
    db = tmp_path / "fx.sqlite"
    create_account("A", "Global", "IDR", db)
    try:
        audit_fx_cash_ledger(" ", db)
    except ValueError as exc:
        assert "wajib" in str(exc)
    else:
        raise AssertionError("Blank account must be rejected")

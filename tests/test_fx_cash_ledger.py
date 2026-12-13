import pytest
import sqlite3

from fx_cash_ledger import create_account, post_cash_movement, post_fx_conversion, account_snapshot


def test_deposit_and_withdrawal_realize_fx(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    post_cash_movement("A","dep-usd","USD",100,15000,"DEPOSIT","funding",db)
    result=post_cash_movement("A","wd-usd","USD",20,15500,"WITHDRAWAL","withdrawal",db)
    assert result["balance"] == 80
    assert result["realized_fx"] == pytest.approx(10000)
    snap=account_snapshot("A",db)
    assert snap["balances"][0]["base_cost"] == pytest.approx(1200000)


def test_conversion_moves_balances_and_realizes_fx(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    post_cash_movement("A","fund","IDR",1500000,1,"DEPOSIT","fund",db)
    result=post_fx_conversion("A","conv1","IDR",1500000,"USD",100,1,15000,0,"buy USD",db)
    assert result["realized_fx"] == pytest.approx(0)
    balances={x["currency"]:x for x in account_snapshot("A",db)["balances"]}
    assert balances["IDR"]["quantity"] == 0
    assert balances["USD"]["quantity"] == 100
    assert balances["USD"]["base_cost"] == pytest.approx(1500000)


def test_insufficient_balance_and_duplicate_reference(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    with pytest.raises(ValueError,match="tidak cukup"):
        post_cash_movement("A","wd","USD",1,15000,"WITHDRAWAL","wd",db)
    post_cash_movement("A","dep","USD",10,15000,"DEPOSIT","fund",db)
    assert post_cash_movement("A","dep","USD",10,15000,"DEPOSIT","fund",db)["status"] == "duplicate"


def test_conversion_duplicate_and_currency_validation(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    post_cash_movement("A","fund","USD",10,15000,"DEPOSIT","fund",db)
    post_fx_conversion("A","c","USD",5,"SGD",6,15000,11000,0,"convert",db)
    assert post_fx_conversion("A","c","USD",5,"SGD",6,15000,11000,0,"convert",db)["status"] == "duplicate"
    with pytest.raises(ValueError,match="berbeda"):
        post_fx_conversion("A","same","USD",1,"USD",1,1,1,0,"same",db)


def test_conversion_realized_gain_and_fee(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    post_cash_movement("A","fund","USD",100,15000,"DEPOSIT","fund",db)
    result=post_fx_conversion("A","conv","USD",100,"SGD",200,15000,11000,10000,"convert",db)
    # Source carrying cost 1,500,000; destination fair value 2,200,000; fee 10,000.
    assert result["realized_fx"] == pytest.approx(690000)
    snap=account_snapshot("A",db)
    assert len(snap["journal"]) == 3


def test_partial_conversion_journal_blocks_retry_without_balance_change(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    post_cash_movement("A","fund","USD",10,15000,"DEPOSIT","fund",db)
    with sqlite3.connect(db) as conn:
        conn.execute("""INSERT INTO fx_cash_journal
            (reference_key,account_id,timestamp_utc,event_type,currency,quantity_delta,
             base_cost_delta,base_value,realized_fx,description,payload_json)
            VALUES ('partial:OUT','A','2026-12-12T00:00:00+00:00','FX_CONVERSION_OUT',
                    'USD',-5,-75000,75000,0,'partial','{}')""")
    before=account_snapshot("A",db)["balances"]
    with pytest.raises(sqlite3.IntegrityError,match="tidak lengkap"):
        post_fx_conversion("A","partial","USD",5,"SGD",6,15000,11000,0,"retry",db)
    after=account_snapshot("A",db)["balances"]
    assert after == before


@pytest.mark.parametrize("value", [True, False])
def test_cash_movement_rejects_boolean_amount_and_rate(tmp_path, value):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    with pytest.raises(ValueError, match="boolean"):
        post_cash_movement("A","bool-amount","USD",value,15000,"DEPOSIT","test",db)
    with pytest.raises(ValueError, match="boolean"):
        post_cash_movement("A","bool-rate","USD",10,value,"DEPOSIT","test",db)


def test_cash_movement_rejects_base_value_overflow_before_posting(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    with pytest.raises(ValueError, match="overflow"):
        post_cash_movement("A","overflow","USD",1e308,1e308,"DEPOSIT","test",db)
    assert account_snapshot("A",db)["balances"] == []


def test_conversion_rejects_boolean_fee_and_overflow_atomically(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("A","Global","IDR",db)
    post_cash_movement("A","fund","USD",10,15000,"DEPOSIT","fund",db)
    before=account_snapshot("A",db)
    with pytest.raises(ValueError, match="boolean"):
        post_fx_conversion("A","bool-fee","USD",1,"SGD",1,15000,11000,True,"convert",db)
    with pytest.raises(ValueError, match="non-finite|overflow"):
        post_fx_conversion("A","overflow","USD",10,"SGD",1e308,15000,1e308,0,"convert",db)
    after=account_snapshot("A",db)
    assert after["balances"] == before["balances"]
    assert len(after["journal"]) == len(before["journal"])


def test_snapshot_normalizes_account_id_and_rejects_blank(tmp_path):
    db=tmp_path/"fx.sqlite"
    create_account("a","Global","IDR",db)
    assert account_snapshot(" a ",db)["account"]["account_id"] == "A"
    with pytest.raises(ValueError, match="wajib"):
        account_snapshot(" ",db)

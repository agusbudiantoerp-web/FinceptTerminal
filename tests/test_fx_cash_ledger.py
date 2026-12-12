import pytest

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

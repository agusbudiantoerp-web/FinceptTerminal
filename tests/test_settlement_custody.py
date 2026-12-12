import pandas as pd
import pytest

from settlement_custody import reconcile_settlements, reconcile_custody_positions


def trade():
    return pd.DataFrame([{"Trade Ref":"T1","Account":"A1","Settle Date":"2026-12-14","Symbol":"BBCA","Side":"BUY","Quantity":100,"Price":9000,"Currency":"IDR","Net Amount":900000}])


def custodian():
    return pd.DataFrame([{"Trade Ref":"T1","Account":"A1","Settle Date":"2026-12-14","Symbol":"BBCA","Side":"BUY","Quantity":100,"Price":9000,"Currency":"IDR","Net Amount":900000,"Settlement Status":"SETTLED"}])


def test_matched_settlement():
    result=reconcile_settlements(trade(),custodian())
    assert result.iloc[0]["Reconciliation Status"]=="MATCHED_SETTLED"


def test_pending_settlement_flagged():
    c=custodian()
    c.loc[0,"Settlement Status"]="FAILED"
    assert reconcile_settlements(trade(),c).iloc[0]["Reconciliation Status"]=="PENDING_OR_FAILED"


def test_missing_custodian_trade_flagged():
    c=custodian().iloc[0:0]
    assert reconcile_settlements(trade(),c).iloc[0]["Reconciliation Status"]=="MISSING_AT_CUSTODIAN"


def test_position_quantity_break():
    fields=["Account","Custodian","Symbol","Currency","Quantity","Market Value"]
    a=pd.DataFrame([["A1","C1","BBCA","IDR",100,900000]],columns=fields)
    b=pd.DataFrame([["A1","C1","BBCA","IDR",90,810000]],columns=fields)
    out=reconcile_custody_positions(a,b)
    assert out.iloc[0]["Reconciliation Status"]=="QUANTITY_BREAK"
    assert out.iloc[0]["Quantity Difference"]==10


from settlement_custody import (calculate_securities_lending, analyze_repo_financing,
                                 build_settlement_liquidity_exposure)


def test_securities_lending_inventory_and_collateral_metrics():
    p=pd.DataFrame([{"Account":"A","Symbol":"ABC","Currency":"USD","Custody Quantity":1000,"Lendable %":50}])
    l=pd.DataFrame([{"Loan Ref":"L1","Account":"A","Symbol":"ABC","Currency":"USD","Quantity":400,"Loan Market Value":400,"Direction":"LEND","Fee Rate %":2,"Start Date":"2026-12-01","Due Date":"2026-12-10","Collateral Value":450,"Collateral Haircut %":10}])
    out=calculate_securities_lending(p,l)
    assert out["positions"].iloc[0]["Available to Lend"]==pytest.approx(100)
    assert out["annualized_lending_fee"]==pytest.approx(8)
    assert out["collateral_shortfall"]==pytest.approx(0)


def test_securities_lending_rejects_overloan_and_bad_direction():
    p=pd.DataFrame([{"Account":"A","Symbol":"ABC","Currency":"USD","Custody Quantity":100,"Lendable %":50}])
    l=pd.DataFrame([{"Loan Ref":"L1","Account":"A","Symbol":"ABC","Currency":"USD","Quantity":80,"Loan Market Value":80,"Direction":"LEND","Fee Rate %":2,"Start Date":"2026-12-01","Due Date":"2026-12-10","Collateral Value":90,"Collateral Haircut %":5}])
    out=calculate_securities_lending(p,l)
    assert out["over_lent_quantity"]==pytest.approx(30)
    l.loc[0,"Direction"]="UNKNOWN"
    with pytest.raises(ValueError): calculate_securities_lending(p,l)


def test_repo_financing_haircut_and_cost():
    d=pd.DataFrame([{"Repo Ref":"R1","Counterparty":"BANK","Currency":"USD","Direction":"REPO","Start Date":"2026-12-01","Maturity Date":"2026-12-31","Cash Principal":100000,"Collateral Market Value":120000,"Haircut %":10,"Annual Repo Rate %":6}])
    out=analyze_repo_financing(d)
    assert out["trades"].iloc[0]["Collateral After Haircut"]==pytest.approx(108000)
    assert out["total_financing_cost"]==pytest.approx(500)
    assert out["collateral_deficit"]==pytest.approx(0)


def test_repo_rejects_maturity_and_invalid_haircut():
    d=pd.DataFrame([{"Repo Ref":"R1","Counterparty":"BANK","Currency":"USD","Direction":"REPO","Start Date":"2026-12-01","Maturity Date":"2026-12-31","Cash Principal":100000,"Collateral Market Value":120000,"Haircut %":10,"Annual Repo Rate %":6}])
    d.loc[0,"Maturity Date"]="2026-11-30"
    with pytest.raises(ValueError): analyze_repo_financing(d)
    d.loc[0,"Maturity Date"]="2026-12-31"; d.loc[0,"Haircut %"]=101
    with pytest.raises(ValueError): analyze_repo_financing(d)


def test_settlement_cash_exposure_by_date_and_currency():
    i=trade(); c=custodian()
    out=build_settlement_liquidity_exposure(i,c)
    assert out["total_buy_funding"]==pytest.approx(900000)
    assert out["total_sell_receipts"]==pytest.approx(0)
    assert out["exposure"].iloc[0]["Net Settlement Cash"]==pytest.approx(-900000)


from settlement_custody import analyze_prime_brokerage


def test_prime_brokerage_exposure_and_financing_cost():
    d=pd.DataFrame([{"Account":"PB1","Currency":"USD","Gross Long Market Value":1000000,"Gross Short Market Value":200000,"Debit Balance":100000,"Credit Balance":50000,"Financing Rate %":8,"Short Rebate %":2,"Initial Margin %":50,"Maintenance Margin %":30}])
    out=analyze_prime_brokerage(d)
    assert out["gross_exposure"]==pytest.approx(1200000)
    assert out["net_exposure"]==pytest.approx(800000)
    assert out["annual_net_financing_cost"]==pytest.approx(8000-4000)
    assert out["maintenance_margin"]==pytest.approx(360000)


def test_prime_brokerage_rejects_invalid_margin_and_duplicate_account():
    d=pd.DataFrame([{"Account":"PB1","Currency":"USD","Gross Long Market Value":1000,"Gross Short Market Value":0,"Debit Balance":0,"Credit Balance":0,"Financing Rate %":8,"Short Rebate %":2,"Initial Margin %":20,"Maintenance Margin %":30}])
    with pytest.raises(ValueError): analyze_prime_brokerage(d)
    d.loc[0,"Maintenance Margin %"]=10
    d=pd.concat([d,d],ignore_index=True)
    with pytest.raises(ValueError): analyze_prime_brokerage(d)

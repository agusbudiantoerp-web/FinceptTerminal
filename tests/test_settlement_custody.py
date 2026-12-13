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


from settlement_custody import (analyze_settlement_fails, analyze_ccp_margin,
    evaluate_stock_borrow_locates, reconcile_corporate_action_custody)


def test_settlement_fails_aging_and_penalty():
    d=pd.DataFrame([{"Fail Ref":"F1","Trade Ref":"T1","Account":"A","Currency":"USD","Fail Date":(pd.Timestamp.today()-pd.Timedelta(days=10)).date(),"Expected Settle Date":"2026-12-20","Open Quantity":100,"Reference Price":10,"Fail Reason":"NO_DELIVERY","Status":"OPEN"}])
    out=analyze_settlement_fails(d,3.6)
    assert out["total_fail_market_value"]==pytest.approx(1000)
    assert out["estimated_penalty"]==pytest.approx(1)
    assert out["escalations"]==1


def test_ccp_margin_stress_flags_shortfall():
    d=pd.DataFrame([{"Clearing Member":"CM1","Currency":"USD","Net Exposure":1000000,"Initial Margin Posted":10000,"Eligible Collateral":0,"Haircut %":0,"Default Fund Contribution":5000}])
    out=analyze_ccp_margin(d,2,10)
    assert out["members_in_shortfall"]==1
    assert out["total_margin_shortfall"]==pytest.approx(110000)


def test_stock_borrow_locate_partial_and_unavailable():
    i=pd.DataFrame([{"Lender":"L1","Symbol":"ABC","Currency":"USD","Available Quantity":40,"Borrow Fee %":1,"Recallable":"YES"}])
    r=pd.DataFrame([{"Locate Ref":"R1","Account":"A","Symbol":"ABC","Currency":"USD","Requested Quantity":50,"Max Fee %":2}])
    out=evaluate_stock_borrow_locates(i,r)
    assert out.iloc[0]["Locate Status"]=="PARTIAL"
    assert out.iloc[0]["Unfilled Quantity"]==pytest.approx(10)


def test_corporate_action_custody_reconciliation_break():
    cols=["Event ID","Account","Symbol","Currency","Event Type","Entitled Quantity","Cash Entitlement","Status"]
    a=pd.DataFrame([["E1","A","ABC","USD","DIVIDEND",100,20,"PAID"]],columns=cols)
    b=pd.DataFrame([["E1","A","ABC","USD","DIVIDEND",100,18,"PAID"]],columns=cols)
    out=reconcile_corporate_action_custody(a,b)
    assert out.iloc[0]["Reconciliation Status"]=="BREAK"


def test_stock_borrow_locates_do_not_overallocate_shared_inventory():
    i=pd.DataFrame([{"Lender":"L1","Symbol":"ABC","Currency":"USD","Available Quantity":50,"Borrow Fee %":1,"Recallable":"YES"}])
    r=pd.DataFrame([
        {"Locate Ref":"R1","Account":"A1","Symbol":"ABC","Currency":"USD","Requested Quantity":40,"Max Fee %":2},
        {"Locate Ref":"R2","Account":"A2","Symbol":"ABC","Currency":"USD","Requested Quantity":40,"Max Fee %":2},
    ])
    out=evaluate_stock_borrow_locates(i,r)
    assert out["Located Quantity"].sum()==pytest.approx(50)
    assert out.iloc[1]["Locate Status"]=="PARTIAL"
    assert out.iloc[1]["Unfilled Quantity"]==pytest.approx(30)


from settlement_custody import (allocate_triparty_collateral, process_margin_call_disputes,
    calculate_settlement_netting, reconcile_custody_cash, predict_settlement_fail_risk)


def test_triparty_collateral_prefers_liquid_asset_and_reports_shortfall():
    d=pd.DataFrame([{"Account":"A","Currency":"USD","Asset ID":"B","Market Value":100,"Haircut %":10,"Eligible":"YES","Liquidity Rank":2},{"Account":"A","Currency":"USD","Asset ID":"C","Market Value":80,"Haircut %":0,"Eligible":"YES","Liquidity Rank":1}])
    x=allocate_triparty_collateral(d,100)
    assert x["allocation"].iloc[0]["Asset ID"]=="C"
    assert x["allocated_credit"]==pytest.approx(100)


def test_margin_dispute_register_calculates_open_dispute_and_payable():
    d=pd.DataFrame([{"Call ID":"M1","Counterparty":"BANK","Currency":"USD","Call Amount":100,"Disputed Amount":40,"Status":"DISPUTED","Reason":"PRICE","Resolution Amount":10}])
    x=process_margin_call_disputes(d)
    assert x.iloc[0]["Outstanding Dispute"]==30
    assert x.iloc[0]["Undisputed Payable"]==60


def test_settlement_netting_offsets_counterparty_payments():
    d=pd.DataFrame([{"Settlement ID":"1","Counterparty":"BANK","Currency":"USD","Settle Date":"2026-12-15","Direction":"PAY","Amount":100},{"Settlement ID":"2","Counterparty":"BANK","Currency":"USD","Settle Date":"2026-12-15","Direction":"RECEIVE","Amount":70}])
    x=calculate_settlement_netting(d)
    assert x["net_funding"]==pytest.approx(30)
    assert x["netting_benefit"]==pytest.approx(140)


def test_custody_cash_reconciliation_detects_balance_break():
    cols=["Account","Custodian","Currency","Value Date","Opening Balance","Receipts","Payments","Closing Balance"]
    a=pd.DataFrame([["A","C","USD","2026-12-15",100,50,20,130]],columns=cols)
    b=pd.DataFrame([["A","C","USD","2026-12-15",100,50,20,125]],columns=cols)
    assert reconcile_custody_cash(a,b).iloc[0]["Reconciliation Status"]=="BREAK"


def test_fail_risk_triage_scores_old_open_delivery_fail_as_high():
    d=pd.DataFrame([{"Fail Ref":"F1","Trade Ref":"T1","Account":"A","Currency":"USD","Fail Date":pd.Timestamp.today()-pd.Timedelta(days=8),"Expected Settle Date":"2026-12-01","Open Quantity":100,"Reference Price":10,"Fail Reason":"SECURITIES_NOT_DELIVERED","Status":"OPEN"}])
    x=predict_settlement_fail_risk(d)
    assert x.iloc[0]["Risk Tier"]=="HIGH"


def test_settlement_reconciliation_rejects_boolean_fields_and_tolerances():
    bad = trade(); bad["Quantity"] = bad["Quantity"].astype(object); bad.loc[0, "Quantity"] = True
    with pytest.raises(ValueError, match="boolean"):
        reconcile_settlements(bad, custodian())
    with pytest.raises(ValueError, match="boolean"):
        reconcile_settlements(trade(), custodian(), quantity_tolerance=True)


def test_custody_position_reconciliation_rejects_duplicate_columns():
    duplicate = pd.DataFrame([[ "A1", "C1", "BBCA", "IDR", 100, 900000, 1 ]], columns=["Account", "Custodian", "Symbol", "Currency", "Quantity", "Market Value", "Account"])
    with pytest.raises(ValueError, match="unique"):
        reconcile_custody_positions(duplicate, duplicate)

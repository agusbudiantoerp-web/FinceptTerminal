from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

TRADE_FIELDS = ["Trade Ref", "Account", "Settle Date", "Symbol", "Side", "Quantity", "Price", "Currency", "Net Amount"]
CUSTODY_FIELDS = ["Trade Ref", "Account", "Settle Date", "Symbol", "Side", "Quantity", "Price", "Currency", "Net Amount", "Settlement Status"]
POSITION_FIELDS = ["Account", "Custodian", "Symbol", "Currency", "Quantity", "Market Value"]


def _normalize(frame: pd.DataFrame, required: list[str], label: str) -> pd.DataFrame:
    if frame is None or not set(required).issubset(frame.columns):
        raise ValueError(f"{label} wajib memiliki kolom: {', '.join(required)}.")
    data = frame[required].copy()
    for col in ["Trade Ref", "Account", "Symbol", "Side", "Currency"]:
        if col in data:
            data[col] = data[col].astype(str).str.strip().str.upper()
    if "Settle Date" in data:
        data["Settle Date"] = pd.to_datetime(data["Settle Date"], errors="coerce").dt.normalize()
    for col in ["Quantity", "Price", "Net Amount", "Market Value"]:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    if data.isna().any().any():
        raise ValueError(f"{label}: terdapat nilai kosong atau format tanggal/angka tidak valid.")
    for col in ["Quantity", "Price", "Net Amount", "Market Value"]:
        if col in data and not np.isfinite(data[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: {col} harus finite.")
    return data


def reconcile_settlements(internal: pd.DataFrame, custodian: pd.DataFrame,
                          quantity_tolerance: float = 1e-6,
                          amount_tolerance: float = 1.0) -> pd.DataFrame:
    left = _normalize(internal, TRADE_FIELDS, "Internal trade blotter")
    right = _normalize(custodian, CUSTODY_FIELDS, "Custodian settlement file")
    if left["Trade Ref"].duplicated().any() or right["Trade Ref"].duplicated().any():
        raise ValueError("Trade Ref harus unik pada masing-masing file.")
    if quantity_tolerance < 0 or amount_tolerance < 0:
        raise ValueError("Toleransi tidak boleh negatif.")
    merged = left.merge(right, on="Trade Ref", how="outer", suffixes=("_Internal", "_Custodian"), indicator=True)
    rows = []
    for _, r in merged.iterrows():
        if r["_merge"] == "left_only":
            status, reason = "MISSING_AT_CUSTODIAN", "Trade internal tidak ditemukan pada custodian."
        elif r["_merge"] == "right_only":
            status, reason = "UNMATCHED_CUSTODIAN", "Settlement custodian tidak memiliki trade internal."
        else:
            checks = []
            for field in ["Account", "Settle Date", "Symbol", "Side", "Currency"]:
                if r[f"{field}_Internal"] != r[f"{field}_Custodian"]:
                    checks.append(field)
            if abs(r["Quantity_Internal"] - r["Quantity_Custodian"]) > quantity_tolerance:
                checks.append("Quantity")
            if abs(r["Net Amount_Internal"] - r["Net Amount_Custodian"]) > amount_tolerance:
                checks.append("Net Amount")
            if abs(r["Price_Internal"] - r["Price_Custodian"]) > 1e-8:
                checks.append("Price")
            settlement_status = str(r["Settlement Status_Custodian"]).upper()
            if checks:
                status, reason = "BREAK", "Mismatch: " + ", ".join(checks)
            elif settlement_status not in {"SETTLED", "COMPLETED"}:
                status, reason = "PENDING_OR_FAILED", f"Custodian status: {settlement_status}"
            else:
                status, reason = "MATCHED_SETTLED", "Trade and custodian settlement matched."
        rows.append({"Trade Ref": r["Trade Ref"], "Reconciliation Status": status, "Exception": reason,
                     "Custodian Status": r.get("Settlement Status_Custodian", "NOT_RECEIVED"),
                     "Account": r.get("Account_Internal", r.get("Account_Custodian")),
                     "Symbol": r.get("Symbol_Internal", r.get("Symbol_Custodian")),
                     "Settle Date": r.get("Settle Date_Internal", r.get("Settle Date_Custodian")),
                     "Internal Net Amount": r.get("Net Amount_Internal"),
                     "Custodian Net Amount": r.get("Net Amount_Custodian")})
    return pd.DataFrame(rows)


def reconcile_custody_positions(internal: pd.DataFrame, statement: pd.DataFrame,
                                quantity_tolerance: float = 1e-6,
                                value_tolerance: float = 1.0) -> pd.DataFrame:
    left = _normalize(internal, POSITION_FIELDS, "Internal custody ledger")
    right = _normalize(statement, POSITION_FIELDS, "Custody statement")
    keys = ["Account", "Custodian", "Symbol", "Currency"]
    left = left.groupby(keys, as_index=False)[["Quantity", "Market Value"]].sum()
    right = right.groupby(keys, as_index=False)[["Quantity", "Market Value"]].sum()
    merged = left.merge(right, on=keys, how="outer", suffixes=("_Internal", "_Custodian"), indicator=True).fillna({"Quantity_Internal":0,"Quantity_Custodian":0,"Market Value_Internal":0,"Market Value_Custodian":0})
    merged["Quantity Difference"] = merged["Quantity_Internal"] - merged["Quantity_Custodian"]
    merged["Market Value Difference"] = merged["Market Value_Internal"] - merged["Market Value_Custodian"]
    merged["Reconciliation Status"] = np.select(
        [merged["_merge"].eq("left_only"), merged["_merge"].eq("right_only"),
         merged["Quantity Difference"].abs().gt(quantity_tolerance),
         merged["Market Value Difference"].abs().gt(value_tolerance)],
        ["MISSING_AT_CUSTODIAN","UNRECOGNIZED_CUSTODIAN_POSITION","QUANTITY_BREAK","VALUATION_BREAK"],
        default="MATCHED")
    return merged.drop(columns=["_merge"])



def calculate_securities_lending(positions: pd.DataFrame, loans: pd.DataFrame) -> dict:
    pcols = ["Account", "Symbol", "Currency", "Custody Quantity", "Lendable %"]
    lcols = ["Loan Ref", "Account", "Symbol", "Currency", "Quantity", "Loan Market Value", "Direction",
             "Fee Rate %", "Start Date", "Due Date", "Collateral Value", "Collateral Haircut %"]
    if not isinstance(positions, pd.DataFrame) or not set(pcols).issubset(positions.columns):
        raise ValueError("Securities positions require: " + ", ".join(pcols))
    if not isinstance(loans, pd.DataFrame) or not set(lcols).issubset(loans.columns):
        raise ValueError("Securities loan records require: " + ", ".join(lcols))
    if positions.empty or loans.empty:
        raise ValueError("Positions and loan records cannot be empty.")
    p, l = positions[pcols].copy(), loans[lcols].copy()
    for frame, cols in [(p, ["Custody Quantity", "Lendable %"]),
                        (l, ["Quantity", "Loan Market Value", "Fee Rate %", "Collateral Value", "Collateral Haircut %"])]:
        for col in cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if not np.isfinite(frame[cols].to_numpy(dtype=float)).all():
            raise ValueError("Securities lending numeric inputs must be finite.")
    for frame, cols in [(p, ["Account","Symbol","Currency"]), (l, ["Loan Ref","Account","Symbol","Currency","Direction"])]:
        for col in cols:
            frame[col] = frame[col].astype(str).str.strip().str.upper()
            if frame[col].eq("").any():
                raise ValueError(f"{col} cannot be blank.")
    if p.duplicated(["Account","Symbol","Currency"]).any() or l["Loan Ref"].duplicated().any():
        raise ValueError("Position keys and Loan Ref must be unique.")
    if (p["Custody Quantity"] < 0).any() or ((p["Lendable %"] < 0) | (p["Lendable %"] > 100)).any():
        raise ValueError("Custody quantity must be non-negative and lendable percentage 0–100%.")
    if (l["Quantity"] <= 0).any() or (l["Loan Market Value"] <= 0).any() or (l["Fee Rate %"] < 0).any() or (l["Collateral Value"] < 0).any() or ((l["Collateral Haircut %"] < 0) | (l["Collateral Haircut %"] > 100)).any():
        raise ValueError("Loan quantities, fees and collateral values are invalid.")
    if not l["Direction"].isin({"LEND","BORROW"}).all():
        raise ValueError("Loan direction must be LEND or BORROW.")
    l["Start Date"] = pd.to_datetime(l["Start Date"], errors="coerce")
    l["Due Date"] = pd.to_datetime(l["Due Date"], errors="coerce")
    if l[["Start Date","Due Date"]].isna().any().any() or (l["Due Date"] < l["Start Date"]).any():
        raise ValueError("Loan start and due dates must be valid and ordered.")
    l["Net Collateral Value"] = l["Collateral Value"] * (1-l["Collateral Haircut %"]/100)
    l["Collateral Coverage %"] = l["Net Collateral Value"]/l["Loan Market Value"]*100
    l["Collateral Surplus / (Shortfall)"] = l["Net Collateral Value"]-l["Loan Market Value"]
    l["Annualized Fee Accrual"] = l["Loan Market Value"] * l["Fee Rate %"] / 100
    lent = l[l["Direction"].eq("LEND")].groupby(["Account","Symbol","Currency"],as_index=False)["Quantity"].sum().rename(columns={"Quantity":"On Loan"})
    out = p.merge(lent,on=["Account","Symbol","Currency"],how="left").fillna({"On Loan":0.0})
    out["Lendable Quantity"] = out["Custody Quantity"]*out["Lendable %"]/100
    out["Available to Lend"] = (out["Lendable Quantity"]-out["On Loan"]).clip(lower=0)
    out["Over-Lent Quantity"] = (out["On Loan"]-out["Lendable Quantity"]).clip(lower=0)
    out["Lending Utilization %"] = np.where(out["Lendable Quantity"]>0,out["On Loan"]/out["Lendable Quantity"]*100,0.0)
    return {"positions":out,"loans":l,"total_on_loan":float(l.loc[l["Direction"].eq("LEND"),"Quantity"].sum()),
            "total_borrowed":float(l.loc[l["Direction"].eq("BORROW"),"Quantity"].sum()),
            "annualized_lending_fee":float(l.loc[l["Direction"].eq("LEND"),"Annualized Fee Accrual"].sum()),
            "annualized_borrow_cost":float(l.loc[l["Direction"].eq("BORROW"),"Annualized Fee Accrual"].sum()),
            "collateral_shortfall":float((-l["Collateral Surplus / (Shortfall)"]).clip(lower=0).sum()),
            "over_lent_quantity":float(out["Over-Lent Quantity"].sum())}


def analyze_repo_financing(trades: pd.DataFrame) -> dict:
    cols = ["Repo Ref","Counterparty","Currency","Direction","Start Date","Maturity Date",
            "Cash Principal","Collateral Market Value","Haircut %","Annual Repo Rate %"]
    if not isinstance(trades,pd.DataFrame) or not set(cols).issubset(trades.columns):
        raise ValueError("Repo schedule requires: "+", ".join(cols))
    if trades.empty:
        raise ValueError("Repo schedule cannot be empty.")
    d=trades[cols].copy()
    for col in ["Repo Ref","Counterparty","Currency","Direction"]:
        d[col]=d[col].astype(str).str.strip().str.upper()
        if d[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    if d["Repo Ref"].duplicated().any(): raise ValueError("Repo Ref must be unique.")
    if not d["Direction"].isin({"REPO","REVERSE REPO"}).all(): raise ValueError("Direction must be REPO or REVERSE REPO.")
    n=["Cash Principal","Collateral Market Value","Haircut %","Annual Repo Rate %"]
    for col in n: d[col]=pd.to_numeric(d[col],errors="coerce")
    if not np.isfinite(d[n].to_numpy(dtype=float)).all(): raise ValueError("Repo numeric inputs must be finite.")
    if (d[["Cash Principal","Collateral Market Value"]]<=0).any().any() or ((d[["Haircut %","Annual Repo Rate %"]]<0)|(d[["Haircut %","Annual Repo Rate %"]]>100)).any().any():
        raise ValueError("Repo amounts must be positive and rates/haircuts within 0–100%.")
    d["Start Date"]=pd.to_datetime(d["Start Date"],errors="coerce")
    d["Maturity Date"]=pd.to_datetime(d["Maturity Date"],errors="coerce")
    if d[["Start Date","Maturity Date"]].isna().any().any() or (d["Maturity Date"]<=d["Start Date"]).any():
        raise ValueError("Repo maturity must be after start date.")
    d["Days"]=(d["Maturity Date"]-d["Start Date"]).dt.days
    d["Collateral After Haircut"]=d["Collateral Market Value"]*(1-d["Haircut %"]/100)
    d["Collateral Coverage %"]=d["Collateral After Haircut"]/d["Cash Principal"]*100
    d["Initial Margin Excess / (Deficit)"]=d["Collateral After Haircut"]-d["Cash Principal"]
    d["Implied Financing Cost"]=d["Cash Principal"]*d["Annual Repo Rate %"]/100*d["Days"]/360
    d["Maturity Bucket"]=pd.cut(d["Days"],bins=[0,1,7,30,90,180,np.inf],labels=["ON","2–7D","8–30D","31–90D","91–180D",">180D"],include_lowest=True)
    summary=d.groupby(["Currency","Direction"],as_index=False).agg(**{"Cash Principal":("Cash Principal","sum"),"Collateral After Haircut":("Collateral After Haircut","sum"),"Financing Cost":("Implied Financing Cost","sum"),"Trade Count":("Repo Ref","count")})
    return {"trades":d,"summary":summary,"total_cash_principal":float(d["Cash Principal"].sum()),
            "total_financing_cost":float(d["Implied Financing Cost"].sum()),
            "collateral_deficit":float((-d["Initial Margin Excess / (Deficit)"]).clip(lower=0).sum())}


def build_settlement_liquidity_exposure(internal: pd.DataFrame, custodian: pd.DataFrame) -> dict:
    result=reconcile_settlements(internal,custodian)
    left=_normalize(internal,TRADE_FIELDS,"Internal trade blotter")
    left["Signed Settlement Cash"]=np.where(left["Side"].eq("BUY"),-left["Net Amount"],left["Net Amount"])
    exposure=left.groupby(["Settle Date","Currency"],as_index=False).agg(
        **{"Net Settlement Cash":("Signed Settlement Cash","sum"),"Gross Settlement Amount":("Net Amount","sum"),"Trade Count":("Trade Ref","count")})
    statuses=result[["Trade Ref","Reconciliation Status","Exception","Settle Date"]].copy()
    return {"exposure":exposure,"exceptions":statuses,"total_buy_funding":float(left.loc[left["Side"].eq("BUY"),"Net Amount"].sum()),
            "total_sell_receipts":float(left.loc[left["Side"].eq("SELL"),"Net Amount"].sum()),
            "failed_or_unmatched":int((~result["Reconciliation Status"].eq("MATCHED_SETTLED")).sum())}


def analyze_prime_brokerage(accounts: pd.DataFrame) -> dict:
    cols=["Account","Currency","Gross Long Market Value","Gross Short Market Value",
          "Debit Balance","Credit Balance","Financing Rate %","Short Rebate %","Initial Margin %","Maintenance Margin %"]
    if not isinstance(accounts,pd.DataFrame) or not set(cols).issubset(accounts.columns):
        raise ValueError("Prime brokerage accounts require: "+", ".join(cols))
    if accounts.empty: raise ValueError("Prime brokerage account schedule cannot be empty.")
    d=accounts[cols].copy()
    for col in ["Account","Currency"]:
        d[col]=d[col].astype(str).str.strip().str.upper()
        if d[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    if d["Account"].duplicated().any(): raise ValueError("Account must be unique per currency; split multi-currency accounts.")
    numeric=cols[2:]
    for col in numeric: d[col]=pd.to_numeric(d[col],errors="coerce")
    if not np.isfinite(d[numeric].to_numpy(dtype=float)).all(): raise ValueError("Prime brokerage numeric inputs must be finite.")
    if (d[["Gross Long Market Value","Gross Short Market Value","Debit Balance","Credit Balance"]] < 0).any().any():
        raise ValueError("Exposure and balances cannot be negative.")
    if ((d[["Financing Rate %","Short Rebate %","Initial Margin %","Maintenance Margin %"]] < 0) |
        (d[["Financing Rate %","Short Rebate %","Initial Margin %","Maintenance Margin %"]] > 100)).any().any():
        raise ValueError("Rates and margin percentages must be 0–100%.")
    if (d["Maintenance Margin %"]>d["Initial Margin %"]).any(): raise ValueError("Maintenance margin cannot exceed initial margin.")
    d["Net Market Exposure"]=d["Gross Long Market Value"]-d["Gross Short Market Value"]
    d["Gross Exposure"]=d["Gross Long Market Value"]+d["Gross Short Market Value"]
    d["Net Debit Funding"]=d["Debit Balance"]-d["Credit Balance"]
    d["Annual Debit Financing Cost"]=d["Debit Balance"]*d["Financing Rate %"]/100
    d["Annual Short Rebate"]=d["Gross Short Market Value"]*d["Short Rebate %"]/100
    d["Annual Net Financing Cost"]=d["Annual Debit Financing Cost"]-d["Annual Short Rebate"]
    d["Initial Margin Requirement"]=d["Gross Exposure"]*d["Initial Margin %"]/100
    d["Maintenance Margin Requirement"]=d["Gross Exposure"]*d["Maintenance Margin %"]/100
    d["Margin Headroom Proxy"]=d["Credit Balance"]-d["Maintenance Margin Requirement"]
    return {"accounts":d,"gross_exposure":float(d["Gross Exposure"].sum()),
            "net_exposure":float(d["Net Market Exposure"].sum()),
            "annual_net_financing_cost":float(d["Annual Net Financing Cost"].sum()),
            "initial_margin":float(d["Initial Margin Requirement"].sum()),
            "maintenance_margin":float(d["Maintenance Margin Requirement"].sum()),
            "negative_headroom_accounts":int(d["Margin Headroom Proxy"].lt(0).sum())}

def settlement_custody_page() -> None:
    st.title("Settlement & Custody Operations")
    st.caption("Trade settlement matching, failed-settlement monitoring and independent custody position reconciliation.")
    st.info("Upload internal and custodian records. This is a read-only control workflow: it does not send settlement instructions, move cash/securities or amend the portfolio ledger.")
    st.subheader("1 · Trade settlement reconciliation")
    a,b=st.columns(2)
    with a:
        internal_file=st.file_uploader("Internal trade blotter CSV",type=["csv"],key="settle_internal")
    with b:
        custodian_file=st.file_uploader("Custodian settlement status CSV",type=["csv"],key="settle_custodian")
    internal_template=pd.DataFrame(columns=TRADE_FIELDS)
    custodian_template=pd.DataFrame(columns=CUSTODY_FIELDS)
    st.download_button("Internal trade template",internal_template.to_csv(index=False).encode(),"ulil_internal_settlement_template.csv","text/csv")
    st.download_button("Custodian status template",custodian_template.to_csv(index=False).encode(),"ulil_custodian_settlement_template.csv","text/csv")
    if internal_file and custodian_file:
        try:
            result=reconcile_settlements(pd.read_csv(internal_file),pd.read_csv(custodian_file))
            metrics=st.columns(4)
            metrics[0].metric("TOTAL TRADES",len(result))
            metrics[1].metric("MATCHED & SETTLED",int(result["Reconciliation Status"].eq("MATCHED_SETTLED").sum()))
            metrics[2].metric("PENDING / FAILED",int(result["Reconciliation Status"].eq("PENDING_OR_FAILED").sum()))
            metrics[3].metric("BREAKS / MISSING",int((~result["Reconciliation Status"].isin(["MATCHED_SETTLED","PENDING_OR_FAILED"])).sum()))
            st.dataframe(result,use_container_width=True,hide_index=True)
            st.download_button("Export settlement exceptions",result.to_csv(index=False).encode(),"ulil_settlement_reconciliation.csv","text/csv")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
    st.divider()
    st.subheader("2 · Custody position reconciliation")
    c,d=st.columns(2)
    with c:
        ledger_file=st.file_uploader("Internal positions CSV",type=["csv"],key="custody_internal")
    with d:
        statement_file=st.file_uploader("Custodian holdings statement CSV",type=["csv"],key="custody_statement")
    position_template=pd.DataFrame(columns=POSITION_FIELDS)
    st.download_button("Custody positions template",position_template.to_csv(index=False).encode(),"ulil_custody_positions_template.csv","text/csv")
    if ledger_file and statement_file:
        try:
            positions=reconcile_custody_positions(pd.read_csv(ledger_file),pd.read_csv(statement_file))
            st.dataframe(positions,use_container_width=True,hide_index=True)
            st.download_button("Export custody reconciliation",positions.to_csv(index=False).encode(),"ulil_custody_reconciliation.csv","text/csv")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
    st.caption("Settlement calendars, market cut-offs, local holidays, CSD/CCP connectivity, corporate-action entitlement and actual cash/securities movement are outside this module. Confirm contractual settlement date and custodian status with authoritative sources.")


    st.divider()
    st.header("3 · Settlement liquidity exposure")
    st.caption("Projects net settlement cash by contractual date and currency from the internal blotter; matched custodian status remains an exception control.")
    if internal_file and custodian_file:
        try:
            liquidity=build_settlement_liquidity_exposure(pd.read_csv(internal_file),pd.read_csv(custodian_file))
            x,y,z=st.columns(3)
            x.metric("Buy-side funding",f"{liquidity['total_buy_funding']:,.2f}")
            y.metric("Sell-side receipts",f"{liquidity['total_sell_receipts']:,.2f}")
            z.metric("Unmatched / not settled",liquidity["failed_or_unmatched"])
            st.dataframe(liquidity["exposure"],use_container_width=True,hide_index=True)
            st.download_button("Export settlement liquidity",liquidity["exposure"].to_csv(index=False).encode(),"ulil_settlement_liquidity.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("4 · Securities lending & borrowing")
    st.caption("Loan-book and lendable inventory analytics. Fee and collateral inputs are supplied assumptions; no agent-lender or triparty connectivity.")
    lend_positions=pd.DataFrame([
        {"Account":"FUND-A","Symbol":"BBCA","Currency":"IDR","Custody Quantity":100000,"Lendable %":70},
        {"Account":"FUND-A","Symbol":"TLKM","Currency":"IDR","Custody Quantity":80000,"Lendable %":60},
    ])
    loan_book=pd.DataFrame([
        {"Loan Ref":"SL-001","Account":"FUND-A","Symbol":"BBCA","Currency":"IDR","Quantity":40000,"Loan Market Value":400000000,"Direction":"LEND","Fee Rate %":2.5,"Start Date":"2026-12-01","Due Date":"2026-12-15","Collateral Value":420000000,"Collateral Haircut %":5},
        {"Loan Ref":"SB-001","Account":"FUND-A","Symbol":"TLKM","Currency":"IDR","Quantity":10000,"Loan Market Value":100000000,"Direction":"BORROW","Fee Rate %":3.0,"Start Date":"2026-12-05","Due Date":"2026-12-20","Collateral Value":110000000,"Collateral Haircut %":5},
    ])
    lend_in=st.data_editor(lend_positions,num_rows="dynamic",use_container_width=True,key="ulil_lend_positions")
    loans_in=st.data_editor(loan_book,num_rows="dynamic",use_container_width=True,key="ulil_lending_book")
    if st.button("ANALYZE SECURITIES LENDING",key="run_ulil_lending"):
        try:
            lending=calculate_securities_lending(lend_in,loans_in)
            a,b,c,d=st.columns(4)
            a.metric("On loan",f"{lending['total_on_loan']:,.2f}")
            b.metric("Borrowed",f"{lending['total_borrowed']:,.2f}")
            c.metric("Annualized lending fees",f"{lending['annualized_lending_fee']:,.2f}")
            d.metric("Collateral shortfall",f"{lending['collateral_shortfall']:,.2f}")
            st.dataframe(lending["positions"],use_container_width=True,hide_index=True)
            st.dataframe(lending["loans"],use_container_width=True,hide_index=True)
            st.download_button("Export securities lending",lending["loans"].to_csv(index=False).encode(),"ulil_securities_lending.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("5 · Repo & reverse-repo financing")
    repo_template=pd.DataFrame([
        {"Repo Ref":"REPO-001","Counterparty":"BANK-A","Currency":"IDR","Direction":"REPO","Start Date":"2026-12-12","Maturity Date":"2026-12-19","Cash Principal":1000000000,"Collateral Market Value":1100000000,"Haircut %":5,"Annual Repo Rate %":6.5},
        {"Repo Ref":"RRP-001","Counterparty":"BANK-B","Currency":"USD","Direction":"REVERSE REPO","Start Date":"2026-12-12","Maturity Date":"2027-01-12","Cash Principal":500000,"Collateral Market Value":550000,"Haircut %":8,"Annual Repo Rate %":5.2},
    ])
    repo_in=st.data_editor(repo_template,num_rows="dynamic",use_container_width=True,key="ulil_repo_schedule")
    if st.button("ANALYZE REPO FINANCING",key="run_ulil_repo"):
        try:
            repo=analyze_repo_financing(repo_in)
            a,b,c=st.columns(3)
            a.metric("Cash principal",f"{repo['total_cash_principal']:,.2f}")
            b.metric("Financing cost",f"{repo['total_financing_cost']:,.2f}")
            c.metric("Collateral deficit",f"{repo['collateral_deficit']:,.2f}")
            st.dataframe(repo["summary"],use_container_width=True,hide_index=True)
            st.dataframe(repo["trades"],use_container_width=True,hide_index=True)
            st.download_button("Export repo financing",repo["trades"].to_csv(index=False).encode(),"ulil_repo_financing.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))


    st.divider()
    st.header("6 · Prime brokerage financing & margin")
    st.caption("Account-level gross/net exposure, debit financing, short rebate and indicative margin headroom. This is a planning proxy, not a broker statement or contractual margin calculation.")
    prime_template=pd.DataFrame([
        {"Account":"PB-FUND-A","Currency":"USD","Gross Long Market Value":5000000,"Gross Short Market Value":1500000,"Debit Balance":1000000,"Credit Balance":250000,"Financing Rate %":7.0,"Short Rebate %":1.0,"Initial Margin %":50,"Maintenance Margin %":30},
        {"Account":"PB-FUND-B","Currency":"IDR","Gross Long Market Value":20000000000,"Gross Short Market Value":3000000000,"Debit Balance":4000000000,"Credit Balance":500000000,"Financing Rate %":9.0,"Short Rebate %":2.0,"Initial Margin %":45,"Maintenance Margin %":30},
    ])
    prime_in=st.data_editor(prime_template,num_rows="dynamic",use_container_width=True,key="ulil_prime_brokerage")
    if st.button("ANALYZE PRIME BROKERAGE",key="run_ulil_prime"):
        try:
            pb=analyze_prime_brokerage(prime_in)
            a,b,c,d=st.columns(4)
            a.metric("Gross exposure",f"{pb['gross_exposure']:,.2f}")
            b.metric("Net exposure",f"{pb['net_exposure']:,.2f}")
            c.metric("Annual net financing cost",f"{pb['annual_net_financing_cost']:,.2f}")
            d.metric("Negative margin headroom",pb["negative_headroom_accounts"])
            st.dataframe(pb["accounts"],use_container_width=True,hide_index=True)
            st.download_button("Export prime brokerage analysis",pb["accounts"].to_csv(index=False).encode(),"ulil_prime_brokerage.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

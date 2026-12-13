from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

ACCRUAL_COLUMNS = ["Accrual ID","Accrual Date","Fee / Expense Type","Currency","Foreign Amount","Booking FX to Base","Debit Account","Credit Account","Description"]
SETTLEMENT_COLUMNS = ["Settlement ID","Accrual ID","Settlement Date","Foreign Amount Settled","Settlement FX to Base","Cash Account"]
REMEASURE_COLUMNS = ["Accrual ID","Remeasurement Date","Closing FX to Base","FX Gain Account","FX Loss Account"]
JOURNAL_COLUMNS = ["Journal ID","Line No","Date","Account Code","Description","Debit","Credit","Base Currency","Source Currency","Source Amount","FX Rate"]


def _finite_numeric(frame: pd.DataFrame, cols: list[str]) -> bool:
    for column in cols:
        if frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            return False
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            return False
    return True


def validate_accruals(accruals: pd.DataFrame, account_codes: set[str]) -> tuple[pd.DataFrame, list[str]]:
    if not isinstance(accruals, pd.DataFrame) or accruals.columns.has_duplicates:
        return pd.DataFrame(), ["Accrual input must be a DataFrame with unique columns."]
    missing=[c for c in ACCRUAL_COLUMNS if c not in accruals.columns]
    if missing: return pd.DataFrame(), [f"Missing accrual columns: {', '.join(missing)}"]
    out=accruals[ACCRUAL_COLUMNS].copy()
    for c in ["Accrual ID","Fee / Expense Type","Currency","Debit Account","Credit Account","Description"]:
        out[c]=out[c].fillna("").astype(str).str.strip()
    for c in ["Accrual ID","Currency","Debit Account","Credit Account"]:
        out[c]=out[c].str.upper()
    out["Accrual Date"]=pd.to_datetime(out["Accrual Date"],errors="coerce").dt.date
    for c in ["Foreign Amount","Booking FX to Base"]:
        out[c]=pd.to_numeric(out[c],errors="coerce")
    errors=[]
    if out.empty: errors.append("At least one accrual row is required.")
    if out["Accrual ID"].eq("").any() or out["Accrual ID"].duplicated().any(): errors.append("Accrual IDs must be unique and non-empty.")
    if out["Accrual Date"].isna().any(): errors.append("Accrual dates must be valid.")
    if not _finite_numeric(out,["Foreign Amount","Booking FX to Base"]): errors.append("Foreign amounts and booking FX rates must be finite numbers.")
    else:
        if (out["Foreign Amount"]<=0).any() or (out["Booking FX to Base"]<=0).any(): errors.append("Foreign amounts and booking FX rates must be positive.")
    if out["Currency"].eq("").any(): errors.append("Currency is required.")
    if (out["Debit Account"]==out["Credit Account"]).any(): errors.append("Debit and credit accounts must differ.")
    unknown=(set(out["Debit Account"])|set(out["Credit Account"]))-account_codes
    if unknown: errors.append("Unknown accrual accounts: "+", ".join(sorted(unknown)))
    return out,errors


def build_accrual_journal(accruals: pd.DataFrame, base_currency: str) -> pd.DataFrame:
    rows=[]
    for _,r in accruals.iterrows():
        with np.errstate(over="ignore", invalid="ignore"):
            base_amount=round(float(r["Foreign Amount"])*float(r["Booking FX to Base"]),2)
        if not np.isfinite(base_amount):
            raise ValueError(f"Accrual journal amount overflowed for {r['Accrual ID']}.")
        common={"Date":r["Accrual Date"],"Description":r["Description"],"Base Currency":base_currency.upper(),
                "Source Currency":r["Currency"],"Source Amount":float(r["Foreign Amount"]),"FX Rate":float(r["Booking FX to Base"])}
        rows.extend([
            {"Journal ID":f"ACCR-{r['Accrual ID']}","Line No":1,"Account Code":r["Debit Account"],"Debit":base_amount,"Credit":0.0,**common},
            {"Journal ID":f"ACCR-{r['Accrual ID']}","Line No":2,"Account Code":r["Credit Account"],"Debit":0.0,"Credit":base_amount,**common},
        ])
    return pd.DataFrame(rows,columns=JOURNAL_COLUMNS)


def validate_settlements(settlements: pd.DataFrame, accruals: pd.DataFrame, account_codes: set[str] | None = None) -> tuple[pd.DataFrame,list[str]]:
    if not isinstance(settlements, pd.DataFrame) or settlements.columns.has_duplicates:
        return pd.DataFrame(), ["Settlement input must be a DataFrame with unique columns."]
    missing=[c for c in SETTLEMENT_COLUMNS if c not in settlements.columns]
    if missing: return pd.DataFrame(),[f"Missing settlement columns: {', '.join(missing)}"]
    out=settlements[SETTLEMENT_COLUMNS].copy()
    for c in ["Settlement ID","Accrual ID","Cash Account"]:
        out[c]=out[c].fillna("").astype(str).str.strip().str.upper()
    out["Settlement Date"]=pd.to_datetime(out["Settlement Date"],errors="coerce").dt.date
    for c in ["Foreign Amount Settled","Settlement FX to Base"]:
        out[c]=pd.to_numeric(out[c],errors="coerce")
    errors=[]
    if out["Settlement ID"].eq("").any() or out["Settlement ID"].duplicated().any(): errors.append("Settlement IDs must be unique and non-empty.")
    if out["Settlement Date"].isna().any(): errors.append("Settlement dates must be valid.")
    if not _finite_numeric(out,["Foreign Amount Settled","Settlement FX to Base"]): errors.append("Settlement amount and FX must be finite.")
    else:
        if (out["Foreign Amount Settled"]<=0).any() or (out["Settlement FX to Base"]<=0).any(): errors.append("Settlement amount and FX must be positive.")
    known=set(accruals["Accrual ID"])
    if not set(out["Accrual ID"]).issubset(known): errors.append("Settlement references an unknown accrual.")
    if account_codes is not None:
        unknown_cash = set(out["Cash Account"]) - set(account_codes)
        if unknown_cash:
            errors.append("Unknown cash accounts: " + ", ".join(sorted(unknown_cash)))
    elif out["Cash Account"].eq("").any():
        errors.append("Cash account is required.")
    if not errors:
        booked=accruals.set_index("Accrual ID")
        totals=out.groupby("Accrual ID")["Foreign Amount Settled"].sum()
        if not np.isfinite(totals.to_numpy(dtype=float)).all():
            errors.append("Settlement totals overflowed.")
        else:
            for aid,amount in totals.items():
                if amount-float(booked.loc[aid,"Foreign Amount"])>1e-8:
                    errors.append(f"Settlements exceed accrued foreign amount for {aid}.")
    return out,errors


def build_settlement_journal(accruals: pd.DataFrame, settlements: pd.DataFrame, base_currency: str,
                            fx_gain_account: str, fx_loss_account: str) -> pd.DataFrame:
    lookup=accruals.set_index("Accrual ID")
    rows=[]
    for _,s in settlements.iterrows():
        a=lookup.loc[s["Accrual ID"]]
        with np.errstate(over="ignore", invalid="ignore"):
            carrying=round(float(s["Foreign Amount Settled"])*float(a["Booking FX to Base"]),2)
            cash=round(float(s["Foreign Amount Settled"])*float(s["Settlement FX to Base"]),2)
            delta=round(cash-carrying,2)
        if not np.isfinite([carrying, cash, delta]).all():
            raise ValueError(f"Settlement journal amount overflowed for {s['Settlement ID']}.")
        jid=f"SETTLE-{s['Settlement ID']}"
        common={"Date":s["Settlement Date"],"Base Currency":base_currency.upper(),"Source Currency":a["Currency"],
                "Source Amount":float(s["Foreign Amount Settled"]),"FX Rate":float(s["Settlement FX to Base"])}
        # Debit accrued liability at its carrying value; credit cash at settlement value.
        rows.append({"Journal ID":jid,"Line No":1,"Account Code":a["Credit Account"],"Description":"Settle accrued liability","Debit":carrying,"Credit":0.0,**common})
        line=2
        if delta>0:
            rows.append({"Journal ID":jid,"Line No":line,"Account Code":fx_loss_account.upper(),"Description":"Realized FX loss on settlement","Debit":delta,"Credit":0.0,**common}); line+=1
        elif delta<0:
            rows.append({"Journal ID":jid,"Line No":line,"Account Code":fx_gain_account.upper(),"Description":"Realized FX gain on settlement","Debit":0.0,"Credit":-delta,**common}); line+=1
        rows.append({"Journal ID":jid,"Line No":line,"Account Code":s["Cash Account"],"Description":"Cash paid at settlement FX","Debit":0.0,"Credit":cash,**common})
    return pd.DataFrame(rows,columns=JOURNAL_COLUMNS)


def build_open_fx_remeasurement(accruals: pd.DataFrame, settlements: pd.DataFrame, remeasurements: pd.DataFrame,
                                base_currency: str) -> tuple[pd.DataFrame,list[str]]:
    required=REMEASURE_COLUMNS
    missing=[c for c in required if c not in remeasurements.columns]
    if missing: return pd.DataFrame(),[f"Missing remeasurement columns: {', '.join(missing)}"]
    r=remeasurements[required].copy()
    for c in ["Accrual ID","FX Gain Account","FX Loss Account"]: r[c]=r[c].fillna("").astype(str).str.strip().str.upper()
    r["Remeasurement Date"]=pd.to_datetime(r["Remeasurement Date"],errors="coerce").dt.date
    r["Closing FX to Base"]=pd.to_numeric(r["Closing FX to Base"],errors="coerce")
    errors=[]
    if r["Accrual ID"].duplicated().any() or r["Accrual ID"].eq("").any(): errors.append("One remeasurement row per accrual is required.")
    if r["Remeasurement Date"].isna().any() or not _finite_numeric(r,["Closing FX to Base"]) or (r["Closing FX to Base"]<=0).any():
        errors.append("Remeasurement date and positive finite closing FX are required.")
    known=set(accruals["Accrual ID"])
    if not set(r["Accrual ID"]).issubset(known): errors.append("Remeasurement references an unknown accrual.")
    if errors: return pd.DataFrame(),errors
    settled=settlements.groupby("Accrual ID")["Foreign Amount Settled"].sum() if not settlements.empty else pd.Series(dtype=float)
    lookup=accruals.set_index("Accrual ID")
    rows=[]
    for _,m in r.iterrows():
        a=lookup.loc[m["Accrual ID"]]
        remaining=round(float(a["Foreign Amount"])-float(settled.get(m["Accrual ID"],0.0)),8)
        if remaining<=1e-8: continue
        change=round(remaining*(float(m["Closing FX to Base"])-float(a["Booking FX to Base"])),2)
        if abs(change)<0.005: continue
        jid=f"FXREMEASURE-{m['Accrual ID']}"
        common={"Date":m["Remeasurement Date"],"Base Currency":base_currency.upper(),"Source Currency":a["Currency"],
                "Source Amount":remaining,"FX Rate":float(m["Closing FX to Base"])}
        # Liability carrying value rises when foreign currency strengthens: debit loss, credit liability.
        if change>0:
            rows.extend([
                {"Journal ID":jid,"Line No":1,"Account Code":m["FX Loss Account"],"Description":"Unrealized FX loss on open accrual","Debit":change,"Credit":0.0,**common},
                {"Journal ID":jid,"Line No":2,"Account Code":a["Credit Account"],"Description":"Increase accrued liability for FX","Debit":0.0,"Credit":change,**common}])
        else:
            rows.extend([
                {"Journal ID":jid,"Line No":1,"Account Code":a["Credit Account"],"Description":"Decrease accrued liability for FX","Debit":-change,"Credit":0.0,**common},
                {"Journal ID":jid,"Line No":2,"Account Code":m["FX Gain Account"],"Description":"Unrealized FX gain on open accrual","Debit":0.0,"Credit":-change,**common}])
    return pd.DataFrame(rows,columns=JOURNAL_COLUMNS),[]


def validate_generated_journals(journal: pd.DataFrame, account_codes: set[str], tolerance: float=0.01) -> list[str]:
    errors=[]
    if journal.empty: return errors
    required = {"Journal ID", "Account Code", "Debit", "Credit"}
    if not required.issubset(journal.columns):
        return ["Generated journal is missing required control columns."]
    if not _finite_numeric(journal, ["Debit", "Credit"]):
        return ["Generated journal debit and credit values must be finite numeric values."]
    if (journal[["Debit", "Credit"]] < 0).any().any():
        return ["Generated journal debit and credit values cannot be negative."]
    unknown=set(journal["Account Code"])-account_codes
    if unknown: errors.append("Generated journal references unknown accounts: "+", ".join(sorted(unknown)))
    totals=journal.groupby("Journal ID")[["Debit","Credit"]].sum()
    broken=totals[(totals["Debit"]-totals["Credit"]).abs()>tolerance]
    if not broken.empty: errors.append("Generated journals are unbalanced: "+", ".join(broken.index))
    return errors


def fund_accrual_fx_page() -> None:
    st.title("Fund Accrual, Fee & Multi-Currency Accounting Engine")
    st.caption("Foreign-currency accrual subledger · realized and unrealized FX on accrued liabilities · base-currency journal export")
    st.warning("Uses user-supplied FX rates and account mappings. This is a journal preparation control, not an automatic posting service or statutory accounting opinion.")
    base=st.text_input("Fund base currency",value="USD",max_chars=3).strip().upper()
    st.caption("Rates are quoted as base-currency units per one unit of foreign currency.")
    coa_file=st.file_uploader("Chart of accounts CSV (Account Code, Account Name, Account Type, Normal Balance)",type=["csv"],key="afx_coa")
    if coa_file is None:
        st.info("Upload chart of accounts to validate account mappings and prepare journal lines.")
        return
    from fund_general_ledger import validate_chart_of_accounts
    coa,coa_errors=validate_chart_of_accounts(pd.read_csv(coa_file))
    if coa_errors:
        for e in coa_errors: st.error(e)
        return
    codes=set(coa["Account Code"])
    accrual_file=st.file_uploader("Accrual schedule CSV",type=["csv"],key="afx_accrual")
    accrual_template=pd.DataFrame(columns=ACCRUAL_COLUMNS)
    st.download_button("Accrual template",accrual_template.to_csv(index=False),"fund_accrual_template.csv","text/csv")
    if accrual_file is None:
        st.info("Upload management fee, performance fee and operating expense accruals.")
        return
    accruals,errors=validate_accruals(pd.read_csv(accrual_file),codes)
    if errors:
        for e in errors: st.error(e)
        return
    accrual_journal=build_accrual_journal(accruals,base)
    st.subheader("Accrual journal")
    st.dataframe(accrual_journal,use_container_width=True,hide_index=True)
    settlement_file=st.file_uploader("Optional settlement CSV",type=["csv"],key="afx_settle")
    settlement_template=pd.DataFrame(columns=SETTLEMENT_COLUMNS)
    st.download_button("Settlement template",settlement_template.to_csv(index=False),"fund_accrual_settlement_template.csv","text/csv")
    settlements=pd.DataFrame(columns=SETTLEMENT_COLUMNS)
    settlement_journal=pd.DataFrame(columns=JOURNAL_COLUMNS)
    if settlement_file:
        settlements,errors=validate_settlements(pd.read_csv(settlement_file),accruals,codes)
        if errors:
            for e in errors: st.error(e)
            return
        fx_gain=st.text_input("Realized FX gain account",value="4900")
        fx_loss=st.text_input("Realized FX loss account",value="5900")
        if fx_gain not in codes or fx_loss not in codes:
            st.error("FX gain/loss accounts must exist in the chart of accounts.")
            return
        settlement_journal=build_settlement_journal(accruals,settlements,base,fx_gain,fx_loss)
    remeasure_file=st.file_uploader("Optional open-accrual FX remeasurement CSV",type=["csv"],key="afx_remeasure")
    remeasurement_journal=pd.DataFrame(columns=JOURNAL_COLUMNS)
    if remeasure_file:
        remeasurements=pd.read_csv(remeasure_file)
        fx_journal,errors=build_open_fx_remeasurement(accruals,settlements,remeasurements,base)
        if errors:
            for e in errors: st.error(e)
            return
        # FX accounts are validated in the generated journal against the COA.
        remeasurement_journal=fx_journal
    combined=pd.concat([accrual_journal,settlement_journal,remeasurement_journal],ignore_index=True)
    journal_errors=validate_generated_journals(combined,codes)
    for e in journal_errors: st.error(e)
    st.subheader("Accrual & FX control summary")
    c1,c2,c3=st.columns(3)
    c1.metric("Accruals",f"{len(accruals):,}")
    c2.metric("Foreign accrued amount",f"{accruals['Foreign Amount'].sum():,.2f}")
    c3.metric("Generated journal lines",f"{len(combined):,}")
    st.dataframe(combined,use_container_width=True,hide_index=True)
    if not journal_errors:
        st.download_button("Export base-currency journal for GL import",combined.to_csv(index=False),"fund_accrual_fx_gl_journal.csv","text/csv")
    st.caption("Settlement journal assumes the accrual credit account is a liability and the cash account is credited. Remeasurement applies only to the unpaid foreign-currency liability. Do not mix these entries with separately posted FX valuation entries.")

from __future__ import annotations
import pandas as pd
import streamlit as st
REQUIRED = ["Symbol", "Quantity"]
OPTIONAL = ["Average Cost"]
def normalize_holdings(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    missing=[c for c in REQUIRED if c not in frame.columns]
    if missing: raise ValueError(f"{source}: kolom wajib hilang: {', '.join(missing)}")
    data=frame.copy()
    data["Symbol"]=data["Symbol"].astype(str).str.strip().str.upper()
    data["Quantity"]=pd.to_numeric(data["Quantity"],errors="coerce")
    if "Average Cost" in data.columns: data["Average Cost"]=pd.to_numeric(data["Average Cost"],errors="coerce")
    else: data["Average Cost"]=float("nan")
    if data["Symbol"].eq("").any() or data["Symbol"].str.lower().isin(["nan","none"]).any(): raise ValueError(f"{source}: Symbol tidak boleh kosong.")
    if data["Quantity"].isna().any() or (data["Quantity"]<0).any(): raise ValueError(f"{source}: Quantity harus numerik dan tidak negatif.")
    if data["Average Cost"].notna().any() and (data.loc[data["Average Cost"].notna(),"Average Cost"]<0).any(): raise ValueError(f"{source}: Average Cost tidak boleh negatif.")
    if data["Symbol"].duplicated().any(): raise ValueError(f"{source}: setiap Symbol hanya boleh muncul sekali; gabungkan split rows terlebih dahulu.")
    return data[["Symbol","Quantity","Average Cost"]]
def reconcile_holdings(internal: pd.DataFrame, external: pd.DataFrame, quantity_tolerance: float=1e-6, cost_tolerance_pct: float=0.5) -> pd.DataFrame:
    if quantity_tolerance<0 or cost_tolerance_pct<0: raise ValueError("Tolerance tidak boleh negatif.")
    left=normalize_holdings(internal,"Ulil ledger").rename(columns={"Quantity":"Ledger Quantity","Average Cost":"Ledger Average Cost"})
    right=normalize_holdings(external,"External statement").rename(columns={"Quantity":"External Quantity","Average Cost":"External Average Cost"})
    merged=left.merge(right,on="Symbol",how="outer",indicator=True); rows=[]
    for _,r in merged.iterrows():
        lq=float(r["Ledger Quantity"]) if pd.notna(r.get("Ledger Quantity")) else 0.0
        eq=float(r["External Quantity"]) if pd.notna(r.get("External Quantity")) else 0.0
        lc=float(r["Ledger Average Cost"]) if pd.notna(r.get("Ledger Average Cost")) else None
        ec=float(r["External Average Cost"]) if pd.notna(r.get("External Average Cost")) else None
        if r["_merge"]=="left_only": status="LEDGER_ONLY"
        elif r["_merge"]=="right_only": status="EXTERNAL_ONLY"
        elif abs(lq-eq)>quantity_tolerance: status="QTY_MISMATCH"
        elif lc is not None and ec is not None and abs(lc)>1e-12 and abs(ec-lc)/abs(lc)*100>cost_tolerance_pct: status="COST_MISMATCH"
        else: status="MATCHED"
        rows.append({"Symbol":r["Symbol"],"Ledger Quantity":lq,"External Quantity":eq,"Quantity Difference":lq-eq,"Ledger Average Cost":lc,"External Average Cost":ec,"Status":status})
    return pd.DataFrame(rows).sort_values(["Status","Symbol"]).reset_index(drop=True)
def holdings_reconciliation_page() -> None:
    from portfolio_ledger import account_snapshot,list_accounts
    st.title("PORTFOLIO HOLDINGS RECONCILIATION")
    st.caption("Compare the selected Ulil paper portfolio against a broker/custodian holdings statement. Exceptions are reported, never auto-adjusted.")
    accounts=list_accounts()
    selected=st.selectbox("Portfolio account",[a["account_id"] for a in accounts],format_func=lambda x: next((f'{a["account_id"]} · {a["account_name"]}' for a in accounts if a["account_id"]==x),x))
    snapshot=account_snapshot(selected)
    internal=pd.DataFrame([{"Symbol":p["symbol"],"Quantity":p["quantity"],"Average Cost":p["average_cost"]} for p in snapshot["positions"]])
    st.download_button("DOWNLOAD HOLDINGS TEMPLATE",pd.DataFrame(columns=REQUIRED+OPTIONAL).to_csv(index=False).encode(),"ulil_external_holdings_template.csv","text/csv")
    upload=st.file_uploader("External broker/custodian holdings CSV",type=["csv"],key="ulil_holdings_recon_upload")
    if upload is not None:
        try:
            result=reconcile_holdings(internal,pd.read_csv(upload))
            counts=result["Status"].value_counts(); a,b,c=st.columns(3)
            a.metric("Matched",int(counts.get("MATCHED",0))); b.metric("Exceptions",int((result["Status"]!="MATCHED").sum())); c.metric("Symbols checked",len(result))
            st.dataframe(result,use_container_width=True,hide_index=True)
            st.download_button("EXPORT HOLDINGS RECONCILIATION",result.to_csv(index=False).encode(),"ulil_holdings_reconciliation.csv","text/csv")
        except (ValueError,pd.errors.ParserError) as exc: st.error(str(exc))
    else: st.info("Upload external holdings CSV to compare positions. No data is fabricated or changed.")
    st.caption("Quantity and average-cost comparisons only. No corporate-action normalization, FX, settlement timing, short positions or broker API sync.")

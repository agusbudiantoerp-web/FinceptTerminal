from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

ACCOUNT_COLUMNS = ["Account Code", "Account Name", "Account Type", "Normal Balance"]
JOURNAL_COLUMNS = ["Journal ID", "Line No", "Date", "Account Code", "Description", "Debit", "Credit"]
NAV_COLUMNS = ["Date", "Reported NAV"]
ACCOUNT_TYPES = {"ASSET", "LIABILITY", "EQUITY", "INCOME", "EXPENSE"}


def validate_chart_of_accounts(accounts: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    missing = [c for c in ACCOUNT_COLUMNS if c not in accounts.columns]
    if missing:
        return pd.DataFrame(), [f"Missing chart-of-accounts columns: {', '.join(missing)}"]
    out = accounts[ACCOUNT_COLUMNS].copy()
    for col in ("Account Code", "Account Name", "Account Type", "Normal Balance"):
        out[col] = out[col].fillna("").astype(str).str.strip()
    out["Account Type"] = out["Account Type"].str.upper()
    out["Normal Balance"] = out["Normal Balance"].str.upper()
    if out["Account Code"].eq("").any() or out["Account Name"].eq("").any():
        errors.append("Account code and account name are required.")
    if out["Account Code"].duplicated().any():
        errors.append("Account codes must be unique.")
    if not out["Account Type"].isin(ACCOUNT_TYPES).all():
        errors.append("Account Type must be ASSET, LIABILITY, EQUITY, INCOME or EXPENSE.")
    expected = out["Account Type"].map({"ASSET":"DEBIT","EXPENSE":"DEBIT","LIABILITY":"CREDIT","EQUITY":"CREDIT","INCOME":"CREDIT"})
    if not out["Normal Balance"].isin(["DEBIT","CREDIT"]).all():
        errors.append("Normal Balance must be DEBIT or CREDIT.")
    elif not out["Normal Balance"].eq(expected).all():
        errors.append("Normal Balance must follow the account type's conventional balance.")
    return out, errors


def validate_journal(journal: pd.DataFrame, accounts: pd.DataFrame, tolerance: float = 0.005) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    missing = [c for c in JOURNAL_COLUMNS if c not in journal.columns]
    if missing:
        return pd.DataFrame(), [f"Missing journal columns: {', '.join(missing)}"]
    out = journal[JOURNAL_COLUMNS].copy()
    for col in ("Journal ID", "Account Code", "Description"):
        out[col] = out[col].fillna("").astype(str).str.strip()
    out["Line No"] = pd.to_numeric(out["Line No"], errors="coerce")
    out["Debit"] = pd.to_numeric(out["Debit"], errors="coerce")
    out["Credit"] = pd.to_numeric(out["Credit"], errors="coerce")
    parsed = pd.to_datetime(out["Date"], errors="coerce")
    out["Date"] = parsed.dt.date
    if out["Journal ID"].eq("").any() or out["Account Code"].eq("").any():
        errors.append("Journal ID and Account Code are required.")
    if out["Line No"].isna().any() or out.duplicated(["Journal ID", "Line No"]).any():
        errors.append("Line No must be numeric and unique within each Journal ID.")
    if parsed.isna().any():
        errors.append("Every journal line must have a valid date.")
    for col in ("Debit", "Credit"):
        if out[col].isna().any() or (~np.isfinite(out[col])).any() or (out[col] < 0).any():
            errors.append(f"{col} values must be finite and non-negative.")
    if not errors:
        one_side = ((out["Debit"] > tolerance) ^ (out["Credit"] > tolerance))
        if not one_side.all():
            errors.append("Each journal line must contain a positive debit OR a positive credit, never both or neither.")
        unknown = sorted(set(out["Account Code"]) - set(accounts["Account Code"]))
        if unknown:
            errors.append("Unknown account codes: " + ", ".join(unknown))
        totals = out.groupby("Journal ID")[["Debit","Credit"]].sum()
        unbalanced = totals[(totals["Debit"] - totals["Credit"]).abs() > tolerance]
        if not unbalanced.empty:
            errors.append("Unbalanced journal IDs: " + ", ".join(unbalanced.index.astype(str)))
    return out, errors


def build_trial_balance(accounts: pd.DataFrame, journal: pd.DataFrame, as_of: str | date | None = None) -> pd.DataFrame:
    posted = journal.copy()
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).date()
        posted = posted[posted["Date"] <= cutoff]
    movement = posted.groupby("Account Code")[["Debit","Credit"]].sum()
    result = accounts.copy().merge(movement, left_on="Account Code", right_index=True, how="left")
    result[["Debit","Credit"]] = result[["Debit","Credit"]].fillna(0.0)
    result["Net Debit"] = result["Debit"] - result["Credit"]
    result["Debit Balance"] = result["Net Debit"].clip(lower=0)
    result["Credit Balance"] = (-result["Net Debit"]).clip(lower=0)
    result["Account Balance"] = np.where(result["Normal Balance"].eq("DEBIT"), result["Net Debit"], -result["Net Debit"])
    return result


def build_financial_statements(trial: pd.DataFrame, start_date: str | date | None = None, end_date: str | date | None = None) -> dict:
    pnl_journal = trial.attrs.get("period_journal")
    if pnl_journal is None:
        pnl_journal = pd.DataFrame(columns=JOURNAL_COLUMNS)
    if start_date is not None:
        pnl_journal = pnl_journal[pnl_journal["Date"] >= pd.Timestamp(start_date).date()]
    if end_date is not None:
        pnl_journal = pnl_journal[pnl_journal["Date"] <= pd.Timestamp(end_date).date()]
    period_mov = pnl_journal.groupby("Account Code")[["Debit","Credit"]].sum()
    period = trial[["Account Code","Account Name","Account Type","Account Balance"]].copy()
    # Do not propagate the DataFrame-valued period_journal attr into merge metadata.
    period.attrs = {}
    period = period.merge(period_mov, left_on="Account Code", right_index=True, how="left")
    period[["Debit","Credit"]] = period[["Debit","Credit"]].fillna(0.0)
    period["Period Balance"] = np.where(period["Account Type"].eq("INCOME"), period["Credit"]-period["Debit"], period["Debit"]-period["Credit"])
    income = period[period["Account Type"].eq("INCOME")].copy()
    expense = period[period["Account Type"].eq("EXPENSE")].copy()
    net_income = float(income["Period Balance"].sum() - expense["Period Balance"].sum())
    assets = trial[trial["Account Type"].eq("ASSET")].copy()
    liabilities = trial[trial["Account Type"].eq("LIABILITY")].copy()
    equity = trial[trial["Account Type"].eq("EQUITY")].copy()
    # Clear inherited DataFrame-valued attrs before concatenating statement sections.
    for section in (income, expense, assets, liabilities, equity):
        section.attrs = {}
    asset_total = float(assets["Account Balance"].sum())
    liability_total = float(liabilities["Account Balance"].sum())
    equity_before_profit = float(equity["Account Balance"].sum())
    equity_total = equity_before_profit + net_income
    balance_difference = asset_total - liability_total - equity_total
    return {
        "income_statement": pd.concat([income.assign(Statement="Income"), expense.assign(Statement="Expense")], ignore_index=True),
        "balance_sheet": pd.concat([
            assets.assign(Statement="Assets"),
            liabilities.assign(Statement="Liabilities"),
            equity.assign(Statement="Equity"),
        ], ignore_index=True),
        "net_income": net_income,
        "total_assets": asset_total,
        "total_liabilities": liability_total,
        "equity_before_profit": equity_before_profit,
        "equity_including_profit": equity_total,
        "balance_difference": balance_difference,
        "balanced": abs(balance_difference) <= 0.01,
    }


def reconcile_nav(trial: pd.DataFrame, reported_nav: pd.DataFrame) -> pd.DataFrame:
    ledger_nav = float(trial.loc[trial["Account Type"].isin(["ASSET","LIABILITY"]), "Account Balance"].where(
        trial["Account Type"].eq("ASSET"), -trial["Account Balance"]
    ).sum())
    nav = reported_nav.copy()
    nav["Date"] = pd.to_datetime(nav["Date"], errors="coerce").dt.date
    nav["Reported NAV"] = pd.to_numeric(nav["Reported NAV"], errors="coerce")
    nav = nav.dropna(subset=["Date","Reported NAV"])
    nav["Ledger Net Assets"] = ledger_nav
    nav["Difference"] = nav["Reported NAV"] - ledger_nav
    return nav


def fund_general_ledger_page() -> None:
    st.title("Institutional Fund Accounting & General Ledger")
    st.caption("Double-entry accounting workbench · user-supplied source records · base-currency ledger")
    with st.expander("1 · Chart of accounts", expanded=True):
        coa_file = st.file_uploader("Upload chart of accounts CSV", type=["csv"], key="gl_coa")
        coa_template = pd.DataFrame([
            ["1000","Cash and cash equivalents","ASSET","DEBIT"],
            ["2000","Accounts payable","LIABILITY","CREDIT"],
            ["3000","Paid-in capital","EQUITY","CREDIT"],
            ["4000","Investment income","INCOME","CREDIT"],
            ["5000","Management expenses","EXPENSE","DEBIT"],
        ], columns=ACCOUNT_COLUMNS)
        st.download_button("Download COA template", coa_template.to_csv(index=False), "ulil_coa_template.csv", "text/csv")
        accounts = pd.read_csv(coa_file) if coa_file else coa_template
        st.dataframe(accounts, use_container_width=True, hide_index=True)
    coa, coa_errors = validate_chart_of_accounts(accounts)
    for error in coa_errors:
        st.error(error)
    with st.expander("2 · Journal entries", expanded=True):
        journal_file = st.file_uploader("Upload journal lines CSV", type=["csv"], key="gl_journal")
        journal_template = pd.DataFrame([
            ["OPEN-001",1,date.today().isoformat(),"1000","Opening cash",100000,0],
            ["OPEN-001",2,date.today().isoformat(),"3000","Opening capital",0,100000],
        ], columns=JOURNAL_COLUMNS)
        st.download_button("Download journal template", journal_template.to_csv(index=False), "ulil_journal_template.csv", "text/csv")
        journal_raw = pd.read_csv(journal_file) if journal_file else journal_template
        st.dataframe(journal_raw, use_container_width=True, hide_index=True)
    journal, journal_errors = validate_journal(journal_raw, coa) if not coa_errors else (pd.DataFrame(), ["Correct the chart of accounts first."])
    for error in journal_errors:
        st.error(error)
    if coa_errors or journal_errors:
        st.warning("Posting and statements are blocked until all validation checks pass.")
        return
    dates = pd.to_datetime(journal["Date"])
    min_date, max_date = dates.min().date(), dates.max().date()
    period = st.date_input("Financial reporting period", value=(min_date,max_date), key="gl_period")
    if isinstance(period, tuple) and len(period) == 2:
        start_date, end_date = period
    else:
        start_date, end_date = min_date, max_date
    as_of = st.date_input("Trial balance as of", value=max_date, key="gl_asof")
    tb = build_trial_balance(coa, journal, as_of)
    tb.attrs["period_journal"] = journal.copy()
    statements = build_financial_statements(tb, start_date, end_date)
    st.subheader("Control totals")
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Journal debit", f"{journal['Debit'].sum():,.2f}")
    m2.metric("Journal credit", f"{journal['Credit'].sum():,.2f}")
    m3.metric("Net income (period)", f"{statements['net_income']:,.2f}")
    m4.metric("Balance sheet difference", f"{statements['balance_difference']:,.2f}")
    st.subheader("Trial balance")
    st.dataframe(tb, use_container_width=True, hide_index=True)
    st.download_button("Export trial balance", tb.to_csv(index=False), "ulil_trial_balance.csv", "text/csv")
    st.subheader("Income statement")
    st.dataframe(statements["income_statement"], use_container_width=True, hide_index=True)
    st.download_button("Export income statement", statements["income_statement"].to_csv(index=False), "ulil_income_statement.csv", "text/csv")
    st.subheader("Balance sheet")
    st.dataframe(statements["balance_sheet"], use_container_width=True, hide_index=True)
    st.write(f"**Assets:** {statements['total_assets']:,.2f} · **Liabilities:** {statements['total_liabilities']:,.2f} · **Equity incl. current profit:** {statements['equity_including_profit']:,.2f}")
    st.download_button("Export balance sheet", statements["balance_sheet"].to_csv(index=False), "ulil_balance_sheet.csv", "text/csv")
    if statements["balanced"]:
        st.success("Balance sheet equation balances.")
    else:
        st.warning("Balance sheet does not balance. Review opening balances, retained earnings and period selection.")
    st.subheader("NAV-to-ledger reconciliation")
    nav_file = st.file_uploader("Optional NAV statement CSV (Date, Reported NAV)", type=["csv"], key="gl_nav")
    if nav_file:
        nav_raw = pd.read_csv(nav_file)
        if not set(NAV_COLUMNS).issubset(nav_raw.columns):
            st.error("NAV CSV requires Date and Reported NAV columns.")
        else:
            nav_recon = reconcile_nav(tb, nav_raw[NAV_COLUMNS])
            st.dataframe(nav_recon, use_container_width=True, hide_index=True)
            st.download_button("Export NAV reconciliation", nav_recon.to_csv(index=False), "ulil_nav_gl_reconciliation.csv", "text/csv")
    st.caption("Control workbench only: no statutory accounting approval, fund administrator integration, bank/custodian feed, tax posting, multi-currency journal, or automatic posting to production books. Keep source files and period-end approvals under your own control.")

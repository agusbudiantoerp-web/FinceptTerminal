"""Institutional block-trade allocation and post-execution fairness controls.

This is an allocation planning/reconciliation tool; it does not route orders or
create broker/custodian records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

FILL_FIELDS = ["Trade Ref", "Symbol", "Side", "Filled Quantity", "Average Price"]
INSTRUCTION_FIELDS = ["Trade Ref", "Account", "Allocation %"]
OPTIONAL_FILL = ["Commission", "Currency"]
OPTIONAL_INSTRUCTION = ["Priority", "Lot Size"]


def _numeric(frame: pd.DataFrame, columns: list[str], label: str) -> pd.DataFrame:
    d = frame.copy()
    for col in columns:
        if d[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{label}: {col} cannot contain boolean values.")
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if d[columns].isna().any().any() or not np.isfinite(d[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: numeric fields must be finite.")
    return d


def allocate_block_fills(fills: pd.DataFrame, instructions: pd.DataFrame,
                         allocation_tolerance: float = 0.01) -> dict:
    """Allocate each executed block pro-rata to account instructions.

    Largest-remainder rounding preserves the exact executable quantity in lots.
    The residual is assigned by fractional remainder, then priority, then account.
    """
    if not isinstance(fills, pd.DataFrame):
        raise ValueError("Fills must be supplied as a DataFrame.")
    if not isinstance(instructions, pd.DataFrame):
        raise ValueError("Instructions must be supplied as a DataFrame.")
    if fills.columns.has_duplicates or instructions.columns.has_duplicates:
        raise ValueError("Input columns must be unique.")
    if not set(FILL_FIELDS).issubset(fills.columns):
        raise ValueError("Fills require: " + ", ".join(FILL_FIELDS))
    if not set(INSTRUCTION_FIELDS).issubset(instructions.columns):
        raise ValueError("Instructions require: " + ", ".join(INSTRUCTION_FIELDS))
    if fills.empty or instructions.empty:
        raise ValueError("Fills and allocation instructions cannot be empty.")
    if (isinstance(allocation_tolerance, (bool, np.bool_))
            or not isinstance(allocation_tolerance, (int, float, np.integer, np.floating))
            or not np.isfinite(allocation_tolerance) or allocation_tolerance < 0):
        raise ValueError("Allocation tolerance must be a finite non-negative number.")
    f = fills.copy()
    i = instructions.copy()
    if f[["Trade Ref", "Symbol", "Side"]].isna().any().any() or i[["Trade Ref", "Account"]].isna().any().any():
        raise ValueError("Trade Ref, Symbol, Side and Account cannot be null.")
    for col in ["Trade Ref", "Symbol", "Side"]:
        f[col] = f[col].astype(str).str.strip().str.upper()
    for col in ["Trade Ref", "Account"]:
        i[col] = i[col].astype(str).str.strip().str.upper()
    if f[["Trade Ref", "Symbol", "Side"]].eq("").any().any() or i[["Trade Ref", "Account"]].eq("").any().any():
        raise ValueError("Trade Ref, Symbol, Side and Account cannot be blank.")
    if not f["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Side must be BUY or SELL.")
    f = _numeric(f, ["Filled Quantity", "Average Price"], "Fills")
    i = _numeric(i, ["Allocation %"], "Instructions")
    if (f[["Filled Quantity", "Average Price"]] <= 0).any().any():
        raise ValueError("Filled Quantity and Average Price must be positive.")
    if (f["Filled Quantity"] % 1 != 0).any():
        raise ValueError("Filled Quantity must be a whole number of shares/contracts.")
    if "Commission" not in f: f["Commission"] = 0.0
    f = _numeric(f, ["Commission"], "Fills")
    if (f["Commission"] < 0).any(): raise ValueError("Commission cannot be negative.")
    if "Currency" not in f: f["Currency"] = "UNSPECIFIED"
    f["Currency"] = f["Currency"].astype(str).str.strip().str.upper()
    if f["Currency"].eq("").any(): raise ValueError("Currency cannot be blank.")
    if "Priority" not in i: i["Priority"] = 999
    if "Lot Size" not in i: i["Lot Size"] = 1
    i = _numeric(i, ["Priority", "Lot Size"], "Instructions")
    if ((i["Lot Size"] < 1).any() or (i["Lot Size"] % 1 != 0).any()
            or (i["Priority"] < 0).any() or (i["Priority"] % 1 != 0).any()):
        raise ValueError("Priority must be a non-negative integer and Lot Size a positive integer.")
    i["Lot Size"] = i["Lot Size"].astype(int)
    if f["Trade Ref"].duplicated().any():
        raise ValueError("Each fill Trade Ref must be unique in this batch.")
    if i.duplicated(["Trade Ref", "Account"]).any():
        raise ValueError("Each Trade Ref / Account instruction must be unique.")
    fill_refs, instruction_refs = set(f["Trade Ref"]), set(i["Trade Ref"])
    if fill_refs != instruction_refs:
        raise ValueError(f"Trade Ref mismatch. Missing instructions: {sorted(fill_refs-instruction_refs)}; no fill: {sorted(instruction_refs-fill_refs)}.")
    rows, summaries = [], []
    for _, fill in f.sort_values("Trade Ref").iterrows():
        alloc = i[i["Trade Ref"].eq(fill["Trade Ref"])].copy()
        total_pct = float(alloc["Allocation %"].sum())
        if not np.isfinite(total_pct) or total_pct <= 0:
            raise ValueError(f"{fill['Trade Ref']}: allocation percentage total must be finite and positive.")
        if ((alloc["Allocation %"] <= 0) | (alloc["Allocation %"] > 100)).any():
            raise ValueError(f"{fill['Trade Ref']}: Allocation % must be greater than 0 and at most 100.")
        if abs(total_pct - 100.0) > allocation_tolerance:
            raise ValueError(f"{fill['Trade Ref']}: allocation percentages total {total_pct:.6f}%, expected 100%.")
        weights = alloc["Allocation %"].to_numpy(dtype=float) / total_pct
        qty = float(fill["Filled Quantity"])
        lots = alloc["Lot Size"].to_numpy(dtype=int)
        raw_lots = qty * weights / lots
        base_lots = np.floor(raw_lots + 1e-12).astype(int)
        residual = int(round(qty - float(np.sum(base_lots * lots))))
        if residual < 0 or residual > int(lots.sum()) * len(lots):
            raise ValueError(f"{fill['Trade Ref']}: quantity cannot be reconciled to account lot sizes.")
        remainders = raw_lots - base_lots
        order = sorted(range(len(alloc)), key=lambda x: (-remainders[x], int(alloc.iloc[x]["Priority"]), str(alloc.iloc[x]["Account"])))
        remaining = residual
        for idx in order:
            add = min(remaining // lots[idx], 1)
            base_lots[idx] += add
            remaining -= add * lots[idx]
        if remaining != 0:
            raise ValueError(f"{fill['Trade Ref']}: residual {remaining:g} cannot be allocated under supplied lot sizes; review the fill quantity/lot rules.")
        allocated_qty = base_lots * lots
        with np.errstate(over="ignore", invalid="ignore"):
            notionals = allocated_qty.astype(float) * float(fill["Average Price"])
            gross_notional = qty * float(fill["Average Price"])
            notional_total = float(notionals.sum())
        if not np.isfinite(notionals).all() or not np.isfinite([gross_notional, notional_total]).all():
            raise ValueError(f"{fill['Trade Ref']}: allocated notional overflowed or is non-finite.")
        commissions = float(fill["Commission"]) * (notionals / notional_total) if notional_total > 0 else np.zeros(len(alloc))
        if not np.isfinite(commissions).all():
            raise ValueError(f"{fill['Trade Ref']}: commission allocation overflowed.")
        for n, (_, instruction) in enumerate(alloc.iterrows()):
            rows.append({
                "Trade Ref": fill["Trade Ref"], "Symbol": fill["Symbol"], "Side": fill["Side"],
                "Account": instruction["Account"], "Allocation %": float(instruction["Allocation %"]),
                "Allocated Quantity": int(allocated_qty[n]), "Average Price": float(fill["Average Price"]),
                "Allocated Notional": float(notionals[n]),
                "Expected Allocation Notional": float(gross_notional * float(instruction["Allocation %"]) / total_pct),
                "Allocated Commission": float(commissions[n]),
                "Currency": fill["Currency"], "Priority": int(instruction["Priority"]),
                "Lot Size": int(lots[n]), "Allocation Method": "PRO-RATA / LARGEST REMAINDER",
            })
        summaries.append({
            "Trade Ref": fill["Trade Ref"], "Symbol": fill["Symbol"], "Side": fill["Side"],
            "Filled Quantity": qty, "Allocated Quantity": int(allocated_qty.sum()),
            "Quantity Difference": qty - float(allocated_qty.sum()),
            "Gross Notional": gross_notional,
            "Allocated Commission": float(commissions.sum()), "Currency": fill["Currency"],
            "Status": "ALLOCATED" if abs(qty-float(allocated_qty.sum())) < 1e-9 else "BREAK",
        })
    detail, summary = pd.DataFrame(rows), pd.DataFrame(summaries)
    if not detail.empty:
        detail["Allocation Weight Actual %"] = detail.groupby("Trade Ref")["Allocated Notional"].transform(lambda x: x/x.sum()*100)
        detail["Allocation Deviation (pp)"] = (
            detail["Allocation Weight Actual %"] - detail["Allocation %"]
        )
        detail["Fairness Status"] = np.where(
            detail["Allocation Deviation (pp)"].abs() > 1.0 + 1e-9,
            "REVIEW", "WITHIN 1 PP"
        )
    currency_summary = (
        summary.groupby("Currency", as_index=False, sort=True)
        .agg(blocks=("Trade Ref", "count"),
             gross_notional=("Gross Notional", "sum"),
             allocated_commission=("Allocated Commission", "sum"))
    )
    instrument_summary = (
        summary.groupby(["Symbol", "Side", "Currency"], as_index=False, sort=True)
        .agg(blocks=("Trade Ref", "count"),
             filled_quantity=("Filled Quantity", "sum"),
             allocated_quantity=("Allocated Quantity", "sum"),
             gross_notional=("Gross Notional", "sum"),
             allocated_commission=("Allocated Commission", "sum"))
    )
    account_summary = (
        detail.groupby(["Account", "Symbol", "Side", "Currency"], as_index=False, sort=True)
        .agg(blocks=("Trade Ref", "nunique"),
             allocated_quantity=("Allocated Quantity", "sum"),
             allocated_notional=("Allocated Notional", "sum"),
             expected_allocation_notional=("Expected Allocation Notional", "sum"),
             allocated_commission=("Allocated Commission", "sum"))
    )
    account_summary["weighted_average_price"] = (
        account_summary["allocated_notional"] / account_summary["allocated_quantity"]
    )
    account_summary["allocation_vs_mandate_deviation_pct"] = (
        account_summary["allocated_notional"] / account_summary["expected_allocation_notional"] - 1
    ) * 100
    account_summary["allocation_fairness_status"] = np.where(
        account_summary["allocation_vs_mandate_deviation_pct"].abs() > 1.0,
        "REVIEW", "WITHIN 1%"
    )
    # Compare each account's realized allocation price with the VWAP of the
    # complete executed block population for the same instrument/side/currency.
    # The benchmark is built from broker fills, never from account allocations.
    instrument_benchmark = (
        summary.groupby(["Symbol", "Side", "Currency"], as_index=False, sort=True)
        .agg(benchmark_filled_quantity=("Filled Quantity", "sum"),
             benchmark_gross_notional=("Gross Notional", "sum"))
    )
    instrument_benchmark["instrument_vwap"] = (
        instrument_benchmark["benchmark_gross_notional"]
        / instrument_benchmark["benchmark_filled_quantity"]
    )
    account_summary = account_summary.merge(
        instrument_benchmark[["Symbol", "Side", "Currency", "instrument_vwap",
                              "benchmark_gross_notional"]],
        on=["Symbol", "Side", "Currency"], how="left", validate="many_to_one"
    )
    # Normalize execution quality so positive values always mean adverse
    # execution versus the broker-fill VWAP, regardless of trade direction.
    buy_mask = account_summary["Side"].eq("BUY")
    sell_mask = account_summary["Side"].eq("SELL")
    account_summary["execution_price_deviation_bps"] = (
        account_summary["weighted_average_price"] / account_summary["instrument_vwap"] - 1
    ) * 10000
    account_summary["execution_cost_bps"] = np.where(
        buy_mask,
        account_summary["execution_price_deviation_bps"],
        np.where(sell_mask, -account_summary["execution_price_deviation_bps"], np.nan),
    )
    account_summary["execution_cost_notional"] = (
        account_summary["allocated_notional"] * account_summary["execution_cost_bps"] / 10000
    )
    account_summary["execution_quality"] = np.select(
        [account_summary["execution_cost_bps"] > 1e-9,
         account_summary["execution_cost_bps"] < -1e-9],
        ["ADVERSE", "FAVORABLE"],
        default="AT VWAP",
    )
    account_summary["commission_bps"] = (
        account_summary["allocated_commission"] / account_summary["allocated_notional"] * 10000
    )
    account_summary["allocated_notional_share_pct"] = (
        account_summary["allocated_notional"]
        / account_summary["benchmark_gross_notional"] * 100
    )
    if not np.isfinite(account_summary[[
        "weighted_average_price", "instrument_vwap", "execution_price_deviation_bps",
        "commission_bps", "allocated_notional_share_pct", "execution_cost_bps",
        "execution_cost_notional", "expected_allocation_notional",
        "allocation_vs_mandate_deviation_pct"
    ]].to_numpy(dtype=float)).all():
        raise ValueError("Account execution-quality attribution contains non-finite values.")
    for table, label in ((currency_summary, "Currency"), (instrument_summary, "Instrument"), (account_summary, "Account")):
        numeric = table.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError(f"{label} summary contains non-finite totals.")
    return {"allocations": detail, "summary": summary,
            "currency_summary": currency_summary,
            "instrument_summary": instrument_summary,
            "account_summary": account_summary,
            "total_filled_quantity": float(summary["Filled Quantity"].sum()),
            "total_allocated_quantity": float(summary["Allocated Quantity"].sum()),
            "total_commission": float(summary["Allocated Commission"].sum()),
            "exceptions": summary[summary["Status"] != "ALLOCATED"].copy()}


def block_trade_allocation_page() -> None:
    st.title("INSTITUTIONAL BLOCK TRADE ALLOCATION")
    st.caption("Post-execution allocation across funds/accounts, lot-aware pro-rata distribution, commission apportionment and exception reporting. Allocation output is a review file, not a broker instruction.")
    fills_template = pd.DataFrame([{"Trade Ref":"BLK-001","Symbol":"BBCA.JK","Side":"BUY","Filled Quantity":1000,"Average Price":9500,"Commission":25000,"Currency":"IDR"}])
    inst_template = pd.DataFrame([
        {"Trade Ref":"BLK-001","Account":"FUND-A","Allocation %":60,"Priority":1,"Lot Size":100},
        {"Trade Ref":"BLK-001","Account":"FUND-B","Allocation %":40,"Priority":2,"Lot Size":100},
    ])
    a,b=st.columns(2)
    with a:
        st.download_button("DOWNLOAD EXECUTION FILLS TEMPLATE",fills_template.to_csv(index=False).encode(),"ulil_block_fills_template.csv","text/csv")
        fill_upload=st.file_uploader("Broker / block execution fills CSV",type=["csv"],key="block_alloc_fills")
    with b:
        st.download_button("DOWNLOAD ALLOCATION INSTRUCTIONS TEMPLATE",inst_template.to_csv(index=False).encode(),"ulil_allocation_instructions_template.csv","text/csv")
        instruction_upload=st.file_uploader("Fund / account allocation instructions CSV",type=["csv"],key="block_alloc_instructions")
    if fill_upload is None or instruction_upload is None:
        st.info("Unggah kedua file untuk menghitung alokasi. Trade Ref harus cocok; persentase per Trade Ref harus berjumlah 100%.")
        st.subheader("Template preview")
        st.dataframe(fills_template,use_container_width=True,hide_index=True)
        st.dataframe(inst_template,use_container_width=True,hide_index=True)
        return
    try:
        fills=pd.read_csv(fill_upload); instructions=pd.read_csv(instruction_upload)
        tolerance=st.number_input("Allocation percentage tolerance (pp)",min_value=0.0,max_value=1.0,value=0.01,step=0.01)
        result=allocate_block_fills(fills,instructions,float(tolerance))
    except Exception as exc:
        st.error(f"Allocation stopped: {exc}")
        return
    summary=result["summary"]; detail=result["allocations"]
    k=st.columns(4)
    k[0].metric("BLOCKS", len(summary))
    k[1].metric("ALLOCATED ACCOUNTS", detail["Account"].nunique())
    k[2].metric("CURRENCIES", summary["Currency"].nunique())
    k[3].metric("EXCEPTIONS", len(result["exceptions"]))
    t1,t2,t3,t4,t5=st.tabs(["Allocation Book","Block Reconciliation","Currency & Instrument","Account Attribution","Method & Controls"])
    with t1:
        st.dataframe(detail,use_container_width=True,hide_index=True)
        st.download_button("EXPORT ALLOCATION BOOK CSV",detail.to_csv(index=False).encode(),"ulil_block_allocation_book.csv","text/csv")
    with t2:
        st.dataframe(summary,use_container_width=True,hide_index=True)
        st.download_button("EXPORT BLOCK CONTROL CSV",summary.to_csv(index=False).encode(),"ulil_block_allocation_control.csv","text/csv")
    with t3:
        st.subheader("Currency-level reconciliation")
        st.dataframe(result["currency_summary"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT CURRENCY SUMMARY CSV",
                           result["currency_summary"].to_csv(index=False).encode(),
                           "ulil_block_currency_summary.csv", "text/csv")
        st.subheader("Instrument-level reconciliation")
        st.dataframe(result["instrument_summary"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT INSTRUMENT SUMMARY CSV",
                           result["instrument_summary"].to_csv(index=False).encode(),
                           "ulil_block_instrument_summary.csv", "text/csv")
    with t4:
        st.subheader("Account-level allocation & execution-quality attribution (currency-separated)")
        st.caption("Account weighted-average execution price is compared with the full broker-fill VWAP for the same symbol, side and currency. Direction-normalized execution cost is positive when adverse and negative when favorable for both BUY and SELL; estimated cost notional is a benchmark-relative diagnostic, not a realized broker fee. Raw price deviation, commission bps and notional share remain separately visible.")
        st.dataframe(result["account_summary"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT ACCOUNT ATTRIBUTION CSV",
                           result["account_summary"].to_csv(index=False).encode(),
                           "ulil_block_account_attribution.csv", "text/csv")
    with t5:
        st.markdown("""- Pro-rata allocation based on approved allocation percentages.
- Whole-lot rounding uses largest fractional remainder, then priority and account as deterministic tie-breakers.
- Commission is apportioned by allocated notional.
- Every fill must have matching instructions; no account is silently dropped.
- Mixed-currency totals are not FX-normalized.
- Review mandate restrictions, restricted lists, minimum denominations, client fairness, and applicable market rules before approval.""")
        st.warning("No live broker, fund administrator, custodian, or regulatory system is connected. Output requires independent approval and reconciliation.")
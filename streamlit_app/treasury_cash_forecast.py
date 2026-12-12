from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

EVENT_COLUMNS = ["Date", "Currency", "Event Type", "Description", "Amount"]
BALANCE_COLUMNS = ["Currency", "Opening Balance"]


def build_cash_forecast(balances: pd.DataFrame, events: pd.DataFrame, as_of: str | pd.Timestamp,
                        horizon_days: int = 30, stress_outflows: float = 0.0,
                        inflow_realization: float = 1.0) -> pd.DataFrame:
    if balances is None or not set(BALANCE_COLUMNS).issubset(balances.columns):
        raise ValueError("Opening balances wajib memiliki Currency dan Opening Balance.")
    if events is None or not set(EVENT_COLUMNS).issubset(events.columns):
        raise ValueError("Events wajib memiliki Date, Currency, Event Type, Description dan Amount.")
    horizon = int(horizon_days)
    stress, realization = float(stress_outflows), float(inflow_realization)
    if not 1 <= horizon <= 365 or not np.isfinite([stress, realization]).all() or stress < 0 or not 0 <= realization <= 1:
        raise ValueError("Horizon 1–365 hari; stress outflow >=0; inflow realization 0–1.")
    start = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(start):
        raise ValueError("Tanggal as-of tidak valid.")
    b = balances[BALANCE_COLUMNS].copy()
    b["Currency"] = b["Currency"].astype(str).str.strip().str.upper()
    b["Opening Balance"] = pd.to_numeric(b["Opening Balance"], errors="coerce")
    if b.empty or b["Currency"].eq("").any() or b["Currency"].duplicated().any() or b["Opening Balance"].isna().any():
        raise ValueError("Opening balance harus valid dan satu baris per currency.")
    if not np.isfinite(b["Opening Balance"].to_numpy(dtype=float)).all():
        raise ValueError("Opening balance harus finite.")
    e = events[EVENT_COLUMNS].copy()
    e["Date"] = pd.to_datetime(e["Date"], errors="coerce")
    e["Currency"] = e["Currency"].astype(str).str.strip().str.upper()
    e["Event Type"] = e["Event Type"].astype(str).str.strip().str.upper()
    e["Amount"] = pd.to_numeric(e["Amount"], errors="coerce")
    if e[["Date", "Amount"]].isna().any().any() or e["Currency"].eq("").any():
        raise ValueError("Tanggal, currency dan amount event harus valid.")
    if not np.isfinite(e["Amount"].to_numpy(dtype=float)).all() or (e["Amount"] < 0).any():
        raise ValueError("Amount event harus finite dan non-negatif; arah ditentukan Event Type.")
    if not e["Event Type"].isin(["INFLOW", "OUTFLOW"]).all():
        raise ValueError("Event Type hanya INFLOW atau OUTFLOW.")
    unknown = sorted(set(e["Currency"]) - set(b["Currency"]))
    if unknown:
        raise ValueError("Currency event belum memiliki opening balance: " + ", ".join(unknown))
    if ((e["Date"] < start) | (e["Date"] > start + pd.Timedelta(days=horizon))).any():
        raise ValueError("Event harus berada dalam rentang tanggal as-of sampai horizon.")
    e["Signed Amount"] = np.where(e["Event Type"].eq("INFLOW"), e["Amount"] * realization,
                                  -e["Amount"] * (1.0 + stress))
    daily = e.groupby(["Date", "Currency"], as_index=False)["Signed Amount"].sum()
    frames = []
    for _, row in b.iterrows():
        currency = row["Currency"]
        dates = pd.date_range(start.normalize(), (start + pd.Timedelta(days=horizon)).normalize(), freq="D")
        series = daily[daily["Currency"].eq(currency)].groupby("Date")["Signed Amount"].sum()
        flows = series.reindex(dates, fill_value=0.0)
        opening = float(row["Opening Balance"])
        closing = opening + flows.cumsum()
        frames.append(pd.DataFrame({"Date": dates, "Currency": currency, "Opening Balance": opening,
                                    "Net Cash Flow": flows.to_numpy(), "Projected Closing Balance": closing.to_numpy()}))
    result = pd.concat(frames, ignore_index=True)
    result["Funding Required"] = (-result["Projected Closing Balance"]).clip(lower=0)
    result["Liquidity Status"] = np.where(result["Projected Closing Balance"] < 0, "DEFICIT", "FUNDED")
    return result


def summarize_cash_forecast(forecast: pd.DataFrame) -> pd.DataFrame:
    if forecast.empty:
        return pd.DataFrame(columns=["Currency", "Opening Balance", "Minimum Projected Cash", "Ending Projected Cash", "Peak Funding Required", "Deficit Days"])
    rows = []
    for currency, group in forecast.groupby("Currency"):
        rows.append({"Currency": currency, "Opening Balance": float(group["Opening Balance"].iloc[0]),
                     "Minimum Projected Cash": float(group["Projected Closing Balance"].min()),
                     "Ending Projected Cash": float(group["Projected Closing Balance"].iloc[-1]),
                     "Peak Funding Required": float(group["Funding Required"].max()),
                     "Deficit Days": int(group["Liquidity Status"].eq("DEFICIT").sum())})
    return pd.DataFrame(rows)


def treasury_cash_forecast_page() -> None:
    st.title("Fund Treasury & Cash Forecasting")
    st.caption("Multi-currency daily cash ladder, dated inflows/outflows, liquidity deficits and stress scenarios. Forecasts are only as reliable as user-supplied balances and obligations.")
    btemplate = pd.DataFrame([{"Currency":"IDR","Opening Balance":5_000_000_000},{"Currency":"USD","Opening Balance":250_000}])
    etemplate = pd.DataFrame([
        {"Date":pd.Timestamp.today().date().isoformat(),"Currency":"IDR","Event Type":"OUTFLOW","Description":"Operating payment","Amount":750_000_000},
        {"Date":(pd.Timestamp.today()+pd.Timedelta(days=7)).date().isoformat(),"Currency":"IDR","Event Type":"INFLOW","Description":"Receivable collection","Amount":1_200_000_000},
        {"Date":(pd.Timestamp.today()+pd.Timedelta(days=14)).date().isoformat(),"Currency":"USD","Event Type":"OUTFLOW","Description":"Supplier settlement","Amount":50_000},
    ])
    st.download_button("Download opening balance template", btemplate.to_csv(index=False).encode(), "ulil_treasury_opening_balances.csv", "text/csv")
    st.download_button("Download cash event template", etemplate.to_csv(index=False).encode(), "ulil_treasury_cash_events.csv", "text/csv")
    c1,c2=st.columns(2)
    with c1:
        bf=st.file_uploader("Opening balances CSV",type=["csv"],key="treasury_balances")
    with c2:
        ef=st.file_uploader("Dated cash events CSV",type=["csv"],key="treasury_events")
    balances=pd.read_csv(bf) if bf else btemplate
    events=pd.read_csv(ef) if ef else etemplate
    x1,x2,x3=st.columns(3)
    with x1:
        as_of=st.date_input("Forecast as-of date",value=pd.Timestamp.today().date())
    with x2:
        horizon=st.slider("Forecast horizon (days)",1,180,30)
        stress=st.slider("Outflow stress uplift (%)",0,200,20)/100
    with x3:
        realization=st.slider("Inflow realization (%)",0,100,90)/100
    try:
        forecast=build_cash_forecast(balances,events,as_of,horizon,stress,realization)
        summary=summarize_cash_forecast(forecast)
    except (ValueError,TypeError) as exc:
        st.error(str(exc))
        return
    st.subheader("Currency-level liquidity position")
    st.dataframe(summary,use_container_width=True,hide_index=True)
    st.subheader("Daily cash ladder")
    currency=st.selectbox("Currency view",summary["Currency"].tolist())
    view=forecast[forecast["Currency"].eq(currency)].set_index("Date")
    st.line_chart(view[["Projected Closing Balance"]])
    deficits=view[view["Liquidity Status"].eq("DEFICIT")]
    if not deficits.empty:
        st.error(f"Liquidity deficit detected: {len(deficits)} day(s); peak funding required {deficits['Funding Required'].max():,.2f} {currency}.")
        st.dataframe(deficits.reset_index(),use_container_width=True,hide_index=True)
    else:
        st.success("No daily cash deficit detected for this currency under the selected assumptions.")
    st.download_button("Export daily cash forecast",forecast.to_csv(index=False).encode(),"ulil_treasury_cash_forecast.csv","text/csv")
    st.download_button("Export treasury summary",summary.to_csv(index=False).encode(),"ulil_treasury_liquidity_summary.csv","text/csv")
    st.caption("Currencies are forecast independently. No FX conversion, intercompany netting, facility drawdown, interest accrual, settlement-calendar adjustment or automatic payment instruction is performed.")

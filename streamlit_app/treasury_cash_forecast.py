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




def build_consolidated_cash_forecast(forecast: pd.DataFrame, fx_rates: pd.DataFrame,
                                     base_currency: str, as_of: str | pd.Timestamp,
                                     fx_shocks: pd.DataFrame | None = None,
                                     max_fx_age_days: int = 3) -> dict:
    """Translate each currency cash ladder to base currency using explicit dated FX rates."""
    required_forecast = {"Date", "Currency", "Net Cash Flow", "Projected Closing Balance"}
    if not isinstance(forecast, pd.DataFrame) or forecast.empty or not required_forecast.issubset(forecast.columns):
        raise ValueError("Forecast input must contain Date, Currency, Net Cash Flow and Projected Closing Balance.")
    required_fx = {"Currency", "Rate to Base", "Valuation Date"}
    if not isinstance(fx_rates, pd.DataFrame) or not required_fx.issubset(fx_rates.columns):
        raise ValueError("FX rates require Currency, Rate to Base and Valuation Date.")
    base = str(base_currency or "").strip().upper()
    if len(base) != 3 or not base.isalpha():
        raise ValueError("Base currency must be a three-letter ISO currency code.")
    if not isinstance(max_fx_age_days, int) or max_fx_age_days < 0:
        raise ValueError("Maximum FX age must be a non-negative integer.")
    start = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(start):
        raise ValueError("As-of date is invalid.")
    start_date = start.date()
    fx = fx_rates[["Currency", "Rate to Base", "Valuation Date"]].copy()
    fx["Currency"] = fx["Currency"].astype(str).str.strip().str.upper()
    fx["Rate to Base"] = pd.to_numeric(fx["Rate to Base"], errors="coerce")
    parsed = pd.to_datetime(fx["Valuation Date"], errors="coerce", utc=True)
    if fx.empty or fx["Currency"].eq("").any() or fx["Currency"].duplicated().any():
        raise ValueError("FX currencies must be non-empty and unique.")
    if fx["Rate to Base"].isna().any() or not np.isfinite(fx["Rate to Base"].to_numpy(dtype=float)).all() or (fx["Rate to Base"] <= 0).any():
        raise ValueError("FX rates must be finite and positive.")
    if parsed.isna().any() or (parsed.dt.date > start_date).any():
        raise ValueError("FX valuation dates must be valid and not later than the as-of date.")
    fx["Valuation Date"] = parsed.dt.date.astype(str)
    fx["FX Age (Days)"] = [(start_date - pd.Timestamp(x).date()).days for x in fx["Valuation Date"]]
    fx["FX Status"] = np.where(fx["FX Age (Days)"] > max_fx_age_days, "STALE", "CURRENT")
    base_row = fx[fx["Currency"].eq(base)]
    if len(base_row) != 1 or abs(float(base_row.iloc[0]["Rate to Base"]) - 1.0) > 1e-9:
        raise ValueError(f"FX table must include {base} with Rate to Base = 1.")
    currencies = set(forecast["Currency"].astype(str).str.strip().str.upper())
    required_currencies = currencies | {base}\n    missing = required_currencies - set(fx["Currency"])
    if missing:
        raise ValueError("Missing FX rates for: " + ", ".join(sorted(missing)))
    if fx_shocks is None:
        shocks = pd.DataFrame({"Currency": sorted(currencies), "FX Shock %": 0.0})
    else:
        if not {"Currency", "FX Shock %"}.issubset(fx_shocks.columns):
            raise ValueError("FX shocks require Currency and FX Shock %.")
        shocks = fx_shocks[["Currency", "FX Shock %"]].copy()
    shocks["Currency"] = shocks["Currency"].astype(str).str.strip().str.upper()
    shocks["FX Shock %"] = pd.to_numeric(shocks["FX Shock %"], errors="coerce")
    if shocks.empty or shocks["Currency"].eq("").any() or shocks["Currency"].duplicated().any() or shocks["FX Shock %"].isna().any():
        raise ValueError("FX shocks must have one finite shock per currency.")
    if not np.isfinite(shocks["FX Shock %"].to_numpy(dtype=float)).all() or (shocks["FX Shock %"] < -100).any() or (shocks["FX Shock %"] > 500).any():
        raise ValueError("FX shocks must be between -100% and +500%.")
    if set(shocks["Currency"]) != currencies:
        raise ValueError("FX shocks must cover exactly the forecast currencies.")
    if not np.isclose(float(shocks.loc[shocks["Currency"].eq(base), "FX Shock %"].iloc[0]), 0.0):
        raise ValueError("Base currency FX shock must be 0%.")
    fx = fx.merge(shocks, on="Currency", how="inner", validate="one_to_one")
    fx["Stressed Rate to Base"] = fx["Rate to Base"] * (1 + fx["FX Shock %"] / 100.0)
    rate_map = fx.set_index("Currency")["Stressed Rate to Base"]
    detail = forecast.copy()
    detail["Currency"] = detail["Currency"].astype(str).str.strip().str.upper()
    detail["FX Rate to Base"] = detail["Currency"].map(rate_map)
    detail["Closing Cash (Base)"] = detail["Projected Closing Balance"] * detail["FX Rate to Base"]
    detail["Net Cash Flow (Base)"] = detail["Net Cash Flow"] * detail["FX Rate to Base"]
    consolidated = detail.groupby("Date", as_index=False).agg(
        **{"Consolidated Closing Cash (Base)": ("Closing Cash (Base)", "sum"),
           "Consolidated Net Cash Flow (Base)": ("Net Cash Flow (Base)", "sum")})
    consolidated["Funding Required (Base)"] = (-consolidated["Consolidated Closing Cash (Base)"]).clip(lower=0)
    summary = detail.groupby("Currency", as_index=False).agg(
        **{"Minimum Closing Cash (Base)": ("Closing Cash (Base)", "min"),
           "Ending Closing Cash (Base)": ("Closing Cash (Base)", "last"),
           "Peak Negative Cash (Base)": ("Closing Cash (Base)", lambda x: max(0.0, -float(x.min())))})
    summary = summary.merge(fx[["Currency", "Rate to Base", "FX Shock %", "Stressed Rate to Base", "FX Age (Days)", "FX Status"]], on="Currency", how="left")
    return {"base_currency": base, "detail": detail, "consolidated": consolidated,
            "currency_summary": summary, "fx_rates": fx,
            "minimum_consolidated_cash": float(consolidated["Consolidated Closing Cash (Base)"].min()),
            "peak_funding_required": float(consolidated["Funding Required (Base)"].max()),
            "ending_consolidated_cash": float(consolidated["Consolidated Closing Cash (Base)"].iloc[-1]),
            "stale_fx_count": int(fx["FX Status"].eq("STALE").sum())}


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

    st.divider()
    st.subheader("CONSOLIDATED BASE-CURRENCY CASH & FX STRESS")
    st.caption("Translate all currency cash ladders into one reporting currency using explicitly supplied FX rates. FX shocks are applied multiplicatively to each non-base currency rate.")
    fx1,fx2=st.columns(2)
    with fx1:
        base_currency=st.text_input("Reporting / base currency",value="IDR",max_chars=3,key="treasury_base_currency").strip().upper()
        max_fx_age=st.number_input("Maximum FX rate age (days)",min_value=0,max_value=60,value=3,key="treasury_fx_age")
    currencies=sorted(set(balances["Currency"].astype(str).str.strip().str.upper().unique().tolist()) | {base_currency})
    rate_template=pd.DataFrame([{"Currency":cur,"Rate to Base":1.0 if cur==base_currency else None,
                                 "Valuation Date":pd.Timestamp(as_of).date().isoformat()} for cur in currencies])
    fx_upload=st.file_uploader("Upload FX rates CSV (Currency, Rate to Base, Valuation Date)",type=["csv"],key="treasury_consolidated_fx_rates")
    fx_rates=pd.read_csv(fx_upload) if fx_upload is not None else st.data_editor(rate_template,use_container_width=True,hide_index=True,key="treasury_consolidated_fx_editor")
    shock_template=pd.DataFrame([{"Currency":cur,"FX Shock %":0.0} for cur in currencies])
    shock_edit=st.data_editor(shock_template,use_container_width=True,hide_index=True,key="treasury_consolidated_fx_shocks")
    if st.button("RUN CONSOLIDATED FX CASH LADDER",type="primary",key="treasury_run_consolidated_fx"):
        try:
            result=build_consolidated_cash_forecast(forecast,fx_rates,base_currency,as_of,shock_edit,int(max_fx_age))
            st.session_state["treasury_consolidated_fx_result"]=result
            st.session_state.pop("treasury_consolidated_fx_error",None)
        except (ValueError,TypeError,KeyError) as exc:
            st.session_state["treasury_consolidated_fx_error"]=str(exc)
            st.session_state.pop("treasury_consolidated_fx_result",None)
    if st.session_state.get("treasury_consolidated_fx_error"):
        st.error(st.session_state["treasury_consolidated_fx_error"])
    fx_result=st.session_state.get("treasury_consolidated_fx_result")
    if fx_result:
        q=st.columns(4)
        q[0].metric("ENDING CONSOLIDATED CASH",f'{fx_result["ending_consolidated_cash"]:,.2f} {fx_result["base_currency"]}')
        q[1].metric("MINIMUM CONSOLIDATED CASH",f'{fx_result["minimum_consolidated_cash"]:,.2f}')
        q[2].metric("PEAK FUNDING GAP",f'{fx_result["peak_funding_required"]:,.2f}')
        q[3].metric("STALE FX RATES",str(fx_result["stale_fx_count"]))
        st.subheader("Consolidated cash ladder")
        st.line_chart(fx_result["consolidated"].set_index("Date")["Consolidated Closing Cash (Base)"])
        st.dataframe(fx_result["consolidated"],use_container_width=True,hide_index=True)
        st.subheader("Currency-level base valuation and FX contribution")
        st.dataframe(fx_result["currency_summary"],use_container_width=True,hide_index=True)
        st.download_button("EXPORT CONSOLIDATED CASH LADDER",fx_result["consolidated"].to_csv(index=False).encode(),"ulil_treasury_consolidated_cash_ladder.csv","text/csv")
        st.download_button("EXPORT CURRENCY FX ATTRIBUTION",fx_result["currency_summary"].to_csv(index=False).encode(),"ulil_treasury_currency_fx_attribution.csv","text/csv")

    st.caption("Cash events remain forecast independently by currency; consolidation is a reporting translation, not cash pooling, intercompany netting, facility drawdown, settlement-calendar adjustment or payment execution.")

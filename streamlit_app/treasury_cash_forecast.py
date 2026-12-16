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
    if isinstance(horizon_days, (bool, np.bool_)) or not isinstance(horizon_days, (int, np.integer)) or not 1 <= horizon_days <= 365:
        raise ValueError("Horizon must be a whole number from 1 to 365 days.")
    horizon = int(horizon_days)
    if isinstance(stress_outflows, (bool, np.bool_)) or isinstance(inflow_realization, (bool, np.bool_)):
        raise ValueError("Stress and inflow realization must be numeric, not boolean.")
    try:
        stress, realization = float(stress_outflows), float(inflow_realization)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Stress and inflow realization must be numeric.") from exc
    if not np.isfinite([stress, realization]).all() or stress < 0 or not 0 <= realization <= 1:
        raise ValueError("Stress outflow must be finite and non-negative; inflow realization must be between 0 and 1.")
    if not isinstance(balances, pd.DataFrame) or balances.columns.has_duplicates or not isinstance(events, pd.DataFrame) or events.columns.has_duplicates:
        raise ValueError("Balances and events must be DataFrames with unique column names.")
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
    numeric = result[["Opening Balance", "Net Cash Flow", "Projected Closing Balance"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Cash forecast calculations overflowed; reduce balance, event or stress magnitudes.")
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
    if isinstance(max_fx_age_days, (bool, np.bool_)) or not isinstance(max_fx_age_days, (int, np.integer)) or max_fx_age_days < 0:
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
    required_currencies = currencies | {base}
    missing = required_currencies - set(fx["Currency"])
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
    if set(shocks["Currency"]) != required_currencies:
        raise ValueError("FX shocks must cover exactly the forecast currencies and base currency.")
    if not np.isclose(float(shocks.loc[shocks["Currency"].eq(base), "FX Shock %"].iloc[0]), 0.0):
        raise ValueError("Base currency FX shock must be 0%.")
    fx = fx.merge(shocks, on="Currency", how="inner", validate="one_to_one")
    with np.errstate(over="ignore", invalid="ignore"):
        fx["Stressed Rate to Base"] = fx["Rate to Base"] * (1 + fx["FX Shock %"] / 100.0)
    if not np.isfinite(fx["Stressed Rate to Base"].to_numpy(dtype=float)).all() or (fx["Stressed Rate to Base"] <= 0).any():
        raise ValueError("Stressed FX rates must remain finite and positive.")
    rate_map = fx.set_index("Currency")["Stressed Rate to Base"]
    detail = forecast.copy()
    detail["Currency"] = detail["Currency"].astype(str).str.strip().str.upper()
    detail["FX Rate to Base"] = detail["Currency"].map(rate_map)
    with np.errstate(over="ignore", invalid="ignore"):
        detail["Closing Cash (Base)"] = detail["Projected Closing Balance"] * detail["FX Rate to Base"]
        detail["Net Cash Flow (Base)"] = detail["Net Cash Flow"] * detail["FX Rate to Base"]
    if not np.isfinite(detail[["Closing Cash (Base)", "Net Cash Flow (Base)"]].to_numpy(dtype=float)).all():
        raise ValueError("Consolidated cash translation overflowed; check balances and FX rates.")
    consolidated = detail.groupby("Date", as_index=False).agg(
        **{"Consolidated Closing Cash (Base)": ("Closing Cash (Base)", "sum"),
           "Consolidated Net Cash Flow (Base)": ("Net Cash Flow (Base)", "sum")})
    if not np.isfinite(consolidated[["Consolidated Closing Cash (Base)", "Consolidated Net Cash Flow (Base)"]].to_numpy(dtype=float)).all():
        raise ValueError("Consolidated cash aggregation overflowed.")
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




def simulate_cashflow_at_risk(balances: pd.DataFrame, events: pd.DataFrame, as_of: str | pd.Timestamp,
                              horizon_days: int = 30, simulations: int = 5000,
                              outflow_volatility: float = 0.15,
                              inflow_realization: float = 0.90,
                              inflow_volatility: float = 0.10,
                              seed: int = 2026) -> dict:
    """Monte Carlo cash ladder with uncertain outflow sizes and inflow realization."""
    build_cash_forecast(balances, events, as_of, horizon_days, 0.0, 1.0)
    if isinstance(simulations, (bool, np.bool_)) or not isinstance(simulations, (int, np.integer)) or not 100 <= simulations <= 50000:
        raise ValueError("Simulations must be an integer between 100 and 50,000.")
    if any(isinstance(x, (bool, np.bool_)) for x in (outflow_volatility, inflow_realization, inflow_volatility)):
        raise ValueError("Monte Carlo assumptions must be numeric, not boolean.")
    try:
        assumptions = [float(outflow_volatility), float(inflow_realization), float(inflow_volatility)]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Monte Carlo assumptions must be numeric.") from exc
    if not np.isfinite(assumptions).all() or not 0 <= outflow_volatility <= 1.5 or not 0 <= inflow_realization <= 1 or not 0 <= inflow_volatility <= 1:
        raise ValueError("Invalid outflow volatility or inflow realization assumptions.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Random seed must be a non-negative integer.")
    start = pd.to_datetime(as_of).normalize()
    dates = pd.date_range(start, start + pd.Timedelta(days=int(horizon_days)), freq="D")
    b = balances[["Currency", "Opening Balance"]].copy()
    b["Currency"] = b["Currency"].astype(str).str.strip().str.upper()
    b["Opening Balance"] = pd.to_numeric(b["Opening Balance"], errors="coerce")
    e = events[EVENT_COLUMNS].copy()
    e["Date"] = pd.to_datetime(e["Date"], errors="coerce").dt.normalize()
    e["Currency"] = e["Currency"].astype(str).str.strip().str.upper()
    e["Event Type"] = e["Event Type"].astype(str).str.strip().str.upper()
    e["Amount"] = pd.to_numeric(e["Amount"], errors="coerce")
    rng = np.random.default_rng(seed)
    daily_rows, summary_rows = [], []
    for _, balance in b.iterrows():
        currency = balance["Currency"]
        flows = np.zeros((simulations, len(dates)), dtype=float)
        for _, event in e[e["Currency"].eq(currency)].iterrows():
            day_index = int((event["Date"] - dates[0]).days)
            amount = float(event["Amount"])
            if event["Event Type"] == "INFLOW":
                factor = np.clip(rng.normal(inflow_realization, inflow_volatility, simulations), 0.0, 1.0)
                flows[:, day_index] += amount * factor
            else:
                sigma = float(outflow_volatility)
                factor = rng.lognormal(mean=-0.5 * sigma * sigma, sigma=sigma, size=simulations)
                flows[:, day_index] -= amount * factor
        closing = float(balance["Opening Balance"]) + np.cumsum(flows, axis=1)
        p05, p50, p95 = np.quantile(closing, [0.05, 0.50, 0.95], axis=0)
        deficit_probability = (closing < 0).mean(axis=0) * 100.0
        for i, day in enumerate(dates):
            daily_rows.append({"Date": day, "Currency": currency, "Cash P05": p05[i],
                               "Cash P50": p50[i], "Cash P95": p95[i],
                               "Probability of Deficit %": deficit_probability[i]})
        peak_gap = np.maximum(0.0, -closing.min(axis=1))
        q95 = float(np.quantile(peak_gap, 0.95))
        tail = peak_gap[peak_gap >= q95]
        summary_rows.append({"Currency": currency,
            "Probability of Any Deficit %": float((peak_gap > 0).mean() * 100.0),
            "Peak Funding Gap P95": q95,
            "Peak Funding Gap ES95": float(tail.mean()) if len(tail) else q95,
            "Minimum Cash P05": float(np.quantile(closing.min(axis=1), 0.05)),
            "Ending Cash P50": float(np.median(closing[:, -1]))})
    return {"daily_percentiles": pd.DataFrame(daily_rows),
            "summary": pd.DataFrame(summary_rows), "simulations": simulations,
            "seed": seed, "horizon_days": int(horizon_days)}



def reverse_stress_cash_forecast(balances: pd.DataFrame, events: pd.DataFrame, as_of: str | pd.Timestamp,
                                horizon_days: int = 30, inflow_realization_levels: tuple[float, ...] = (1.0, 0.9, 0.75, 0.5),
                                max_outflow_uplift: float = 5.0, iterations: int = 60) -> pd.DataFrame:
    """Solve the smallest proportional outflow uplift that creates a cash deficit."""
    if isinstance(max_outflow_uplift, (bool, np.bool_)) or not np.isfinite(max_outflow_uplift) or max_outflow_uplift < 0:
        raise ValueError("Maximum outflow uplift must be finite and non-negative.")
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)) or not 1 <= iterations <= 100:
        raise ValueError("Iterations must be a whole number from 1 to 100.")
    levels = list(inflow_realization_levels)
    if not levels or any(isinstance(x, (bool, np.bool_)) for x in levels):
        raise ValueError("At least one numeric inflow realization level is required.")
    levels = [float(x) for x in levels]
    if not np.isfinite(levels).all() or any(x < 0 or x > 1 for x in levels) or len(set(levels)) != len(levels):
        raise ValueError("Inflow realization levels must be unique values from 0 to 1.")
    baseline = build_cash_forecast(balances, events, as_of, horizon_days, 0.0, 1.0)
    rows = []
    for realization in levels:
        def has_deficit(uplift: float, currency: str) -> bool:
            forecast = build_cash_forecast(balances, events, as_of, horizon_days, uplift, realization)
            return bool(forecast.loc[forecast["Currency"].eq(currency), "Projected Closing Balance"].lt(0).any())
        for currency in baseline["Currency"].unique():
            base_breach = has_deficit(0.0, currency)
            max_breach = has_deficit(float(max_outflow_uplift), currency)
            if base_breach:
                threshold, status = 0.0, "ALREADY IN DEFICIT"
            elif not max_breach:
                threshold, status = np.nan, "NO BREACH WITHIN SEARCH RANGE"
            else:
                low, high = 0.0, float(max_outflow_uplift)
                for _ in range(int(iterations)):
                    mid = (low + high) / 2.0
                    if has_deficit(mid, currency):
                        high = mid
                    else:
                        low = mid
                threshold, status = high, "BREACH THRESHOLD FOUND"
            rows.append({"Currency": currency, "Inflow Realization %": realization * 100.0,
                         "Minimum Outflow Uplift %": threshold * 100.0 if np.isfinite(threshold) else np.nan,
                         "Search Maximum Uplift %": float(max_outflow_uplift) * 100.0,
                         "Status": status})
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


    st.divider()
    st.subheader("MONTE CARLO CASH-FLOW AT RISK")
    st.caption("Estimate distribution of daily cash balances and peak funding gaps from uncertain outflow sizes and inflow realization. This is a scenario simulation, not a bank-confirmed liquidity forecast.")
    mc1,mc2,mc3,mc4=st.columns(4)
    mc_sims=mc1.number_input("Monte Carlo paths",min_value=100,max_value=50000,value=5000,step=500,key="treasury_mc_sims")
    out_vol=mc2.slider("Outflow size volatility",0.0,1.0,0.15,0.05,key="treasury_mc_out_vol")
    inflow_mean=mc3.slider("Mean inflow realization",0.0,1.0,0.90,0.05,key="treasury_mc_in_mean")
    inflow_vol=mc4.slider("Inflow realization volatility",0.0,0.5,0.10,0.05,key="treasury_mc_in_vol")
    mc_seed=st.number_input("Reproducible random seed",min_value=0,max_value=2147483647,value=2026,step=1,key="treasury_mc_seed")
    if st.button("RUN MONTE CARLO CASH RISK",type="primary",key="treasury_run_mc"):
        try:
            mc_result=simulate_cashflow_at_risk(balances,events,as_of,horizon,int(mc_sims),out_vol,inflow_mean,inflow_vol,int(mc_seed))
            st.session_state["treasury_mc_result"]=mc_result
            st.session_state.pop("treasury_mc_error",None)
        except (ValueError,TypeError,KeyError) as exc:
            st.session_state["treasury_mc_error"]=str(exc)
            st.session_state.pop("treasury_mc_result",None)
    if st.session_state.get("treasury_mc_error"):
        st.error(st.session_state["treasury_mc_error"])
    mc_result=st.session_state.get("treasury_mc_result")
    if mc_result:
        st.caption(f'{mc_result["simulations"]:,} paths · {mc_result["horizon_days"]}-day horizon · seed {mc_result["seed"]}')
        st.dataframe(mc_result["summary"],use_container_width=True,hide_index=True)
        mc_currency=st.selectbox("Monte Carlo currency view",mc_result["summary"]["Currency"].tolist(),key="treasury_mc_currency")
        mc_view=mc_result["daily_percentiles"][mc_result["daily_percentiles"]["Currency"].eq(mc_currency)].set_index("Date")
        st.subheader(f"{mc_currency} simulated cash distribution")
        st.line_chart(mc_view[["Cash P05","Cash P50","Cash P95"]])
        st.area_chart(mc_view[["Probability of Deficit %"]])
        st.download_button("EXPORT MONTE CARLO CASH RISK",mc_result["daily_percentiles"].to_csv(index=False).encode(),"ulil_treasury_cashflow_at_risk.csv","text/csv")
        st.download_button("EXPORT PEAK FUNDING GAP SUMMARY",mc_result["summary"].to_csv(index=False).encode(),"ulil_treasury_peak_funding_gap.csv","text/csv")


    st.divider()
    st.subheader("REVERSE STRESS: CASH DEFICIT BREAKPOINT")
    st.caption("Find the minimum additional outflow uplift that first drives each currency below zero, under alternative inflow-realization assumptions. This is a deterministic sensitivity, not a forecast probability.")
    rv1, rv2 = st.columns(2)
    reverse_max = rv1.slider("Maximum outflow uplift searched (%)", 0, 500, 200, 10, key="treasury_reverse_max")
    reverse_iterations = rv2.slider("Bisection precision iterations", 10, 80, 50, 5, key="treasury_reverse_iterations")
    reverse_levels = st.multiselect("Inflow realization scenarios (%)", [100, 90, 75, 50, 25, 0], default=[100, 90, 75, 50], key="treasury_reverse_inflows")
    if st.button("SOLVE CASH DEFICIT BREAKPOINTS", key="treasury_reverse_solve"):
        try:
            reverse = reverse_stress_cash_forecast(balances, events, as_of, horizon, tuple(x / 100 for x in reverse_levels), reverse_max / 100, reverse_iterations)
            st.session_state["treasury_reverse_result"] = reverse
            st.session_state.pop("treasury_reverse_error", None)
        except (ValueError, TypeError, KeyError) as exc:
            st.session_state["treasury_reverse_error"] = str(exc)
            st.session_state.pop("treasury_reverse_result", None)
    if st.session_state.get("treasury_reverse_error"): st.error(st.session_state["treasury_reverse_error"])
    reverse_result = st.session_state.get("treasury_reverse_result")
    if reverse_result is not None:
        st.dataframe(reverse_result, use_container_width=True, hide_index=True)
        st.download_button("EXPORT REVERSE STRESS BREAKPOINTS", reverse_result.to_csv(index=False).encode(), "ulil_treasury_reverse_stress.csv", "text/csv")

    st.caption("Cash events remain forecast independently by currency; consolidation is a reporting translation, not cash pooling, intercompany netting, facility drawdown, settlement-calendar adjustment or payment execution.")

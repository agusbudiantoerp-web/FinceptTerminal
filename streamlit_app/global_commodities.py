from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

COMMODITY_UNIVERSE = {
    "WTI Crude Oil": ("CL=F", "Energy"),
    "Brent Crude Oil": ("BZ=F", "Energy"),
    "Natural Gas": ("NG=F", "Energy"),
    "Heating Oil": ("HO=F", "Energy"),
    "RBOB Gasoline": ("RB=F", "Energy"),
    "Gold": ("GC=F", "Precious Metals"),
    "Silver": ("SI=F", "Precious Metals"),
    "Copper": ("HG=F", "Base Metals"),
    "Platinum": ("PL=F", "Precious Metals"),
    "Palladium": ("PA=F", "Precious Metals"),
    "Corn": ("ZC=F", "Agriculture"),
    "Wheat": ("ZW=F", "Agriculture"),
    "Soybeans": ("ZS=F", "Agriculture"),
    "Coffee": ("KC=F", "Softs"),
    "Sugar": ("SB=F", "Softs"),
    "Cotton": ("CT=F", "Softs"),
    "Cocoa": ("CC=F", "Softs"),
    "Live Cattle": ("LE=F", "Livestock"),
    "Lean Hogs": ("HE=F", "Livestock"),
}


def parse_futures_chain(upload) -> pd.DataFrame:
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Unable to read futures chain CSV: {exc}") from exc
    required = {"Date", "Commodity", "Contract", "Expiry", "Price"}
    if frame.columns.duplicated().any():
        raise ValueError("Futures chain contains duplicate columns.")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if frame["Price"].map(
        lambda value: isinstance(value, (bool, np.bool_))
        or (isinstance(value, str) and value.strip().lower() in {"true", "false"})
    ).any():
        raise ValueError("Futures contract prices must be numeric values, not booleans.")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Expiry"] = pd.to_datetime(frame["Expiry"], errors="coerce")
    frame["Price"] = pd.to_numeric(frame["Price"], errors="coerce")
    for col in ("Commodity", "Contract"):
        frame[col] = frame[col].astype(str).str.strip()
    frame = frame.dropna(subset=["Date", "Expiry", "Price"])
    frame = frame[(frame["Commodity"] != "") & (frame["Contract"] != "") & (frame["Price"] > 0)]
    if frame.empty:
        raise ValueError("No valid futures contracts were found.")
    if (frame["Expiry"] < frame["Date"]).any():
        raise ValueError("Contract expiry cannot precede the observation date.")
    if frame.duplicated(["Date", "Commodity", "Contract"]).any():
        raise ValueError("Futures chain contains duplicate Date/Commodity/Contract observations.")
    if not np.isfinite(frame["Price"].to_numpy(dtype=float)).all():
        raise ValueError("Futures contract prices must be finite.")
    return frame.sort_values(["Commodity", "Date", "Expiry"])


def futures_curve_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Futures observations must be supplied as a DataFrame.")
    required = {"Date", "Commodity", "Contract", "Expiry", "Price"}
    if not required.issubset(frame.columns):
        raise ValueError("Futures observations are missing required contract fields.")
    if frame.empty:
        raise ValueError("No futures observations supplied.")
    latest_date = frame["Date"].max()
    latest = frame[frame["Date"] == latest_date].copy()
    rows = []
    for commodity, group in latest.groupby("Commodity"):
        group = group.sort_values("Expiry")
        if len(group) < 2:
            continue
        front, back = group.iloc[0], group.iloc[-1]
        days = (back["Expiry"] - front["Expiry"]).days
        if days <= 0 or front["Price"] <= 0:
            continue
        spread = float(back["Price"] - front["Price"])
        pct = spread / float(front["Price"]) * 100
        ratio = float(back["Price"]) / float(front["Price"])
        try:
            annualized = float(np.expm1(np.log(ratio) * (365.0 / days)) * 100)
        except (FloatingPointError, OverflowError, ValueError):
            continue
        if not np.isfinite([spread, pct, annualized]).all():
            continue
        rows.append({"Commodity": commodity, "Observation Date": latest_date,
                     "Front Contract": front["Contract"], "Front Expiry": front["Expiry"],
                     "Front Price": float(front["Price"]), "Back Contract": back["Contract"],
                     "Back Expiry": back["Expiry"], "Back Price": float(back["Price"]),
                     "Back-Front Spread": spread, "Spread (%)": pct,
                     "Annualized Curve Slope (%)": annualized,
                     "Structure": "Contango" if spread > 0 else "Backwardation" if spread < 0 else "Flat"})
    if not rows:
        raise ValueError("Each commodity needs at least two different expiry contracts.")
    return pd.DataFrame(rows).sort_values("Annualized Curve Slope (%)", ascending=False)


def calculate_calendar_spread(front_price: float, back_price: float, multiplier: float = 1.0) -> dict:
    values = (front_price, back_price, multiplier)
    if any(isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError("Prices and contract multiplier must be finite positive numbers.")
    try:
        front_price, back_price, multiplier = (float(value) for value in values)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Prices and contract multiplier must be finite positive numbers.")
    if not np.isfinite([front_price, back_price, multiplier]).all() or front_price <= 0 or back_price <= 0 or multiplier <= 0:
        raise ValueError("Prices and contract multiplier must be finite positive numbers.")
    spread = back_price - front_price
    spread_pct = (back_price / front_price - 1) * 100
    spread_value = spread * multiplier
    if not np.isfinite([spread, spread_pct, spread_value]).all():
        raise ValueError("Calendar spread calculation produced a non-finite result.")
    return {"front_price": front_price, "back_price": back_price,
            "spread": spread,
            "spread_pct": spread_pct,
            "spread_value_per_contract": spread_value,
            "structure": "Contango" if back_price > front_price else "Backwardation" if back_price < front_price else "Flat"}


@st.cache_data(ttl=900, show_spinner=False)
def fetch_commodity_history(period: str) -> tuple[pd.DataFrame, dict[str, str]]:
    histories, errors = {}, {}
    for name, (symbol, _sector) in COMMODITY_UNIVERSE.items():
        try:
            data = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=False)
            if data.empty or "Close" not in data:
                raise ValueError("No Yahoo Finance history returned")
            series = pd.to_numeric(data["Close"], errors="coerce").dropna()
            if series.empty:
                raise ValueError("No valid close prices")
            histories[name] = series.rename(name)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return (pd.concat(histories.values(), axis=1).sort_index() if histories else pd.DataFrame()), errors


def global_commodities_page() -> None:
    st.title("GLOBAL COMMODITIES & FUTURES INTELLIGENCE")
    st.caption("Yahoo Finance continuous futures reference history plus user-supplied dated contract chains. Quotes can be delayed, incomplete or unavailable; this is not an exchange feed or execution terminal.")
    tabs = st.tabs(["Global Markets Monitor", "Futures Term Structure", "Calendar Spread Lab", "Data & Methodology"])
    with tabs[0]:
        c1, c2 = st.columns([1, 1])
        with c1:
            period = st.selectbox("History window", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3, key="commodity_period")
        with c2:
            sector = st.selectbox("Commodity group", ["All"] + sorted({v[1] for v in COMMODITY_UNIVERSE.values()}), key="commodity_sector")
        if st.button("REFRESH COMMODITY DATA", key="commodity_refresh"):
            fetch_commodity_history.clear()
        with st.spinner("Loading global futures reference history..."):
            history, errors = fetch_commodity_history(period)
        if not history.empty:
            names = [name for name in history.columns if sector == "All" or COMMODITY_UNIVERSE[name][1] == sector]
            prices = history[names].dropna(how="all")
            if not prices.empty:
                latest = prices.ffill().iloc[-1]
                prior = prices.ffill().iloc[-2] if len(prices) > 1 else latest
                returns = (latest / prior - 1) * 100
                leaders = pd.DataFrame({"Commodity": latest.index, "Last Reference": latest.values, "Daily Change (%)": returns.values})
                leaders = leaders.replace([np.inf, -np.inf], np.nan).dropna()
                st.dataframe(leaders.sort_values("Daily Change (%)", ascending=False), use_container_width=True, hide_index=True)
                normalized = prices / prices.ffill().iloc[0] * 100
                long = normalized.reset_index().melt(id_vars=normalized.index.name or "Date", var_name="Commodity", value_name="Indexed Price")
                date_col = normalized.index.name or "Date"
                long = long.rename(columns={date_col: "Date"})
                fig = px.line(long, x="Date", y="Indexed Price", color="Commodity", title="Commodity performance · starting value = 100", template="plotly_dark")
                fig.update_layout(height=460)
                st.plotly_chart(fig, use_container_width=True)
                st.download_button("EXPORT COMMODITY HISTORY", prices.to_csv().encode(), "ulil_commodity_history.csv", "text/csv")
            st.caption("Continuous futures ticker series are reference proxies. They do not represent a specific deliverable contract or a fully reconstructed total-return futures index.")
        else:
            st.error("No commodity history could be retrieved. Check data-provider availability.")
        if errors:
            with st.expander(f"Unavailable instruments ({len(errors)})"):
                st.json(errors)
    with tabs[1]:
        st.markdown("Upload contract-level observations as CSV: `Date, Commodity, Contract, Expiry, Price`. Include at least two expiries per commodity and one common observation date.")
        upload = st.file_uploader("Dated futures contract chain", type=["csv"], key="commodity_chain")
        if upload:
            try:
                chain = parse_futures_chain(upload)
                metrics = futures_curve_metrics(chain)
                st.dataframe(metrics, use_container_width=True, hide_index=True)
                fig = px.bar(metrics, x="Commodity", y="Annualized Curve Slope (%)", color="Structure", title="Annualized futures curve slope", template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
                st.download_button("EXPORT TERM STRUCTURE", metrics.to_csv(index=False).encode(), "ulil_futures_term_structure.csv", "text/csv")
                chosen = st.selectbox("Commodity curve", sorted(chain["Commodity"].unique()), key="commodity_curve_choice")
                curve = chain[(chain["Commodity"] == chosen) & (chain["Date"] == chain["Date"].max())].sort_values("Expiry")
                st.plotly_chart(px.line(curve, x="Expiry", y="Price", markers=True, title=f"{chosen} futures curve", template="plotly_dark"), use_container_width=True)
            except ValueError as exc:
                st.error(str(exc))
        else:
            st.info("Term structure is not inferred from continuous tickers. Upload an attributed exchange/broker contract-chain file.")
    with tabs[2]:
        c1, c2, c3 = st.columns(3)
        with c1:
            front = st.number_input("Front contract price", min_value=0.000001, value=75.0, key="commodity_front")
        with c2:
            back = st.number_input("Back contract price", min_value=0.000001, value=76.5, key="commodity_back")
        with c3:
            multiplier = st.number_input("Contract multiplier", min_value=0.000001, value=1000.0, key="commodity_multiplier")
        try:
            result = calculate_calendar_spread(front, back, multiplier)
            cols = st.columns(4)
            cols[0].metric("Calendar spread", f'{result["spread"]:+,.4f}')
            cols[1].metric("Spread (%)", f'{result["spread_pct"]:+.3f}%')
            cols[2].metric("Structure", result["structure"])
            cols[3].metric("Spread value / contract", f'{result["spread_value_per_contract"]:,.2f}')
        except ValueError as exc:
            st.error(str(exc))
    with tabs[3]:
        st.markdown("""
**Sources and limitations**
- Outright continuous futures references: Yahoo Finance tickers (examples: CL=F, BZ=F, GC=F, SI=F, HG=F, ZC=F, ZW=F, ZS=F).
- Contract-level futures term structure: user-supplied exchange/broker CSV with dated contracts and expiry.
- Contango/backwardation classification compares the latest back-contract price with the front-contract price.
- Annualized curve slope is a descriptive price-ratio annualization, not a realized roll return forecast.
- No live exchange depth, official settlement verification, options-implied volatility surface, physical basis, freight, storage, convenience yield or order routing.
        """)

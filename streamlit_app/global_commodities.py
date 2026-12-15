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
                     "Annualized Roll Yield Proxy (%)": -annualized,
                     "Monthly Roll Yield Proxy (%)": -annualized * 30.4375 / 365.0,
                     "Curve Carry per Front Unit": float(front["Price"]) - float(back["Price"]),
                     "Structure": "Contango" if spread > 0 else "Backwardation" if spread < 0 else "Flat"})
    if not rows:
        raise ValueError("Each commodity needs at least two different expiry contracts.")
    return pd.DataFrame(rows).sort_values("Annualized Curve Slope (%)", ascending=False)



def summarize_futures_curve_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Track dated front/back curve slope and contango/backwardation transitions."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Futures observations must be supplied as a DataFrame.")
    required = {"Date", "Commodity", "Contract", "Expiry", "Price"}
    if not required.issubset(frame.columns):
        raise ValueError("Futures observations are missing required contract fields.")
    if frame.empty:
        return pd.DataFrame(columns=[
            "Date", "Commodity", "Front Contract", "Back Contract",
            "Front Price", "Back Price", "Spread (%)",
            "Annualized Curve Slope (%)", "Structure",
            "Prior Structure", "Structure Transition",
        ])
    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Expiry"] = pd.to_datetime(data["Expiry"], errors="coerce")
    if data[["Date", "Expiry"]].isna().any().any():
        raise ValueError("Futures dates and expiries must be valid.")
    if data.duplicated(["Date", "Commodity", "Contract"]).any():
        raise ValueError("Futures history contains duplicate Date/Commodity/Contract observations.")
    if data["Price"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Futures prices cannot contain booleans.")
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    if not np.isfinite(data["Price"].to_numpy(dtype=float)).all() or (data["Price"] <= 0).any():
        raise ValueError("Futures prices must be finite and positive.")
    if (data["Expiry"] < data["Date"]).any():
        raise ValueError("Contract expiry cannot precede the observation date.")
    if data["Commodity"].isna().any() or data["Contract"].isna().any():
        raise ValueError("Commodity and contract identifiers are required.")
    rows = []
    for date in sorted(data["Date"].unique()):
        snapshot = data[data["Date"] == date]
        try:
            metrics = futures_curve_metrics(snapshot)
        except ValueError:
            continue
        for row in metrics.to_dict("records"):
            rows.append({
                "Date": date, "Commodity": row["Commodity"],
                "Front Contract": row["Front Contract"],
                "Back Contract": row["Back Contract"],
                "Front Price": row["Front Price"],
                "Back Price": row["Back Price"],
                "Spread (%)": row["Spread (%)"],
                "Annualized Curve Slope (%)": row["Annualized Curve Slope (%)"],
                "Annualized Roll Yield Proxy (%)": row["Annualized Roll Yield Proxy (%)"],
                "Monthly Roll Yield Proxy (%)": row["Monthly Roll Yield Proxy (%)"],
                "Curve Carry per Front Unit": row["Curve Carry per Front Unit"],
                "Structure": row["Structure"],
            })
    columns = [
        "Date", "Commodity", "Front Contract", "Back Contract",
        "Front Price", "Back Price", "Spread (%)",
        "Annualized Curve Slope (%)", "Annualized Roll Yield Proxy (%)",
        "Monthly Roll Yield Proxy (%)", "Curve Carry per Front Unit", "Structure",
        "Prior Structure", "Structure Transition",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    result = pd.DataFrame(rows).sort_values(["Commodity", "Date"]).reset_index(drop=True)
    result["Prior Structure"] = result.groupby("Commodity")["Structure"].shift(1)
    result["Structure Transition"] = (
        result["Prior Structure"].notna()
        & result["Structure"].ne(result["Prior Structure"])
    )
    return result[columns].sort_values(["Date", "Commodity"]).reset_index(drop=True)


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


def summarize_commodity_history(history: pd.DataFrame, annualization: int = 252) -> pd.DataFrame:
    """Summarize historical continuous-futures proxy returns and downside risk."""
    if not isinstance(history, pd.DataFrame):
        raise TypeError("Commodity history must be supplied as a DataFrame.")
    if history.columns.has_duplicates:
        raise ValueError("Commodity history columns must be unique.")
    if isinstance(annualization, (bool, np.bool_)) or not isinstance(annualization, (int, np.integer)) or not 1 <= annualization <= 366:
        raise ValueError("Annualization must be an integer between 1 and 366.")
    if history.empty or history.shape[1] == 0:
        return pd.DataFrame(columns=[
            "Commodity", "Observations", "First Date", "Last Date", "Period Return (%)",
            "Annualized Volatility (%)", "Maximum Drawdown (%)", "Positive Sessions (%)"
        ])
    frame = history.copy()
    try:
        frame.index = pd.to_datetime(frame.index, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Commodity history index must contain valid dates.") from exc
    if frame.index.has_duplicates:
        raise ValueError("Commodity history must not contain duplicate dates.")
    frame = frame.sort_index()
    rows = []
    for name in frame.columns:
        raw = frame[name]
        if raw.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Commodity prices for {name} cannot contain booleans.")
        prices = pd.to_numeric(raw, errors="coerce")
        prices = prices[np.isfinite(prices) & (prices > 0)].dropna()
        if prices.empty:
            continue
        returns = prices.pct_change().dropna()
        period_return = (float(prices.iloc[-1] / prices.iloc[0]) - 1.0) * 100 if len(prices) > 1 else np.nan
        volatility = float(returns.std(ddof=1) * np.sqrt(annualization) * 100) if len(returns) > 1 else np.nan
        drawdown = (prices / prices.cummax() - 1.0) * 100
        rows.append({
            "Commodity": str(name), "Observations": int(len(prices)),
            "First Date": prices.index[0], "Last Date": prices.index[-1],
            "Period Return (%)": period_return,
            "Annualized Volatility (%)": volatility,
            "Maximum Drawdown (%)": float(drawdown.min()),
            "Positive Sessions (%)": float((returns > 0).mean() * 100) if not returns.empty else np.nan,
        })
    return pd.DataFrame(rows).sort_values("Period Return (%)", ascending=False, na_position="last").reset_index(drop=True)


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
                st.subheader("Historical performance & risk diagnostics")
                diagnostics = summarize_commodity_history(prices)
                st.dataframe(diagnostics, use_container_width=True, hide_index=True)
                st.download_button("EXPORT COMMODITY RISK DIAGNOSTICS", diagnostics.to_csv(index=False).encode(), "ulil_commodity_risk_diagnostics.csv", "text/csv")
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
                history_metrics = summarize_futures_curve_history(chain)
                if not history_metrics.empty:
                    st.subheader("Historical curve regime & transitions")
                    history_choice = st.selectbox("Historical curve commodity", sorted(history_metrics["Commodity"].unique()), key="commodity_curve_history_choice")
                    history_view = history_metrics[history_metrics["Commodity"] == history_choice]
                    fig_history = px.line(history_view, x="Date", y="Annualized Curve Slope (%)", color="Structure", markers=True, title=f"{history_choice}: dated annualized curve slope", template="plotly_dark")
                    st.plotly_chart(fig_history, use_container_width=True)
                    st.dataframe(history_view, use_container_width=True, hide_index=True)
                    st.metric("Structure transitions", int(history_view["Structure Transition"].sum()))
                    st.download_button("EXPORT HISTORICAL CURVE REGIMES", history_view.to_csv(index=False).encode(), "ulil_futures_curve_history.csv", "text/csv")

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

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _validate_option_inputs(spot: float, strike: float, dte: float, rate: float, vol: float, kind: str) -> tuple[float, float, float, float, float]:
    try:
        values = tuple(float(x) for x in (spot, strike, dte, rate, vol))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Option inputs must be finite numeric values.") from None
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Option inputs must be finite numeric values.")
    spot, strike, dte, rate, vol = values
    if not 0 < spot <= 1e15 or not 0 < strike <= 1e15:
        raise ValueError("Spot and strike must be positive and no greater than 1e15.")
    if not 0 < dte <= 36500:
        raise ValueError("DTE must be between 0 and 36,500 days.")
    if not -5 <= rate <= 5:
        raise ValueError("Risk-free rate must be between -500% and 500%.")
    if not 0 < vol <= 5:
        raise ValueError("Volatility must be greater than 0 and no more than 500%.")
    if kind not in {"Call", "Put"}:
        raise ValueError("Option type must be Call or Put.")
    return spot, strike, dte, rate, vol


def bs_price(spot: float, strike: float, dte: float, rate: float, vol: float, kind: str) -> float:
    spot, strike, dte, rate, vol = _validate_option_inputs(spot, strike, dte, rate, vol, kind)
    t = dte / 365.0
    root = math.sqrt(t)
    d1 = (math.log(spot) - math.log(strike) + (rate + 0.5 * vol * vol) * t) / (vol * root)
    d2 = d1 - vol * root
    discount = math.exp(-rate * t)
    call = spot * _cdf(d1) - strike * discount * _cdf(d2)
    value = call if kind == "Call" else call - spot + strike * discount
    if not math.isfinite(value) or value < -1e-8:
        raise ValueError("Option model produced a non-finite or invalid price.")
    return max(0.0, value)


def implied_volatility(price: float, spot: float, strike: float, dte: float, rate: float, kind: str) -> float:
    if price <= 0 or dte <= 0 or min(spot, strike) <= 0:
        return float("nan")
    intrinsic = max(spot - strike, 0.0) if kind == "Call" else max(strike - spot, 0.0)
    if price < intrinsic - 1e-8:
        return float("nan")
    low, high = 1e-4, 5.0
    try:
        if bs_price(spot, strike, dte, rate, high, kind) < price:
            return float("nan")
        for _ in range(100):
            mid = (low + high) / 2
            value = bs_price(spot, strike, dte, rate, mid, kind)
            if value > price:
                high = mid
            else:
                low = mid
        return (low + high) / 2
    except (ValueError, OverflowError, ZeroDivisionError):
        return float("nan")


def bs_greeks(spot: float, strike: float, dte: float, rate: float, vol: float, kind: str) -> dict:
    spot, strike, dte, rate, vol = _validate_option_inputs(spot, strike, dte, rate, vol, kind)
    t = dte / 365.0
    root = math.sqrt(t)
    d1 = (math.log(spot) - math.log(strike) + (rate + 0.5 * vol * vol) * t) / (vol * root)
    d2 = d1 - vol * root
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    delta = _cdf(d1) if kind == "Call" else _cdf(d1) - 1
    gamma = pdf / (spot * vol * root)
    vega = spot * pdf * root / 100
    discount = math.exp(-rate * t)
    if kind == "Call":
        theta = -(spot * pdf * vol / (2 * root) + rate * strike * discount * _cdf(d2)) / 365
        rho = strike * t * discount * _cdf(d2) / 100
    else:
        theta = -(spot * pdf * vol / (2 * root) - rate * strike * discount * _cdf(-d2)) / 365
        rho = -strike * t * discount * _cdf(-d2) / 100
    result = {"Delta": delta, "Gamma": gamma, "Vega / 1 vol pt": vega, "Theta / day": theta, "Rho / 1%": rho}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Option Greeks produced non-finite values.")
    return result


def parse_derivatives_chain(upload, spot: float, rate: float = 0.04) -> pd.DataFrame:
    try:
        spot, _, _, rate, _ = _validate_option_inputs(spot, 1.0, 1.0, rate, 0.2, "Call")
    except ValueError as exc:
        raise ValueError(f"Invalid underlying or rate input: {exc}") from exc
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        raise ValueError(f"Unable to read chain CSV: {exc}") from exc
    required = {"Expiry", "DTE", "OptionType", "Strike"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    frame["Expiry"] = pd.to_datetime(frame["Expiry"], errors="coerce")
    for col in ("DTE", "Strike"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "IV" not in frame:
        frame["IV"] = np.nan
    frame["IV"] = pd.to_numeric(frame["IV"], errors="coerce")
    for col in ("Bid", "Ask", "OpenInterest", "Volume"):
        if col not in frame:
            frame[col] = 0 if col in ("OpenInterest", "Volume") else np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in ("Bid", "Ask", "OpenInterest", "Volume"):
        invalid = frame[col].notna() & ~np.isfinite(frame[col].astype(float))
        if invalid.any():
            raise ValueError(f"{col} contains non-finite values.")
    for col in ("OpenInterest", "Volume"):
        if (frame[col].dropna() < 0).any():
            raise ValueError(f"{col} cannot contain negative values.")
    for col in ("Bid", "Ask"):
        if (frame[col].dropna() < 0).any():
            raise ValueError(f"{col} cannot contain negative quotes.")
    frame["OptionType"] = frame["OptionType"].astype(str).str.strip().str.title()
    frame = frame.dropna(subset=["Expiry", "DTE", "Strike"])
    frame = frame[frame["OptionType"].isin(["Call", "Put"]) & (frame["DTE"] > 0) & (frame["Strike"] > 0)]
    frame = frame[(frame["IV"].isna()) | ((frame["IV"] > 0) & (frame["IV"] <= 500))]
    frame["Mid"] = np.where(frame["Bid"].notna() & frame["Ask"].notna() & (frame["Ask"] >= frame["Bid"]),
                            (frame["Bid"] / 2 + frame["Ask"] / 2), np.nan)
    for idx, row in frame[frame["IV"].isna() & frame["Mid"].notna()].iterrows():
        iv = implied_volatility(float(row["Mid"]), spot, float(row["Strike"]), float(row["DTE"]), rate, row["OptionType"])
        frame.loc[idx, "IV"] = iv * 100 if np.isfinite(iv) else np.nan
    frame["IV"] = frame["IV"] / 100.0
    frame = frame.dropna(subset=["IV"])
    frame = frame[(frame["IV"] > 0) & (frame["IV"] <= 5)]
    if frame.empty:
        raise ValueError("No valid option rows. Provide IV in percent (e.g. 25) or valid bid/ask mids.")
    frame["Moneyness"] = frame["Strike"] / spot
    if not np.isfinite(frame["Moneyness"].to_numpy(dtype=float)).all():
        raise ValueError("Option-chain moneyness calculation produced non-finite values.")
    return frame.sort_values(["Expiry", "Strike", "OptionType"])


def add_quote_quality_diagnostics(frame: pd.DataFrame, max_spread_pct: float = 20.0) -> pd.DataFrame:
    """Classify option quotes using bid/ask integrity and relative spread.

    This is a data-quality/liquidity proxy only; it is not an execution guarantee.
    """
    try:
        threshold = float(max_spread_pct)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Maximum spread threshold must be finite and between 0 and 500 percent.") from None
    if not math.isfinite(threshold) or not 0 < threshold <= 500:
        raise ValueError("Maximum spread threshold must be finite and between 0 and 500 percent.")
    result = frame.copy()
    for column in ("Bid", "Ask"):
        if column not in result:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce")
        finite = result[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(finite).all() or (finite < 0).any():
            raise ValueError(f"{column} must contain only finite, non-negative quotes.")
    bid, ask = result["Bid"], result["Ask"]
    has_both = bid.notna() & ask.notna()
    crossed = has_both & (ask < bid)
    locked = has_both & (ask == bid)
    positive_mid = has_both & (ask > bid) & (((bid + ask) / 2) > 0)
    result["Quote Spread %"] = np.where(
        positive_mid, (ask - bid) / ((ask + bid) / 2) * 100, np.nan
    )
    quality = pd.Series("MISSING", index=result.index, dtype="object")
    quality.loc[crossed] = "CROSSED"
    quality.loc[locked] = "LOCKED"
    zero_bid = has_both & (bid == 0) & (ask > 0)
    quality.loc[zero_bid & ~crossed] = "ZERO_BID"
    wide = positive_mid & ~zero_bid & (result["Quote Spread %"] > threshold)
    quality.loc[wide] = "WIDE"
    tight = positive_mid & (result["Quote Spread %"] <= threshold) & (bid > 0)
    quality.loc[tight] = "TIGHT"
    result["Quote Quality"] = quality
    result["Quote Usable for Mid Analysis"] = quality.isin(["TIGHT", "LOCKED"])
    result["Quote Spread Threshold (%)"] = threshold
    return result


def enrich_chain(frame: pd.DataFrame, spot: float, rate: float) -> pd.DataFrame:
    rows = []
    for _, row in frame.iterrows():
        vol = float(row["IV"])
        greeks = bs_greeks(spot, float(row["Strike"]), float(row["DTE"]), rate, vol, row["OptionType"])
        theoretical = bs_price(spot, float(row["Strike"]), float(row["DTE"]), rate, vol, row["OptionType"])
        rows.append({**row.to_dict(), "IV (%)": vol * 100, "Theoretical": theoretical,
                     "Model-Mid": theoretical - row["Mid"] if pd.notna(row["Mid"]) else np.nan, **greeks})
    return add_quote_quality_diagnostics(pd.DataFrame(rows))


def summarize_surface(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    surface = frame.groupby(["DTE", "Strike"], as_index=False)["IV (%)"].mean()
    term_rows = []
    for expiry, group in frame.groupby("Expiry"):
        atm_row = group.iloc[(group["Moneyness"] - 1).abs().argmin()]
        term_rows.append({"Expiry": expiry, "DTE": float(group["DTE"].median()),
                          "Mean IV (%)": float(group["IV (%)"].mean()),
                          "ATM IV (%)": float(atm_row["IV (%)"])})
    return surface, pd.DataFrame(term_rows).sort_values("DTE")


def build_option_strategy_payoff(
    legs: pd.DataFrame,
    spot: float,
    price_range_pct: float = 30.0,
    points: int = 241,
    contract_multiplier: float = 100.0,
) -> tuple[pd.DataFrame, dict]:
    """Build expiry P&L for a bounded multi-leg long/short option strategy.

    Premium is per underlying unit; results are multiplied by quantity and
    contract multiplier. Max profit/loss are explicitly range-bounded.
    """
    try:
        spot = float(spot)
        width = float(price_range_pct)
        multiplier = float(contract_multiplier)
        count = int(points)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Spot, range, multiplier and points must be valid numeric values.") from None
    if not math.isfinite(spot) or not 0 < spot <= 1e15:
        raise ValueError("Spot must be finite, positive and no greater than 1e15.")
    if not math.isfinite(width) or not 1 <= width <= 500:
        raise ValueError("Price range must be between 1% and 500%.")
    if not math.isfinite(multiplier) or not 0 < multiplier <= 1e6:
        raise ValueError("Contract multiplier must be finite and between 0 and 1,000,000.")
    if count < 21 or count > 1001:
        raise ValueError("Payoff curve must contain between 21 and 1,001 points.")
    required = {"OptionType", "Side", "Strike", "Quantity", "Premium"}
    if not isinstance(legs, pd.DataFrame) or not required.issubset(legs.columns):
        raise ValueError("Strategy legs require OptionType, Side, Strike, Quantity and Premium columns.")
    frame = legs.loc[:, list(required)].copy()
    frame["OptionType"] = frame["OptionType"].astype(str).str.strip().str.title()
    frame["Side"] = frame["Side"].astype(str).str.strip().str.title()
    if frame.empty:
        raise ValueError("Add at least one valid option leg.")
    if not frame["OptionType"].isin(["Call", "Put"]).all():
        raise ValueError("OptionType must be Call or Put.")
    if not frame["Side"].isin(["Long", "Short"]).all():
        raise ValueError("Side must be Long or Short.")
    for column in ("Strike", "Quantity", "Premium"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must contain only finite numeric values.")
    if (frame["Strike"] <= 0).any() or (frame["Strike"] > 1e15).any():
        raise ValueError("Strike must be positive and no greater than 1e15.")
    if (frame["Quantity"] <= 0).any() or (frame["Quantity"] > 1e6).any():
        raise ValueError("Quantity must be positive and no greater than 1,000,000.")
    if (frame["Premium"] < 0).any() or (frame["Premium"] > 1e15).any():
        raise ValueError("Premium must be non-negative and no greater than 1e15.")

    prices = np.linspace(spot * (1 - width / 100), spot * (1 + width / 100), count)
    pnl = np.zeros(count, dtype=float)
    net_premium = 0.0
    for row in frame.itertuples(index=False):
        sign = 1.0 if row.Side == "Long" else -1.0
        intrinsic = np.maximum(prices - row.Strike, 0.0) if row.OptionType == "Call" else np.maximum(row.Strike - prices, 0.0)
        scale = float(row.Quantity) * multiplier
        pnl += sign * (intrinsic - float(row.Premium)) * scale
        net_premium -= sign * float(row.Premium) * scale
    if not np.isfinite(pnl).all() or not math.isfinite(net_premium):
        raise ValueError("Strategy payoff overflowed; reduce quantities, premiums or contract multiplier.")

    breakevens = []
    for i in range(len(prices) - 1):
        left, right = float(pnl[i]), float(pnl[i + 1])
        if left == 0:
            breakevens.append(float(prices[i]))
        elif left * right < 0:
            breakevens.append(float(prices[i] - left * (prices[i + 1] - prices[i]) / (right - left)))
    if pnl[-1] == 0:
        breakevens.append(float(prices[-1]))
    breakevens = sorted({round(value, 10) for value in breakevens})
    curve = pd.DataFrame({"Underlying at Expiry": prices, "Strategy P&L": pnl})
    summary = {
        "net_premium_cashflow": float(net_premium),
        "max_profit_in_range": float(np.max(pnl)),
        "max_loss_in_range": float(np.min(pnl)),
        "best_price_in_range": float(prices[int(np.argmax(pnl))]),
        "worst_price_in_range": float(prices[int(np.argmin(pnl))]),
        "breakevens_in_range": breakevens,
        "legs": int(len(frame)),
        "range_low": float(prices[0]),
        "range_high": float(prices[-1]),
        "contract_multiplier": multiplier,
    }
    return curve, summary

def _option_strategy_payoff_panel(spot: float):
with tabs[4]:
    st.markdown("Build a multi-leg option strategy and inspect expiry P&L. Premiums are entered per underlying unit; all results include the contract multiplier.")
    default_legs = pd.DataFrame([
        {"OptionType": "Call", "Side": "Long", "Strike": float(spot), "Quantity": 1.0, "Premium": 5.0},
        {"OptionType": "Put", "Side": "Long", "Strike": float(spot), "Quantity": 1.0, "Premium": 5.0},
    ])
    legs = st.data_editor(
        default_legs, num_rows="dynamic", use_container_width=True, hide_index=True,
        column_config={
            "OptionType": st.column_config.SelectboxColumn("OptionType", options=["Call", "Put"], required=True),
            "Side": st.column_config.SelectboxColumn("Side", options=["Long", "Short"], required=True),
            "Strike": st.column_config.NumberColumn("Strike", min_value=0.000001, format="%.4f"),
            "Quantity": st.column_config.NumberColumn("Quantity", min_value=0.000001, format="%.4f"),
            "Premium": st.column_config.NumberColumn("Premium / unit", min_value=0.0, format="%.4f"),
        },
        key="derivatives_strategy_legs",
    )
    payoff_cols = st.columns(3)
    with payoff_cols[0]:
        contract_multiplier = st.number_input("Contract multiplier", min_value=1.0, max_value=1000000.0, value=100.0, step=1.0, key="deriv_contract_multiplier")
    with payoff_cols[1]:
        price_range_pct = st.slider("Underlying price range (± %)", 5, 100, 30, key="deriv_payoff_range")
    with payoff_cols[2]:
        payoff_points = st.select_slider("Curve resolution", options=[51, 101, 241, 501, 1001], value=241, key="deriv_payoff_points")
    try:
        payoff_curve, payoff_summary = build_option_strategy_payoff(
            legs, float(spot), float(price_range_pct), int(payoff_points), float(contract_multiplier)
        )
        metrics = st.columns(4)
        metrics[0].metric("NET PREMIUM CASHFLOW", f"{payoff_summary['net_premium_cashflow']:,.2f}", help="Positive = net credit; negative = net debit.")
        metrics[1].metric("MAX PROFIT IN RANGE", f"{payoff_summary['max_profit_in_range']:,.2f}")
        metrics[2].metric("MAX LOSS IN RANGE", f"{payoff_summary['max_loss_in_range']:,.2f}")
        metrics[3].metric("BREAKEVENS IN RANGE", str(len(payoff_summary["breakevens_in_range"])))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=payoff_curve["Underlying at Expiry"], y=payoff_curve["Strategy P&L"], mode="lines", name="Expiry P&L"))
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.add_vline(x=float(spot), line_dash="dot", line_color="gray", annotation_text="Current spot")
        fig.update_layout(template="plotly_dark", title="Option Strategy Expiry Payoff", xaxis_title="Underlying at expiry", yaxis_title="P&L", height=480)
        st.plotly_chart(fig, use_container_width=True)
        st.write("**Breakeven prices in modeled range:** " + (", ".join(f"{value:,.4f}" for value in payoff_summary["breakevens_in_range"]) if payoff_summary["breakevens_in_range"] else "None detected"))
        st.caption(f"Modeled underlying range: {payoff_summary['range_low']:,.4f} to {payoff_summary['range_high']:,.4f}. Max profit/loss are bounded to this range and are not theoretical global limits.")
        st.dataframe(payoff_curve, use_container_width=True, hide_index=True)
        st.download_button("EXPORT STRATEGY PAYOFF", payoff_curve.to_csv(index=False).encode(), "ulil_option_strategy_payoff.csv", "text/csv")
    except (ValueError, TypeError, OverflowError) as exc:
        st.error(str(exc))


def derivatives_intelligence_page():
    st.title("GLOBAL DERIVATIVES & VOLATILITY INTELLIGENCE")
    st.caption("Option-chain analytics from user-supplied data: implied volatility, volatility surface, term structure, skew, Greeks, open interest and call/put parity checks. Not a live exchange feed.")
    c1, c2 = st.columns(2)
    with c1:
        spot = st.number_input("Underlying spot", min_value=0.0001, value=100.0, key="deriv_spot")
    with c2:
        rate_pct = st.number_input("Risk-free rate (%)", value=4.0, step=0.25, key="deriv_rate")
    uploaded = st.file_uploader("Upload option-chain CSV", type=["csv"], key="derivatives_chain_upload")
    st.markdown("**Required columns:** Expiry, DTE, OptionType, Strike. Optional: IV, Bid, Ask, OpenInterest, Volume. OptionType must be Call or Put. IV is entered in percent (25 = 25%); when IV is blank, valid bid/ask mids are used to solve model IV.")
    if uploaded is None:
        st.info("Upload a verified option chain for market Greeks and volatility analytics. The strategy payoff builder below works independently and does not require an uploaded chain.")
        st.subheader("OPTION STRATEGY PAYOFF BUILDER")
        _option_strategy_payoff_panel(float(spot))
        return
    max_spread_pct = st.slider(
        "Maximum relative spread for TIGHT quote classification (%)",
        min_value=1.0, max_value=100.0, value=20.0, step=1.0,
        key="derivatives_max_quote_spread",
    )
    try:
        raw = parse_derivatives_chain(uploaded, float(spot), float(rate_pct) / 100)
        frame = enrich_chain(raw, float(spot), float(rate_pct) / 100)
        frame = add_quote_quality_diagnostics(frame, max_spread_pct=max_spread_pct)
    except (ValueError, TypeError, OverflowError) as exc:
        st.error(str(exc))
        return
    tabs = st.tabs(["Chain & Greeks", "Volatility Surface", "Term Structure & Skew", "Open Interest & Parity", "Strategy Payoff"])
    with tabs[0]:
        cols = st.columns(5)
        cols[0].metric("OPTION ROWS", f"{len(frame):,}")
        cols[1].metric("EXPIRIES", f"{frame['Expiry'].nunique():,}")
        cols[2].metric("MEAN IV", f"{frame['IV (%)'].mean():.2f}%")
        cols[3].metric("TOTAL OPEN INTEREST", f"{frame['OpenInterest'].sum():,.0f}")
        cols[4].metric("TOTAL VOLUME", f"{frame['Volume'].sum():,.0f}")
        quality_counts = frame["Quote Quality"].value_counts()
        st.caption("Quote quality is a bid/ask data-integrity and spread proxy, not a promise of fillability or executable liquidity.")
        qcols = st.columns(6)
        for col, label in zip(qcols, ["TIGHT", "WIDE", "LOCKED", "ZERO_BID", "CROSSED", "MISSING"]):
            col.metric(f"{label} QUOTES", f"{int(quality_counts.get(label, 0)):,}")
        quality_filter = st.multiselect(
            "Quote-quality filter",
            ["TIGHT", "WIDE", "LOCKED", "ZERO_BID", "CROSSED", "MISSING"],
            default=["TIGHT", "WIDE", "LOCKED", "ZERO_BID", "CROSSED", "MISSING"],
            key="derivatives_quote_quality_filter",
        )
        quote_view = frame[frame["Quote Quality"].isin(quality_filter)]
        st.dataframe(quote_view, use_container_width=True, hide_index=True)
        st.download_button("EXPORT ENRICHED OPTION CHAIN", frame.to_csv(index=False).encode(), "ulil_derivatives_chain_greeks.csv", "text/csv")
    with tabs[1]:
        surface, _term = summarize_surface(frame)
        if surface["DTE"].nunique() >= 2 and surface["Strike"].nunique() >= 2:
            piv = surface.pivot(index="DTE", columns="Strike", values="IV (%)").sort_index()
            fig = go.Figure(data=[go.Surface(x=piv.columns.to_numpy(), y=piv.index.to_numpy(), z=piv.to_numpy(), colorbar={"title": "IV %"})])
            fig.update_layout(template="plotly_dark", title="Implied Volatility Surface", scene={"xaxis_title": "Strike", "yaxis_title": "Days to expiry", "zaxis_title": "IV (%)"}, height=560)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("At least two expiries and two strikes are needed for a 3D surface.")
        st.dataframe(surface, use_container_width=True, hide_index=True)
    with tabs[2]:
        _surface, term = summarize_surface(frame)
        st.plotly_chart(px.line(term, x="DTE", y="Mean IV (%)", markers=True, title="Implied Volatility Term Structure", template="plotly_dark"), use_container_width=True)
        selected_expiry = st.selectbox("Expiry for volatility skew", sorted(frame["Expiry"].dt.strftime("%Y-%m-%d").unique()), key="deriv_skew_expiry")
        expiry_frame = frame[frame["Expiry"].dt.strftime("%Y-%m-%d") == selected_expiry]
        skew = expiry_frame.pivot_table(index="Strike", columns="OptionType", values="IV (%)", aggfunc="mean").reset_index()
        if "Call" in skew and "Put" in skew:
            skew["Put-Call IV Spread (pp)"] = skew["Put"] - skew["Call"]
        st.plotly_chart(px.line(expiry_frame, x="Moneyness", y="IV (%)", color="OptionType", markers=True, title="Volatility Skew by Moneyness", template="plotly_dark"), use_container_width=True)
        st.dataframe(skew, use_container_width=True, hide_index=True)
    with tabs[3]:
        oi = frame.groupby(["Strike", "OptionType"], as_index=False).agg(OpenInterest=("OpenInterest", "sum"), Volume=("Volume", "sum"))
        st.plotly_chart(px.bar(oi, x="Strike", y="OpenInterest", color="OptionType", barmode="group", title="Open Interest by Strike", template="plotly_dark"), use_container_width=True)
        st.dataframe(oi, use_container_width=True, hide_index=True)
        parity = frame.pivot_table(index=["Expiry", "DTE", "Strike"], columns="OptionType", values="Mid", aggfunc="mean").reset_index()
        if "Call" in parity and "Put" in parity:
            parity["Synthetic Forward (C-P+K*df)"] = parity["Call"] - parity["Put"] + parity["Strike"] * np.exp(-float(rate_pct) / 100 * parity["DTE"] / 365)
            parity["Put-Call Mid Spread"] = parity["Call"] - parity["Put"]
            st.caption("Put-call parity proxy assumes European options, matching strikes/expiry, continuous compounding and no dividends. Compare only synchronized, liquid bid/ask mid quotes.")
            st.dataframe(parity, use_container_width=True, hide_index=True)
        else:
            st.info("Matching call and put quotes by expiry and strike are required for parity diagnostics.")
        st.download_button("EXPORT OI SUMMARY", oi.to_csv(index=False).encode(), "ulil_derivatives_open_interest.csv", "text/csv")

    with tabs[4]:
        _option_strategy_payoff_panel(float(spot))
    st.caption("Black–Scholes European model with zero dividend yield. Greeks are theoretical and based on supplied or mid-implied IV. American exercise, dividends, borrow, settlement, stale quotes, bid/ask liquidity, contract multipliers and market microstructure can materially change results. No execution or broker connectivity.")

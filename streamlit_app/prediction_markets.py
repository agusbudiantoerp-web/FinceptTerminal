from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

GAMMA = "https://gamma-api.polymarket.com"


def summarize_probability_quality(outcome_prices) -> dict:
    """Describe outcome-price distribution without treating it as a calibrated forecast."""
    if isinstance(outcome_prices, str):
        try:
            outcome_prices = json.loads(outcome_prices)
        except (TypeError, ValueError):
            raise ValueError("Outcome prices must be a numeric list or JSON list.")
    if not isinstance(outcome_prices, (list, tuple)):
        raise TypeError("Outcome prices must be a list or tuple.")
    values = []
    for value in outcome_prices:
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            raise ValueError("Outcome probabilities cannot be booleans.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError("Outcome probabilities must be numeric.")
        if not pd.notna(number) or number < 0 or number > 1:
            raise ValueError("Outcome probabilities must be finite and between zero and one.")
        values.append(number)
    if len(values) < 2:
        return {"Outcome count": len(values), "Probability sum (%)": None,
                "Probability entropy (bits)": None, "Probability HHI": None,
                "Probability spread (pp)": None, "Probability quality": "Insufficient outcomes"}
    total = sum(values)
    if total <= 0:
        return {"Outcome count": len(values), "Probability sum (%)": 0.0,
                "Probability entropy (bits)": None, "Probability HHI": None,
                "Probability spread (pp)": max(values) * 100,
                "Probability quality": "Zero probability mass"}
    import math
    normalized = [value / total for value in values]
    entropy = -sum(p * math.log2(p) for p in normalized if p > 0)
    hhi = sum(p * p for p in normalized)
    return {"Outcome count": len(values), "Probability sum (%)": total * 100,
            "Probability entropy (bits)": entropy, "Probability HHI": hhi,
            "Probability spread (pp)": (max(values) - min(values)) * 100,
            "Probability quality": "Complete" if len(values) == len(outcome_prices) else "Partial"}


@st.cache_data(ttl=120, show_spinner=False)
def load_polymarket_markets(limit: int = 100) -> pd.DataFrame:
    response = requests.get(
        f"{GAMMA}/markets",
        params={"active": "true", "closed": "false", "limit": limit,
                "order": "volume24hr", "ascending": "false"},
        timeout=25,
        headers={"User-Agent": "UlilFinancialTerminal/1.0"},
    )
    response.raise_for_status()
    payload = response.json()
    rows = []
    for item in payload if isinstance(payload, list) else []:
        outcomes = item.get("outcomes", [])
        prices = item.get("outcomePrices", [])
        try:
            outcomes = json.loads(outcomes) if isinstance(outcomes, str) else outcomes
            prices = json.loads(prices) if isinstance(prices, str) else prices
        except (TypeError, ValueError):
            outcomes, prices = [], []
        probabilities = []
        for value in prices if isinstance(prices, list) else []:
            try:
                probabilities.append(float(value) * 100)
            except (TypeError, ValueError):
                probabilities.append(None)
        volume = item.get("volume24hr") or item.get("volume") or 0
        try:
            volume = float(volume)
        except (TypeError, ValueError):
            volume = 0.0
        try:
            liquidity = float(item.get("liquidityNum") or 0)
        except (TypeError, ValueError):
            liquidity = 0.0
        rows.append({
            "Market": item.get("question") or item.get("title") or "Untitled market",
            "Category": item.get("category") or "Unclassified",
            "Outcomes": " | ".join(str(x) for x in outcomes) if isinstance(outcomes, list) else "",
            "Outcome probabilities (%)": " | ".join(f"{x:.1f}" if x is not None else "—" for x in probabilities),
            **summarize_probability_quality(prices if isinstance(prices, list) else []),
            "24h volume (USD)": volume,
            "Liquidity (USD)": liquidity,
            "End date": item.get("endDate") or "",
            "Market URL": item.get("slug") and f"https://polymarket.com/event/{item.get('slug')}" or "",
            "Active": bool(item.get("active")),
        })
    return pd.DataFrame(rows)


def prediction_markets_page() -> None:
    st.title("PREDICTION MARKETS INTELLIGENCE")
    st.caption("Read-only public Polymarket market snapshots. Probabilities are market-implied prices, not objective forecasts or verified event outcomes.")
    a, b = st.columns([1, 3])
    with a:
        limit = st.selectbox("Markets to retrieve", [50, 100, 200, 500], index=1)
    with b:
        query = st.text_input("Filter markets by question or category", "")
    if st.button("REFRESH PUBLIC MARKETS", type="primary"):
        load_polymarket_markets.clear()
    try:
        frame = load_polymarket_markets(int(limit))
    except Exception as exc:
        st.error(f"Polymarket public API unavailable: {type(exc).__name__}: {exc}")
        st.info("No market data is fabricated when the provider is unavailable.")
        return
    if frame.empty:
        st.warning("The provider returned no active markets.")
        return
    view = frame
    if query.strip():
        mask = frame["Market"].str.contains(query, case=False, na=False) | frame["Category"].str.contains(query, case=False, na=False)
        view = frame[mask]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("ACTIVE MARKETS RETURNED", len(frame))
    with c2:
        st.metric("FILTERED MARKETS", len(view))
    with c3:
        st.metric("24H VOLUME (USD)", f"USD {frame['24h volume (USD)'].sum():,.0f}")
    st.dataframe(view, use_container_width=True, hide_index=True,
                 column_config={
                     "24h volume (USD)": st.column_config.NumberColumn(format="USD %.0f"),
                     "Liquidity (USD)": st.column_config.NumberColumn(format="USD %.0f"),
                     "Market URL": st.column_config.LinkColumn("Open market"),
                 })
    if not view.empty:
        selected = st.selectbox("Inspect market", view["Market"].tolist())
        item = view[view["Market"] == selected].iloc[0]
        st.subheader(selected)
        st.write(f"**Category:** {item['Category']} · **24h volume:** USD {item['24h volume (USD)']:,.0f}")
        st.write(f"**Outcomes:** {item['Outcomes'] or 'Not supplied'}")
        st.write(f"**Market-implied probabilities:** {item['Outcome probabilities (%)'] or 'Not supplied'}")
        st.write("**Distribution diagnostics:** " + str(item["Probability quality"]))
        q1, q2, q3 = st.columns(3)
        with q1:
            st.metric("Probability sum", "—" if pd.isna(item["Probability sum (%)"]) else f"{item['Probability sum (%)']:.1f}%")
        with q2:
            st.metric("Entropy (bits)", "—" if pd.isna(item["Probability entropy (bits)"]) else f"{item['Probability entropy (bits)']:.3f}")
        with q3:
            st.metric("Outcome HHI", "—" if pd.isna(item["Probability HHI"]) else f"{item['Probability HHI']:.3f}")
        if item["Market URL"]:
            st.markdown(f"[Open original Polymarket market]({item['Market URL']})")
    if not view.empty:
        chart = view.nlargest(15, "24h volume (USD)")
        fig = px.bar(chart, x="24h volume (USD)", y="Market", orientation="h",
                     title="Highest 24-hour volume among filtered markets")
        fig.update_layout(template="plotly_dark", height=max(420, len(chart)*28), yaxis={"categoryorder":"total ascending"})
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("EXPORT MARKET SNAPSHOT CSV", view.to_csv(index=False).encode("utf-8"),
                       "polymarket_snapshot.csv", "text/csv")
    st.caption("Provider: Polymarket Gamma public API · Retrieved " +
               datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") +
               ". Read-only; no wallet connection, order placement, or exchange execution is enabled.")

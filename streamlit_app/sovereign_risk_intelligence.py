from __future__ import annotations

import numpy as np
import requests
import pandas as pd
import plotly.express as px
import streamlit as st


COUNTRIES = {
    "Indonesia": "IDN", "United States": "USA", "China": "CHN",
    "Australia": "AUS", "India": "IND", "Japan": "JPN",
    "Singapore": "SGP", "Malaysia": "MYS", "Thailand": "THA",
    "Vietnam": "VNM", "Philippines": "PHL", "Brazil": "BRA",
    "United Kingdom": "GBR", "Germany": "DEU", "South Africa": "ZAF",
}
INDICATORS = {
    "GDP growth (%)": ("NY.GDP.MKTP.KD.ZG", "Growth"),
    "Inflation (%)": ("FP.CPI.TOTL.ZG", "Inflation"),
    "Unemployment (%)": ("SL.UEM.TOTL.ZS", "Labour"),
    "Current account (% GDP)": ("BN.CAB.XOKA.GD.ZS", "External"),
    "External debt (% GNI)": ("DT.DOD.DECT.GN.ZS", "External"),
    "Reserves (months of imports)": ("FI.RES.TOTL.MO", "Liquidity"),
    "Government debt (% GDP)": ("GC.DOD.TOTL.GD.ZS", "Fiscal"),
    "GDP per capita (current US$)": ("NY.GDP.PCAP.CD", "Development"),
}


@st.cache_data(ttl=86400, show_spinner=False)
def _world_bank_series(country: str, indicator: str) -> pd.DataFrame:
    url = f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
    try:
        response = requests.get(url, params={"format": "json", "per_page": 100, "date": "2008:2026"}, timeout=25)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
            return pd.DataFrame(columns=["Year", "Value"])
        rows = [{"Year": int(row["date"]), "Value": float(row["value"])}
                for row in payload[1] if row.get("value") is not None]
        return pd.DataFrame(rows).sort_values("Year") if rows else pd.DataFrame(columns=["Year", "Value"])
    except (requests.RequestException, ValueError, TypeError, KeyError):
        return pd.DataFrame(columns=["Year", "Value"])


def _country_snapshot(country_code: str) -> dict:
    snapshot = {}
    for label, (indicator, _) in INDICATORS.items():
        series = _world_bank_series(country_code, indicator)
        if series.empty:
            snapshot[label] = {"Value": None, "Year": None}
        else:
            latest = series.iloc[-1]
            snapshot[label] = {"Value": float(latest["Value"]), "Year": int(latest["Year"])}
    return snapshot


def _risk_screen(snapshot: dict) -> tuple[float | None, str, list[str]]:
    """Transparent screening heuristic; not an agency rating or probability of default."""
    values = {key: item["Value"] for key, item in snapshot.items()}
    components, notes = [], []
    inflation = values.get("Inflation (%)")
    current_account = values.get("Current account (% GDP)")
    reserves = values.get("Reserves (months of imports)")
    debt = values.get("Government debt (% GDP)")
    growth = values.get("GDP growth (%)")
    if inflation is not None:
        components.append(min(100, max(0, (inflation - 2) * 5)))
        notes.append(f"Inflation: {inflation:.1f}%")
    if current_account is not None:
        components.append(min(100, max(0, (2 - current_account) * 10)))
        notes.append(f"Current account: {current_account:.1f}% GDP")
    if reserves is not None:
        components.append(min(100, max(0, (6 - reserves) * 12)))
        notes.append(f"Import cover: {reserves:.1f} months")
    if debt is not None:
        components.append(min(100, max(0, (debt - 40) * 1.2)))
        notes.append(f"Government debt: {debt:.1f}% GDP")
    if growth is not None:
        components.append(min(100, max(0, (3 - growth) * 8)))
        notes.append(f"GDP growth: {growth:.1f}%")
    if not components:
        return None, "Insufficient data", notes
    score = sum(components) / len(components)
    label = "Lower screening risk" if score < 25 else "Moderate screening risk" if score < 50 else "Elevated screening risk"
    return score, label, notes


def build_sovereign_macro_diagnostics(history: pd.DataFrame) -> pd.DataFrame:
    """Build gap-aware annual macro momentum and volatility diagnostics.

    Year-over-year changes are only calculated for adjacent calendar years.
    Three-year changes require an exact t-3 observation; no interpolation,
    forward-fill, or fabricated annual observations are used.
    """
    required = {"Year", "Value"}
    if not isinstance(history, pd.DataFrame):
        raise TypeError("history must be a pandas DataFrame.")
    if history.columns.has_duplicates:
        raise ValueError("History columns must be unique.")
    missing = required - set(history.columns)
    if missing:
        raise ValueError("History missing: " + ", ".join(sorted(missing)))
    if history.empty:
        raise ValueError("History cannot be empty.")
    frame = history[["Year", "Value"]].copy()
    if frame["Year"].isna().any() or frame["Value"].map(lambda value: isinstance(value, (bool,))).any():
        raise ValueError("Year must be present and Value cannot be boolean.")
    years = pd.to_numeric(frame["Year"], errors="coerce")
    values = pd.to_numeric(frame["Value"], errors="coerce")
    if years.isna().any() or values.isna().any():
        raise ValueError("Year and Value must be numeric and non-missing.")
    if not years.map(lambda value: float(value).is_integer()).all():
        raise ValueError("Year must contain whole calendar years.")
    if not values.map(lambda value: pd.notna(value) and abs(float(value)) != float("inf")).all():
        raise ValueError("Value must contain finite numeric observations.")
    frame["Year"] = years.astype(int)
    frame["Value"] = values.astype(float)
    if (frame["Year"] <= 0).any():
        raise ValueError("Year must be a positive calendar year.")
    if frame["Year"].duplicated().any():
        raise ValueError("History must contain one observation per year.")
    frame = frame.sort_values("Year").reset_index(drop=True)
    prior = frame[["Year", "Value"]].copy()
    prior["Year"] += 1
    prior = prior.rename(columns={"Value": "Prior year value"})
    frame = frame.merge(prior, on="Year", how="left", validate="one_to_one")
    frame["YoY change"] = frame["Value"] - frame["Prior year value"]
    frame["YoY change (%)"] = (
        frame["YoY change"] / frame["Prior year value"].abs().where(frame["Prior year value"].ne(0)) * 100
    )
    three_year = frame[["Year", "Value"]].copy()
    three_year["Year"] += 3
    three_year = three_year.rename(columns={"Value": "Value three years earlier"})
    frame = frame.merge(three_year, on="Year", how="left", validate="one_to_one")
    frame["Three-year change"] = frame["Value"] - frame["Value three years earlier"]
    frame["Three-year change (%)"] = (
        frame["Three-year change"] / frame["Value three years earlier"].abs().where(frame["Value three years earlier"].ne(0)) * 100
    )
    # Volatility uses only five consecutive one-year changes.
    consecutive = frame["Year"].diff().eq(1)
    annual_change = frame["YoY change"].where(consecutive)
    frame["Five-year change volatility"] = annual_change.rolling(5, min_periods=5).std(ddof=1)
    frame["Observation gap from prior"] = frame["Year"].diff()
    frame["Latest observation flag"] = frame["Year"].eq(frame["Year"].max())
    ordered = [
        "Year", "Value", "Prior year value", "YoY change", "YoY change (%)",
        "Value three years earlier", "Three-year change", "Three-year change (%)",
        "Five-year change volatility", "Observation gap from prior", "Latest observation flag",
    ]
    return frame[ordered]



def build_sovereign_debt_sustainability(
    initial_debt_pct_gdp: float,
    nominal_gdp_growth_pct: float,
    effective_interest_rate_pct: float,
    primary_balance_pct_gdp: float,
    years: int = 10,
    growth_shock_pp: float = 0.0,
    interest_shock_pp: float = 0.0,
    primary_balance_shock_pp: float = 0.0,
) -> pd.DataFrame:
    """Project debt/GDP using a transparent annual debt-dynamics identity.

    Primary balance is positive for a surplus and negative for a deficit.
    The projection is deterministic scenario analysis, not a fiscal forecast.
    """
    inputs = {
        "initial_debt_pct_gdp": initial_debt_pct_gdp,
        "nominal_gdp_growth_pct": nominal_gdp_growth_pct,
        "effective_interest_rate_pct": effective_interest_rate_pct,
        "primary_balance_pct_gdp": primary_balance_pct_gdp,
        "growth_shock_pp": growth_shock_pp,
        "interest_shock_pp": interest_shock_pp,
        "primary_balance_shock_pp": primary_balance_shock_pp,
    }
    normalized = {}
    for name, value in inputs.items():
        if isinstance(value, bool):
            raise ValueError(f"{name} must be finite numeric.")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite numeric.") from exc
        if not pd.notna(numeric) or numeric in (float("inf"), float("-inf")):
            raise ValueError(f"{name} must be finite numeric.")
        normalized[name] = numeric
    if normalized["initial_debt_pct_gdp"] < 0:
        raise ValueError("Initial debt must be non-negative.")
    if isinstance(years, bool) or not isinstance(years, int) or years not in range(1, 31):
        raise ValueError("years must be an integer from 1 to 30.")
    growth = normalized["nominal_gdp_growth_pct"] + normalized["growth_shock_pp"]
    interest = normalized["effective_interest_rate_pct"] + normalized["interest_shock_pp"]
    primary = normalized["primary_balance_pct_gdp"] + normalized["primary_balance_shock_pp"]
    if growth <= -100 or interest <= -100:
        raise ValueError("Growth and interest rates must be greater than -100%.")
    debt = float(initial_debt_pct_gdp)
    rows = []
    stabilizing_primary = debt * (interest - growth) / (100.0 + growth)
    for year in range(1, int(years) + 1):
        opening = debt
        debt = opening * (1.0 + interest / 100.0) / (1.0 + growth / 100.0) - primary
        stabilizing_primary = opening * (interest - growth) / (100.0 + growth)
        snowball_effect = stabilizing_primary
        primary_balance_contribution = -primary
        debt_change = debt - opening
        rows.append({
            "Year": year,
            "Opening debt (% GDP)": opening,
            "Nominal GDP growth (%)": growth,
            "Effective interest rate (%)": interest,
            "Interest-growth differential (pp)": interest - growth,
            "Primary balance (% GDP)": primary,
            "Stabilizing primary balance (% GDP)": stabilizing_primary,
            "Snowball effect (pp GDP)": snowball_effect,
            "Primary balance contribution (pp GDP)": primary_balance_contribution,
            "Debt change (pp GDP)": debt_change,
            "Debt dynamics reconciliation (pp GDP)": snowball_effect + primary_balance_contribution,
            "Closing debt (% GDP)": debt,
            "Debt direction": "Rising" if debt > opening else "Falling" if debt < opening else "Stable",
        })
    return pd.DataFrame(rows)


def build_sovereign_debt_sensitivity(
    initial_debt_pct_gdp: float,
    nominal_gdp_growth_pct: float,
    effective_interest_rate_pct: float,
    primary_balance_pct_gdp: float,
    years: int,
    growth_shocks_pp: tuple[float, ...] = (-2.0, 0.0, 2.0),
    interest_shocks_pp: tuple[float, ...] = (0.0, 2.0, 4.0),
    primary_balance_shocks_pp: tuple[float, ...] = (-1.0, 0.0, 1.0),
) -> pd.DataFrame:
    """Compare debt-ratio outcomes across explicit macro-fiscal shock combinations."""
    dimensions = {
        "growth_shocks_pp": growth_shocks_pp,
        "interest_shocks_pp": interest_shocks_pp,
        "primary_balance_shocks_pp": primary_balance_shocks_pp,
    }
    normalized = {}
    for name, values in dimensions.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, (tuple, list)) or not values:
            raise ValueError(f"{name} must be a non-empty list or tuple.")
        if len(values) > 7:
            raise ValueError(f"{name} cannot contain more than seven values.")
        converted = []
        for value in values:
            if isinstance(value, bool):
                raise ValueError(f"{name} values must be finite numeric.")
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} values must be finite numeric.") from exc
            if not pd.notna(number) or number in (float("inf"), float("-inf")):
                raise ValueError(f"{name} values must be finite numeric.")
            if number in converted:
                raise ValueError(f"{name} values must be unique.")
            converted.append(number)
        normalized[name] = converted
    combinations = (
        len(normalized["growth_shocks_pp"])
        * len(normalized["interest_shocks_pp"])
        * len(normalized["primary_balance_shocks_pp"])
    )
    if combinations > 125:
        raise ValueError("Sensitivity grid cannot exceed 125 scenarios.")
    rows = []
    for growth_shock in normalized["growth_shocks_pp"]:
        for interest_shock in normalized["interest_shocks_pp"]:
            for primary_shock in normalized["primary_balance_shocks_pp"]:
                projection = build_sovereign_debt_sustainability(
                    initial_debt_pct_gdp, nominal_gdp_growth_pct,
                    effective_interest_rate_pct, primary_balance_pct_gdp,
                    years=years, growth_shock_pp=growth_shock,
                    interest_shock_pp=interest_shock,
                    primary_balance_shock_pp=primary_shock,
                )
                closing = projection["Closing debt (% GDP)"]
                rows.append({
                    "Growth shock (pp)": growth_shock,
                    "Interest shock (pp)": interest_shock,
                    "Primary balance shock (pp)": primary_shock,
                    "Horizon debt (% GDP)": float(closing.iloc[-1]),
                    "Peak projected debt (% GDP)": float(closing.max()),
                    "Debt change (pp GDP)": float(closing.iloc[-1] - initial_debt_pct_gdp),
                    "Year-1 stabilizing primary balance (% GDP)": float(
                        projection["Stabilizing primary balance (% GDP)"].iloc[0]
                    ),
                })
    return pd.DataFrame(rows).sort_values(
        ["Horizon debt (% GDP)", "Peak projected debt (% GDP)"]
    ).reset_index(drop=True)


def build_sovereign_debt_maturity_profile(instruments: pd.DataFrame, as_of: str | pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Summarize instrument-level sovereign refinancing exposure without imputing missing fields."""
    required = {"Instrument", "Currency", "Principal", "Maturity Date", "Coupon Type", "Creditor Type"}
    if not isinstance(instruments, pd.DataFrame):
        raise TypeError("instruments must be a pandas DataFrame.")
    if instruments.columns.has_duplicates:
        raise ValueError("Instrument columns must be unique.")
    missing = required - set(instruments.columns)
    if missing:
        raise ValueError("Instrument data missing: " + ", ".join(sorted(missing)))
    if instruments.empty:
        raise ValueError("Instrument data cannot be empty.")
    frame = instruments[list(required)].copy()
    for col in ("Instrument", "Currency", "Coupon Type", "Creditor Type"):
        frame[col] = frame[col].astype("string").str.strip()
        if frame[col].isna().any() or frame[col].eq("").any():
            raise ValueError(f"{col} must be populated.")
    if frame["Instrument"].duplicated().any():
        raise ValueError("Instrument identifiers must be unique.")
    if frame["Principal"].map(lambda x: isinstance(x, bool)).any():
        raise ValueError("Principal must be finite and positive.")
    principal = pd.to_numeric(frame["Principal"], errors="coerce")
    if principal.isna().any() or not principal.map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all() or (principal <= 0).any():
        raise ValueError("Principal must be finite and positive.")
    frame["Principal"] = principal.astype(float)
    frame["Maturity Date"] = pd.to_datetime(frame["Maturity Date"], errors="coerce")
    if frame["Maturity Date"].isna().any():
        raise ValueError("Maturity Date must contain valid dates.")
    if isinstance(as_of, bool):
        raise ValueError("as_of must be a valid date.")
    valuation_date = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(valuation_date):
        raise ValueError("as_of must be a valid date.")
    valuation_date = pd.Timestamp(valuation_date).normalize()
    frame["Days to Maturity"] = (frame["Maturity Date"].dt.normalize() - valuation_date).dt.days
    if (frame["Days to Maturity"] < 0).any():
        raise ValueError("Maturity dates cannot precede the valuation date.")
    frame["Maturity Year"] = frame["Maturity Date"].dt.year
    frame["Maturity Bucket"] = pd.cut(
        frame["Days to Maturity"], bins=[-1, 365, 3*365, 5*365, 10*365, float("inf")],
        labels=["0-1Y", "1-3Y", "3-5Y", "5-10Y", "10Y+"], right=True,
    ).astype("string")
    total = float(frame["Principal"].sum())
    frame["Principal Share (%)"] = frame["Principal"] / total * 100.0
    maturity = frame.groupby(["Maturity Bucket"], observed=False).agg(
        Principal=("Principal", "sum"), Instruments=("Instrument", "count"),
        Weighted_average_days=("Days to Maturity", lambda x: float((x * frame.loc[x.index, "Principal"]).sum() / frame.loc[x.index, "Principal"].sum())),
    ).reset_index().rename(columns={"Weighted_average_days": "Weighted average days to maturity"})
    maturity["Principal share (%)"] = maturity["Principal"] / total * 100.0
    currency = frame.groupby("Currency", dropna=False).agg(
        Principal=("Principal", "sum"), Instruments=("Instrument", "count")
    ).reset_index()
    currency["Principal share (%)"] = currency["Principal"] / total * 100.0
    currency = currency.sort_values("Principal", ascending=False).reset_index(drop=True)
    summary = {
        "Total principal": total,
        "Weighted average maturity (days)": float((frame["Days to Maturity"] * frame["Principal"]).sum() / total),
        "Principal due within 1Y (%)": float(frame.loc[frame["Days to Maturity"] < 365, "Principal"].sum() / total * 100.0),
        "Floating-rate principal share (%)": float(frame.loc[frame["Coupon Type"].str.casefold().eq("floating"), "Principal"].sum() / total * 100.0),
        "Largest currency exposure (%)": float(currency["Principal share (%)"].max()),
    }
    return frame.sort_values(["Maturity Date", "Currency"]).reset_index(drop=True), maturity, {**summary, "currency_profile": currency}

def sovereign_risk_page():
    st.title("SOVEREIGN RISK & COUNTRY INTELLIGENCE")
    st.caption("Cross-country macro fundamentals · External vulnerability · Fiscal capacity · World Bank annual observations")
    left, right = st.columns([1, 2])
    with left:
        selected = st.selectbox("Primary country", list(COUNTRIES), index=0, key="sov_primary")
        peers = st.multiselect("Peer comparison", [name for name in COUNTRIES if name != selected],
                               default=["Malaysia", "Thailand", "Vietnam", "Australia"], key="sov_peers")
        years = st.slider("Trend history (years)", min_value=5, max_value=18, value=12, key="sov_years")
    with right:
        st.markdown("**Screening methodology**")
        st.write("A transparent 0–100 heuristic averages available penalties for inflation, current-account weakness, low import cover, public debt and low GDP growth. It is not a sovereign credit rating, PD model, investment recommendation or substitute for country research.")
        st.caption("Source: World Bank Open Data API. Annual series may be revised or lag current conditions; missing indicators are excluded rather than imputed.")
    with st.spinner("Loading country macro indicators…"):
        snapshot = _country_snapshot(COUNTRIES[selected])
    score, risk_label, notes = _risk_screen(snapshot)
    a, b, c = st.columns(3)
    a.metric("COUNTRY SCREEN", risk_label)
    b.metric("HEURISTIC SCORE", f"{score:.1f}/100" if score is not None else "N/A")
    latest_years = [v["Year"] for v in snapshot.values() if v["Year"] is not None]
    c.metric("LATEST DATA YEAR", str(max(latest_years)) if latest_years else "N/A")
    metric_rows = [{"Indicator": name, "Latest value": item["Value"], "Year": item["Year"], "Category": INDICATORS[name][1]}
                   for name, item in snapshot.items()]
    st.subheader(f"{selected} · macroeconomic dashboard")
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True,
                 column_config={"Latest value": st.column_config.NumberColumn(format="%.2f")})
    if notes:
        st.caption("Available score inputs: " + " · ".join(notes))
    st.download_button("EXPORT COUNTRY SNAPSHOT", pd.DataFrame(metric_rows).to_csv(index=False).encode("utf-8"),
                       f"{COUNTRIES[selected].lower()}_sovereign_snapshot.csv", "text/csv")
    st.divider()
    st.subheader("Historical macro trends")
    chosen_indicators = st.multiselect("Indicators to chart", list(INDICATORS),
                                       default=["GDP growth (%)", "Inflation (%)", "Current account (% GDP)", "Government debt (% GDP)"],
                                       key="sov_chart_indicators")
    trend_frames = []
    for indicator_name in chosen_indicators:
        code = INDICATORS[indicator_name][0]
        data = _world_bank_series(COUNTRIES[selected], code).tail(years).copy()
        if not data.empty:
            data["Indicator"] = indicator_name
            trend_frames.append(data)
    if trend_frames:
        trend = pd.concat(trend_frames, ignore_index=True)
        fig = px.line(trend, x="Year", y="Value", color="Indicator", markers=True,
                      title=f"{selected} · annual macro history", template="plotly_dark")
        fig.update_layout(height=440, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No historical observations are available for the selected indicators.")

    diagnostic_frames = []
    for indicator_name in chosen_indicators:
        series = _world_bank_series(COUNTRIES[selected], INDICATORS[indicator_name][0]).copy()
        if not series.empty:
            diagnostic = build_sovereign_macro_diagnostics(series)
            diagnostic.insert(1, "Indicator", indicator_name)
            diagnostic_frames.append(diagnostic)
    st.subheader("Annual macro momentum diagnostics")
    st.caption("Year-over-year and three-year changes require exact prior calendar-year observations. Five-year change volatility is shown only when five consecutive annual changes exist; gaps are never interpolated.")
    if diagnostic_frames:
        diagnostics = pd.concat(diagnostic_frames, ignore_index=True)
        st.dataframe(diagnostics, use_container_width=True, hide_index=True)
        st.download_button("EXPORT MACRO MOMENTUM AUDIT CSV",
                           diagnostics.to_csv(index=False).encode("utf-8"),
                           f"{COUNTRIES[selected].lower()}_sovereign_macro_momentum.csv", "text/csv")
    else:
        st.info("No macro observations are available for momentum diagnostics.")


    st.subheader("Debt sustainability scenario laboratory")
    st.caption("Debt-ratio identity: closing debt = opening debt × (1 + effective interest) / (1 + nominal GDP growth) − primary surplus. Positive primary balance means surplus. Scenario inputs are user assumptions, not forecasts.")
    debt_cols = st.columns(4)
    debt_value = snapshot["Government debt (% GDP)"]["Value"]
    with debt_cols[0]:
        debt_start = st.number_input("Initial public debt (% GDP)", min_value=0.0, max_value=1000.0, value=float(debt_value) if debt_value is not None else 60.0, step=1.0, key="sov_debt_start")
    with debt_cols[1]:
        nominal_growth = st.number_input("Nominal GDP growth (%)", min_value=-50.0, max_value=100.0, value=5.0, step=0.5, key="sov_nominal_growth")
    with debt_cols[2]:
        effective_rate = st.number_input("Effective interest rate (%)", min_value=-20.0, max_value=100.0, value=5.0, step=0.5, key="sov_effective_rate")
    with debt_cols[3]:
        primary_balance = st.number_input("Primary balance (% GDP)", min_value=-50.0, max_value=50.0, value=0.0, step=0.5, key="sov_primary_balance")
    shock_cols = st.columns(4)
    with shock_cols[0]:
        projection_years = st.slider("Projection horizon", 1, 30, 10, key="sov_debt_horizon")
    with shock_cols[1]:
        growth_shock = st.number_input("Growth shock (pp)", min_value=-30.0, max_value=30.0, value=0.0, step=0.5, key="sov_growth_shock")
    with shock_cols[2]:
        interest_shock = st.number_input("Interest shock (pp)", min_value=-30.0, max_value=30.0, value=0.0, step=0.5, key="sov_interest_shock")
    with shock_cols[3]:
        primary_shock = st.number_input("Primary balance shock (pp)", min_value=-30.0, max_value=30.0, value=0.0, step=0.5, key="sov_primary_shock")
    try:
        debt_projection = build_sovereign_debt_sustainability(
            debt_start, nominal_growth, effective_rate, primary_balance,
            projection_years, growth_shock, interest_shock, primary_shock,
        )
        last_debt = float(debt_projection["Closing debt (% GDP)"].iloc[-1])
        debt_kpis = st.columns(3)
        debt_kpis[0].metric("PROJECTED DEBT AT HORIZON", f"{last_debt:.1f}% GDP")
        debt_kpis[1].metric("CHANGE FROM OPENING", f"{last_debt-debt_start:+.1f} pp")
        debt_kpis[2].metric("YEAR-1 STABILIZING PRIMARY BALANCE", f"{debt_projection['Stabilizing primary balance (% GDP)'].iloc[0]:.2f}% GDP")
        st.dataframe(debt_projection, use_container_width=True, hide_index=True)
        st.download_button("EXPORT DEBT SUSTAINABILITY SCENARIO", debt_projection.to_csv(index=False).encode("utf-8"),
                           "ulil_sovereign_debt_sustainability.csv", "text/csv")
    except (TypeError, ValueError) as exc:
        st.error(f"Debt scenario input error: {exc}")


    with st.expander("Multi-scenario debt sensitivity grid", expanded=False):
        st.caption("Compares a transparent Cartesian grid of macro-fiscal shocks. Each scenario is deterministic and uses the same debt-ratio identity as the single-scenario laboratory.")
        sensitivity_cols = st.columns(3)
        with sensitivity_cols[0]:
            growth_shock_grid = st.multiselect("Growth shocks (pp)", [-5.0, -3.0, -2.0, 0.0, 2.0, 3.0, 5.0], default=[-2.0, 0.0, 2.0], key="sov_growth_grid")
        with sensitivity_cols[1]:
            interest_shock_grid = st.multiselect("Interest shocks (pp)", [-2.0, 0.0, 2.0, 4.0, 6.0], default=[0.0, 2.0, 4.0], key="sov_interest_grid")
        with sensitivity_cols[2]:
            primary_shock_grid = st.multiselect("Primary balance shocks (pp)", [-3.0, -1.0, 0.0, 1.0, 3.0], default=[-1.0, 0.0, 1.0], key="sov_primary_grid")
        if growth_shock_grid and interest_shock_grid and primary_shock_grid:
            try:
                sensitivity = build_sovereign_debt_sensitivity(
                    debt_start, nominal_growth, effective_rate, primary_balance,
                    projection_years, tuple(growth_shock_grid),
                    tuple(interest_shock_grid), tuple(primary_shock_grid),
                )
                best_case = sensitivity.iloc[0]
                worst_case = sensitivity.iloc[-1]
                sensitivity_kpis = st.columns(2)
                sensitivity_kpis[0].metric("LOWEST HORIZON DEBT", f"{best_case['Horizon debt (% GDP)']:.1f}% GDP")
                sensitivity_kpis[1].metric("HIGHEST HORIZON DEBT", f"{worst_case['Horizon debt (% GDP)']:.1f}% GDP")
                st.dataframe(sensitivity, use_container_width=True, hide_index=True)
                st.download_button("EXPORT DEBT SENSITIVITY GRID", sensitivity.to_csv(index=False).encode("utf-8"),
                                   "ulil_sovereign_debt_sensitivity.csv", "text/csv")
            except (TypeError, ValueError) as exc:
                st.error(f"Debt sensitivity input error: {exc}")
        else:
            st.info("Select at least one shock value in each dimension to calculate the grid.")


    st.subheader("Sovereign debt maturity & refinancing profile")
    st.caption("Upload instrument-level principal and maturity records. Currency amounts are not converted or aggregated as a common-currency valuation; percentages are shares of the uploaded principal total.")
    maturity_as_of = st.date_input("Valuation date", value=pd.Timestamp.today().date(), key="sov_maturity_as_of")
    maturity_template = pd.DataFrame([{
        "Instrument": "GOV-BOND-001", "Currency": "IDR", "Principal": 1000000000,
        "Maturity Date": "2030-06-15", "Coupon Type": "Fixed", "Creditor Type": "Domestic",
    }])
    st.download_button("DOWNLOAD MATURITY TEMPLATE CSV", maturity_template.to_csv(index=False).encode("utf-8"),
                       "sovereign_debt_maturity_template.csv", "text/csv")
    maturity_upload = st.file_uploader("Upload sovereign debt instrument CSV", type=["csv"], key="sov_debt_maturity_upload")
    if maturity_upload is not None:
        try:
            instrument_frame, maturity_ladder, maturity_summary = build_sovereign_debt_maturity_profile(
                pd.read_csv(maturity_upload), maturity_as_of
            )
            maturity_metrics = st.columns(4)
            maturity_metrics[0].metric("TOTAL PRINCIPAL", f"{maturity_summary['Total principal']:,.0f}")
            maturity_metrics[1].metric("WEIGHTED MATURITY", f"{maturity_summary['Weighted average maturity (days)']:.0f} days")
            maturity_metrics[2].metric("DUE WITHIN 1 YEAR", f"{maturity_summary['Principal due within 1Y (%)']:.1f}%")
            maturity_metrics[3].metric("FLOATING-RATE SHARE", f"{maturity_summary['Floating-rate principal share (%)']:.1f}%")
            st.markdown("**Maturity ladder**")
            st.dataframe(maturity_ladder, use_container_width=True, hide_index=True)
            st.markdown("**Currency exposure (nominal principal)**")
            st.dataframe(maturity_summary["currency_profile"], use_container_width=True, hide_index=True)
            st.dataframe(instrument_frame, use_container_width=True, hide_index=True)
            st.download_button("EXPORT INSTRUMENT MATURITY AUDIT CSV", instrument_frame.to_csv(index=False).encode("utf-8"),
                               "sovereign_debt_instrument_maturity.csv", "text/csv")
            st.download_button("EXPORT MATURITY LADDER CSV", maturity_ladder.to_csv(index=False).encode("utf-8"),
                               "sovereign_debt_maturity_ladder.csv", "text/csv")
        except (TypeError, ValueError, KeyError) as exc:
            st.error(f"Sovereign maturity input error: {exc}")


    st.subheader("Annual sovereign redemption wall")
    st.caption("Annual principal maturities are grouped separately by currency. Redemption percentages are calculated within each currency; different currency notionals are never added into a single monetary total.")
    if maturity_upload is not None:
        try:
            redemption_schedule, redemption_summary = build_sovereign_debt_redemption_wall(
                pd.read_csv(maturity_upload), maturity_as_of
            )
            st.markdown("**Near-term refinancing concentration by currency**")
            st.dataframe(redemption_summary, use_container_width=True, hide_index=True)
            st.markdown("**Annual principal redemption schedule**")
            st.dataframe(redemption_schedule, use_container_width=True, hide_index=True)
            st.download_button("EXPORT ANNUAL REDEMPTION WALL CSV",
                               redemption_schedule.to_csv(index=False).encode("utf-8"),
                               "sovereign_annual_redemption_wall.csv", "text/csv")
            st.download_button("EXPORT REFINANCING CONCENTRATION CSV",
                               redemption_summary.to_csv(index=False).encode("utf-8"),
                               "sovereign_refinancing_concentration.csv", "text/csv")
            st.markdown("**Interest-rate shock transmission**")
            st.caption("Floating-rate principal is assumed to reprice immediately; fixed-rate principal is assumed to reprice only after its maturity and refinancing. The output is an incremental annual run-rate at each horizon, not a cash-interest forecast.")
            shock_cols = st.columns(2)
            with shock_cols[0]:
                refinancing_shock_bps = st.number_input("Refinancing rate shock (bp)", min_value=-2000, max_value=2000, value=200, step=25, key="sov_refinancing_shock_bps")
            with shock_cols[1]:
                repricing_horizon = st.slider("Repricing horizon (years)", 1, 30, 10, key="sov_repricing_horizon")
            repricing = build_sovereign_refinancing_rate_sensitivity(
                pd.read_csv(maturity_upload), maturity_as_of, refinancing_shock_bps, repricing_horizon
            )
            st.dataframe(repricing, use_container_width=True, hide_index=True)
            st.download_button("EXPORT REPRICING SENSITIVITY CSV",
                               repricing.to_csv(index=False).encode("utf-8"),
                               "sovereign_refinancing_rate_sensitivity.csv", "text/csv")

            if "Creditor Type" in pd.read_csv(maturity_upload, nrows=0).columns:
                st.markdown("**Creditor concentration by currency**")
                creditor_profile = build_sovereign_creditor_concentration(
                    pd.read_csv(maturity_upload), maturity_as_of
                )
                st.caption("Creditor shares and HHI are calculated separately within each currency. HHI is based on the uploaded creditor-type categories, not beneficial-owner identities.")
                st.dataframe(creditor_profile, use_container_width=True, hide_index=True)
                st.download_button("EXPORT CREDITOR CONCENTRATION CSV",
                                   creditor_profile.to_csv(index=False).encode("utf-8"),
                                   "sovereign_creditor_concentration.csv", "text/csv")
        except (TypeError, ValueError, KeyError) as exc:
            st.error(f"Redemption wall input error: {exc}")

    st.subheader("Peer-country screening comparison")
    comparison = []
    for name in [selected, *peers]:
        peer_snapshot = snapshot if name == selected else _country_snapshot(COUNTRIES[name])
        peer_score, peer_label, _ = _risk_screen(peer_snapshot)
        comparison.append({"Country": name, "Screening score": peer_score, "Screening band": peer_label,
                           "GDP growth (%)": peer_snapshot["GDP growth (%)"]["Value"],
                           "Inflation (%)": peer_snapshot["Inflation (%)"]["Value"],
                           "Current account (% GDP)": peer_snapshot["Current account (% GDP)"]["Value"],
                           "Government debt (% GDP)": peer_snapshot["Government debt (% GDP)"]["Value"],
                           "Reserves (months)": peer_snapshot["Reserves (months of imports)"]["Value"]})
    comparison_frame = pd.DataFrame(comparison)
    st.dataframe(comparison_frame, use_container_width=True, hide_index=True,
                 column_config={"Screening score": st.column_config.NumberColumn(format="%.1f"),
                                "GDP growth (%)": st.column_config.NumberColumn(format="%.2f"),
                                "Inflation (%)": st.column_config.NumberColumn(format="%.2f"),
                                "Current account (% GDP)": st.column_config.NumberColumn(format="%.2f"),
                                "Government debt (% GDP)": st.column_config.NumberColumn(format="%.2f"),
                                "Reserves (months)": st.column_config.NumberColumn(format="%.2f")})
    valid = comparison_frame.dropna(subset=["Screening score"])
    if not valid.empty:
        fig = px.bar(valid.sort_values("Screening score"), x="Screening score", y="Country", color="Screening band",
                     orientation="h", title="Relative screening score (heuristic only)", template="plotly_dark")
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("EXPORT PEER COMPARISON", comparison_frame.to_csv(index=False).encode("utf-8"),
                       "ulil_sovereign_peer_comparison.csv", "text/csv")


def build_sovereign_debt_redemption_wall(instruments, as_of):
    """Build an annual, currency-separated sovereign principal redemption wall."""
    required = {"Instrument", "Currency", "Principal", "Maturity Date", "Coupon Type"}
    missing = required.difference(instruments.columns)
    if missing:
        raise ValueError("Instrument data missing: " + ", ".join(sorted(missing)))
    if instruments.empty:
        raise ValueError("Instrument data cannot be empty.")
    frame = instruments[list(required)].copy()
    for col in ("Instrument", "Currency", "Coupon Type"):
        frame[col] = frame[col].astype("string").str.strip()
        if frame[col].isna().any() or frame[col].eq("").any():
            raise ValueError(f"{col} must be populated.")
    if frame["Instrument"].duplicated().any():
        raise ValueError("Instrument identifiers must be unique.")
    if frame["Principal"].map(lambda x: isinstance(x, bool)).any():
        raise ValueError("Principal must be finite and positive.")
    principal = pd.to_numeric(frame["Principal"], errors="coerce")
    if principal.isna().any() or not np.isfinite(principal.to_numpy(dtype=float)).all() or (principal <= 0).any():
        raise ValueError("Principal must be finite and positive.")
    frame["Principal"] = principal.astype(float)
    frame["Maturity Date"] = pd.to_datetime(frame["Maturity Date"], errors="coerce")
    if frame["Maturity Date"].isna().any():
        raise ValueError("Maturity Date must contain valid dates.")
    if isinstance(as_of, bool):
        raise ValueError("as_of must be a valid date.")
    valuation_date = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(valuation_date):
        raise ValueError("as_of must be a valid date.")
    valuation_date = pd.Timestamp(valuation_date).normalize()
    frame["Days to Maturity"] = (frame["Maturity Date"].dt.normalize() - valuation_date).dt.days
    if (frame["Days to Maturity"] < 0).any():
        raise ValueError("Maturity dates cannot precede the valuation date.")
    frame["Maturity Year"] = frame["Maturity Date"].dt.year.astype(int)
    frame["Coupon Type"] = frame["Coupon Type"].str.casefold()
    frame["Floating Principal"] = np.where(frame["Coupon Type"].eq("floating"), frame["Principal"], 0.0)
    currency_totals = frame.groupby("Currency")["Principal"].sum().to_dict()
    schedule = frame.groupby(["Currency", "Maturity Year"], as_index=False).agg(
        Principal=("Principal", "sum"),
        Instruments=("Instrument", "count"),
        Floating_principal=("Floating Principal", "sum"),
    ).rename(columns={"Floating_principal": "Floating-rate principal"})
    schedule = schedule.sort_values(["Currency", "Maturity Year"]).reset_index(drop=True)
    schedule["Currency total principal"] = schedule["Currency"].map(currency_totals).astype(float)
    schedule["Annual redemption share (%)"] = schedule["Principal"] / schedule["Currency total principal"] * 100.0
    schedule["Cumulative redemption share (%)"] = schedule.groupby("Currency")["Annual redemption share (%)"].cumsum()
    schedule["Floating-rate share (%)"] = schedule["Floating-rate principal"] / schedule["Principal"] * 100.0
    schedule["Years from valuation"] = schedule["Maturity Year"] - valuation_date.year
    summary_rows = []
    for currency, group in frame.groupby("Currency"):
        total = float(group["Principal"].sum())
        row = {"Currency": currency, "Total principal": total}
        for horizon in (1, 3, 5):
            due = float(group.loc[group["Days to Maturity"] <= horizon * 365, "Principal"].sum())
            row[f"Due within {horizon}Y (%)"] = due / total * 100.0
            row[f"Principal due within {horizon}Y"] = due
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values("Currency").reset_index(drop=True)
    return schedule, summary




def build_sovereign_creditor_concentration(instruments, as_of):
    """Summarize creditor concentration and maturity exposure within each currency."""
    required = {"Instrument", "Currency", "Principal", "Maturity Date", "Coupon Type", "Creditor Type"}
    if not isinstance(instruments, pd.DataFrame):
        raise TypeError("instruments must be a pandas DataFrame.")
    if instruments.empty:
        raise ValueError("Instrument data cannot be empty.")
    missing = required.difference(instruments.columns)
    if missing:
        raise ValueError("Instrument data missing: " + ", ".join(sorted(missing)))
    if isinstance(as_of, bool):
        raise ValueError("as_of must be a valid date.")
    valuation_date = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(valuation_date):
        raise ValueError("as_of must be a valid date.")
    valuation_date = pd.Timestamp(valuation_date).normalize()
    frame = instruments[list(required)].copy()
    for column in ("Instrument", "Currency", "Coupon Type", "Creditor Type"):
        frame[column] = frame[column].astype("string").str.strip()
        if frame[column].isna().any() or frame[column].eq("").any():
            raise ValueError(f"{column} must be populated.")
    if frame["Instrument"].duplicated().any():
        raise ValueError("Instrument identifiers must be unique.")
    if frame["Principal"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Principal must be finite and positive.")
    principal = pd.to_numeric(frame["Principal"], errors="coerce")
    if principal.isna().any() or not np.isfinite(principal.to_numpy(dtype=float)).all() or (principal <= 0).any():
        raise ValueError("Principal must be finite and positive.")
    frame["Principal"] = principal.astype(float)
    frame["Maturity Date"] = pd.to_datetime(frame["Maturity Date"], errors="coerce")
    if frame["Maturity Date"].isna().any():
        raise ValueError("Maturity Date must contain valid dates.")
    frame["Days to Maturity"] = (frame["Maturity Date"].dt.normalize() - valuation_date).dt.days
    if (frame["Days to Maturity"] < 0).any():
        raise ValueError("Maturity dates cannot precede the valuation date.")
    frame["Coupon Type"] = frame["Coupon Type"].str.casefold()
    if not frame["Coupon Type"].isin(["fixed", "floating"]).all():
        raise ValueError("Coupon Type must be Fixed or Floating.")
    currency_totals = frame.groupby("Currency")["Principal"].sum().to_dict()
    grouped = frame.groupby(["Currency", "Creditor Type"], as_index=False).agg(
        Principal=("Principal", "sum"),
        Instruments=("Instrument", "count"),
        Floating_principal=("Principal", lambda values: float(values[frame.loc[values.index, "Coupon Type"].eq("floating")].sum())),
        Principal_days=("Principal", lambda values: float((values * frame.loc[values.index, "Days to Maturity"]).sum())),
    )
    grouped = grouped.rename(columns={"Floating_principal": "Floating-rate principal"})
    grouped["Currency total principal"] = grouped["Currency"].map(currency_totals).astype(float)
    grouped["Creditor share (%)"] = grouped["Principal"] / grouped["Currency total principal"] * 100.0
    grouped["Floating-rate share (%)"] = grouped["Floating-rate principal"] / grouped["Principal"] * 100.0
    grouped["Weighted average days to maturity"] = grouped["Principal_days"] / grouped["Principal"]
    hhi = grouped.assign(_share_sq=grouped["Creditor share (%)"] ** 2).groupby("Currency")["_share_sq"].sum()
    grouped["Creditor concentration HHI"] = grouped["Currency"].map(hhi).astype(float)
    return grouped.drop(columns=["Principal_days"]).sort_values(
        ["Currency", "Principal"], ascending=[True, False]
    ).reset_index(drop=True)

def build_sovereign_refinancing_rate_sensitivity(instruments, as_of, shock_bps, years=10):
    """Estimate currency-separated annual interest run-rate after rate shocks.

    Floating principal reprices immediately. Fixed-rate principal reprices only
    after its maturity date, assuming it is refinanced at the shocked rate.
    Principal is assumed unchanged; this is a deterministic sensitivity, not
    a forecast of coupons, issuance, amortization, or government cash interest.
    """
    required = {"Instrument", "Currency", "Principal", "Maturity Date", "Coupon Type"}
    if not isinstance(instruments, pd.DataFrame):
        raise TypeError("instruments must be a pandas DataFrame.")
    if instruments.empty:
        raise ValueError("Instrument data cannot be empty.")
    missing = required.difference(instruments.columns)
    if missing:
        raise ValueError("Instrument data missing: " + ", ".join(sorted(missing)))
    if isinstance(years, bool) or not isinstance(years, int) or not 1 <= years <= 30:
        raise ValueError("years must be an integer from 1 to 30.")
    if isinstance(shock_bps, bool):
        raise ValueError("shock_bps must be finite numeric.")
    try:
        shock = float(shock_bps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("shock_bps must be finite numeric.") from exc
    if not np.isfinite(shock) or not -2000 <= shock <= 2000:
        raise ValueError("shock_bps must be finite and between -2000 and 2000.")
    if isinstance(as_of, bool):
        raise ValueError("as_of must be a valid date.")
    valuation_date = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(valuation_date):
        raise ValueError("as_of must be a valid date.")
    valuation_date = pd.Timestamp(valuation_date).normalize()
    frame = instruments[list(required)].copy()
    for column in ("Instrument", "Currency", "Coupon Type"):
        frame[column] = frame[column].astype("string").str.strip()
        if frame[column].isna().any() or frame[column].eq("").any():
            raise ValueError(f"{column} must be populated.")
    if frame["Instrument"].duplicated().any():
        raise ValueError("Instrument identifiers must be unique.")
    if frame["Principal"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Principal must be finite and positive.")
    principal = pd.to_numeric(frame["Principal"], errors="coerce")
    if principal.isna().any() or not np.isfinite(principal.to_numpy(dtype=float)).all() or (principal <= 0).any():
        raise ValueError("Principal must be finite and positive.")
    frame["Principal"] = principal.astype(float)
    frame["Maturity Date"] = pd.to_datetime(frame["Maturity Date"], errors="coerce")
    if frame["Maturity Date"].isna().any():
        raise ValueError("Maturity Date must contain valid dates.")
    if (frame["Maturity Date"].dt.normalize() < valuation_date).any():
        raise ValueError("Maturity dates cannot precede the valuation date.")
    frame["Coupon Type"] = frame["Coupon Type"].str.casefold()
    if not frame["Coupon Type"].isin(["fixed", "floating"]).all():
        raise ValueError("Coupon Type must be Fixed or Floating.")
    rows = []
    shock_rate = shock / 10000.0
    for currency, group in frame.groupby("Currency", sort=True):
        floating = float(group.loc[group["Coupon Type"].eq("floating"), "Principal"].sum())
        fixed = group.loc[group["Coupon Type"].eq("fixed")]
        for year in range(1, years + 1):
            horizon_date = valuation_date + pd.DateOffset(years=year)
            refinanced_fixed = float(fixed.loc[
                fixed["Maturity Date"].dt.normalize().le(horizon_date), "Principal"
            ].sum())
            repriced = floating + refinanced_fixed
            rows.append({
                "Currency": currency,
                "Horizon year": year,
                "Horizon date": horizon_date.date().isoformat(),
                "Floating-rate principal repriced": floating,
                "Fixed-rate principal refinanced to date": refinanced_fixed,
                "Total repriced principal": repriced,
                "Rate shock (bp)": shock,
                "Incremental annual interest run-rate": repriced * shock_rate,
            })
    return pd.DataFrame(rows)

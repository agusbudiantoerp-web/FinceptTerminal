from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


REQUIRED_HOLDING_COLUMNS = {"Ticker", "Asset Class", "Market Value"}
REQUIRED_SHOCK_COLUMNS = {"Asset Class", "Shock %"}


def normalize_holdings(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_HOLDING_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError("Missing holding columns: " + ", ".join(sorted(missing)))
    out = frame[["Ticker", "Asset Class", "Market Value"]].copy()
    out["Ticker"] = out["Ticker"].astype(str).str.strip().str.upper()
    out["Asset Class"] = out["Asset Class"].astype(str).str.strip()
    out["Market Value"] = pd.to_numeric(out["Market Value"], errors="coerce")
    if out.empty or out["Ticker"].eq("").any() or out["Asset Class"].eq("").any():
        raise ValueError("Holdings must contain ticker and asset class values.")
    if out["Market Value"].isna().any() or not np.isfinite(out["Market Value"]).all():
        raise ValueError("Market values must be finite numbers.")
    if (out["Market Value"] < 0).any():
        raise ValueError("Negative market values are not supported in this long-only stress model.")
    if out["Ticker"].duplicated().any():
        raise ValueError("Each ticker must appear once; aggregate duplicate holdings first.")
    if float(out["Market Value"].sum()) <= 0:
        raise ValueError("Total portfolio market value must be positive.")
    return out.reset_index(drop=True)


def normalize_shocks(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_SHOCK_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError("Missing shock columns: " + ", ".join(sorted(missing)))
    out = frame[["Asset Class", "Shock %"]].copy()
    out["Asset Class"] = out["Asset Class"].astype(str).str.strip()
    out["Shock %"] = pd.to_numeric(out["Shock %"], errors="coerce")
    if out["Asset Class"].eq("").any() or out["Shock %"].isna().any():
        raise ValueError("Each shock needs an asset class and numeric percentage.")
    if not np.isfinite(out["Shock %"]).all():
        raise ValueError("Shock percentages must be finite.")
    if out["Asset Class"].duplicated().any():
        raise ValueError("Define only one shock per asset class.")
    if (out["Shock %"] < -100).any():
        raise ValueError("A linear price shock cannot be below -100%.")
    if (out["Shock %"] > 500).any():
        raise ValueError("Shock above +500% is outside the supported validation range.")
    return out.reset_index(drop=True)


def calculate_portfolio_stress(holdings: pd.DataFrame, shocks: pd.DataFrame) -> dict:
    h = normalize_holdings(holdings)
    s = normalize_shocks(shocks)
    classes = set(h["Asset Class"])
    missing = classes - set(s["Asset Class"])
    if missing:
        raise ValueError("No shock supplied for asset classes: " + ", ".join(sorted(missing)))
    merged = h.merge(s, on="Asset Class", how="left", validate="many_to_one")
    merged["Base Weight %"] = merged["Market Value"] / merged["Market Value"].sum() * 100
    merged["P&L Impact"] = merged["Market Value"] * merged["Shock %"] / 100
    merged["Stressed Value"] = merged["Market Value"] + merged["P&L Impact"]
    merged["Contribution to Portfolio P&L %"] = merged["P&L Impact"] / merged["Market Value"].sum() * 100
    total = float(merged["Market Value"].sum())
    pnl = float(merged["P&L Impact"].sum())
    by_class = (merged.groupby("Asset Class", as_index=False)
                .agg(**{"Base Value":("Market Value","sum"),
                        "P&L Impact":("P&L Impact","sum"),
                        "Stressed Value":("Stressed Value","sum")}))
    by_class["Base Weight %"] = by_class["Base Value"] / total * 100
    by_class["Contribution to Portfolio P&L %"] = by_class["P&L Impact"] / total * 100
    by_class["Class Return %"] = np.where(by_class["Base Value"] > 0,
                                            by_class["P&L Impact"] / by_class["Base Value"] * 100, 0.0)
    return {
        "positions": merged,
        "by_asset_class": by_class.sort_values("P&L Impact").reset_index(drop=True),
        "base_value": total,
        "stressed_value": float(merged["Stressed Value"].sum()),
        "pnl": pnl,
        "return_pct": pnl / total * 100,
        "loss_pct": max(0.0, -pnl / total * 100),
    }



def calculate_historical_crisis_replay(holdings: pd.DataFrame, asset_returns: pd.DataFrame) -> dict:
    """Replay supplied historical daily asset returns against current static portfolio weights."""
    base = normalize_holdings(holdings)
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("Historical asset returns must be a non-empty DataFrame.")
    frame = asset_returns.copy()
    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        if frame["Date"].isna().any() or frame["Date"].duplicated().any():
            raise ValueError("Historical replay dates must be valid and unique.")
        frame = frame.set_index("Date")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Historical replay requires a Date column or DatetimeIndex.")
    if frame.index.has_duplicates:
        raise ValueError("Historical replay dates must be unique.")
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    if frame.columns.has_duplicates:
        raise ValueError("Historical return ticker columns must be unique.")
    tickers = base["Ticker"].tolist()
    missing = set(tickers) - set(frame.columns)
    if missing:
        raise ValueError("Missing historical returns for: " + ", ".join(sorted(missing)))
    aligned = frame[tickers].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(aligned) < 2:
        raise ValueError("At least two complete historical return observations are required.")
    if (aligned <= -1).any().any():
        raise ValueError("Historical returns must be greater than -100%.")
    weights = base.set_index("Ticker").loc[tickers, "Market Value"]
    weights = weights / weights.sum()
    portfolio_returns = aligned.dot(weights)
    wealth = (1.0 + portfolio_returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    worst_date = portfolio_returns.idxmin()
    result = pd.DataFrame({
        "Portfolio Return %": portfolio_returns * 100.0,
        "Growth of 1": wealth,
        "Drawdown %": drawdown * 100.0,
    })
    return {
        "daily": result,
        "observations": int(len(result)),
        "total_return_pct": float((wealth.iloc[-1] - 1.0) * 100.0),
        "annualized_volatility_pct": float(portfolio_returns.std(ddof=1) * np.sqrt(252.0) * 100.0),
        "max_drawdown_pct": float(drawdown.min() * 100.0),
        "worst_day_pct": float(portfolio_returns.loc[worst_date] * 100.0),
        "worst_day_date": worst_date,
        "best_day_pct": float(portfolio_returns.max() * 100.0),
    }

def multi_asset_stress_page():
    st.title("MULTI-ASSET STRESS TESTING")
    st.caption("Transparent linear shock analysis by asset class. Enter your own holdings and scenario assumptions; no market shock is fabricated.")
    sample_holdings = pd.DataFrame([
        {"Ticker": "BBCA.JK", "Asset Class": "IDX Equity", "Market Value": 40000000.0},
        {"Ticker": "SPY", "Asset Class": "Global Equity", "Market Value": 30000000.0},
        {"Ticker": "TLT", "Asset Class": "Government Bonds", "Market Value": 20000000.0},
        {"Ticker": "GLD", "Asset Class": "Gold", "Market Value": 10000000.0},
    ])
    sample_shocks = pd.DataFrame([
        {"Asset Class": "IDX Equity", "Shock %": -20.0},
        {"Asset Class": "Global Equity", "Shock %": -15.0},
        {"Asset Class": "Government Bonds", "Shock %": -5.0},
        {"Asset Class": "Gold", "Shock %": 8.0},
    ])
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Portfolio holdings")
        uploaded = st.file_uploader("Upload holdings CSV", type=["csv"], key="stress_holdings_csv")
        holdings_raw = pd.read_csv(uploaded) if uploaded is not None else sample_holdings
        holdings_edit = st.data_editor(holdings_raw, num_rows="dynamic", use_container_width=True, key="stress_holdings_editor")
        st.download_button("DOWNLOAD HOLDINGS TEMPLATE", sample_holdings.to_csv(index=False).encode(), "ulil_stress_holdings_template.csv", "text/csv")
    with right:
        st.subheader("Scenario shock matrix")
        shocks_edit = st.data_editor(sample_shocks, num_rows="dynamic", use_container_width=True, key="stress_shock_editor")
        st.download_button("DOWNLOAD SHOCK TEMPLATE", sample_shocks.to_csv(index=False).encode(), "ulil_stress_shock_template.csv", "text/csv")
        st.caption("Shock % is applied directly to each asset class market value. Negative = loss; positive = gain.")
    if st.button("RUN PORTFOLIO STRESS TEST", type="primary", use_container_width=True):
        try:
            result = calculate_portfolio_stress(holdings_edit, shocks_edit)
            st.session_state["ulil_stress_result"] = result
            st.session_state["ulil_stress_error"] = None
        except (ValueError, TypeError) as exc:
            st.session_state["ulil_stress_error"] = str(exc)
            st.session_state.pop("ulil_stress_result", None)
    if st.session_state.get("ulil_stress_error"):
        st.error(st.session_state["ulil_stress_error"])
    result = st.session_state.get("ulil_stress_result")
    if result:
        a, b, c, d = st.columns(4)
        a.metric("BASE PORTFOLIO", f'{result["base_value"]:,.0f}')
        b.metric("STRESSED VALUE", f'{result["stressed_value"]:,.0f}')
        c.metric("SCENARIO P&L", f'{result["pnl"]:+,.0f}', f'{result["return_pct"]:+.2f}%')
        d.metric("DOWNSIDE LOSS", f'{result["loss_pct"]:.2f}%')
        positions = result["positions"]
        st.subheader("Asset-class risk contribution")
        st.dataframe(result["by_asset_class"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT ASSET-CLASS SUMMARY", result["by_asset_class"].to_csv(index=False).encode(), "ulil_stress_asset_class_summary.csv", "text/csv")
        st.subheader("Position-level impact")
        st.dataframe(positions, use_container_width=True, hide_index=True)
        fig = px.bar(positions, x="Ticker", y="P&L Impact", color="Asset Class", title="Scenario P&L contribution by position")
        fig.update_layout(template="plotly_dark", paper_bgcolor="#080d13", plot_bgcolor="#080d13")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("EXPORT STRESS RESULTS CSV", positions.to_csv(index=False).encode(), "ulil_portfolio_stress_results.csv", "text/csv")

    st.divider()
    st.subheader("MULTI-SCENARIO PORTFOLIO COMPARISON")
    st.caption("Compare several named stress paths against the same holdings. Every scenario must specify a shock for each asset class.")
    scenario_template = pd.DataFrame([
        {"Scenario":"Risk-off", "Asset Class":"IDX Equity", "Shock %":-30.0},
        {"Scenario":"Risk-off", "Asset Class":"Global Equity", "Shock %":-25.0},
        {"Scenario":"Risk-off", "Asset Class":"Government Bonds", "Shock %":-4.0},
        {"Scenario":"Risk-off", "Asset Class":"Gold", "Shock %":5.0},
        {"Scenario":"Inflation shock", "Asset Class":"IDX Equity", "Shock %":-12.0},
        {"Scenario":"Inflation shock", "Asset Class":"Global Equity", "Shock %":-15.0},
        {"Scenario":"Inflation shock", "Asset Class":"Government Bonds", "Shock %":-18.0},
        {"Scenario":"Inflation shock", "Asset Class":"Gold", "Shock %":12.0},
    ])
    scenario_edit = st.data_editor(scenario_template, num_rows="dynamic", use_container_width=True, key="stress_scenario_matrix")
    if st.button("COMPARE ALL SCENARIOS", type="primary", key="stress_compare_scenarios"):
        try:
            comparison = compare_portfolio_scenarios(holdings_edit, scenario_edit)
            st.session_state["ulil_stress_scenario_comparison"] = comparison
            st.session_state.pop("ulil_stress_scenario_error", None)
        except (ValueError, TypeError) as exc:
            st.session_state["ulil_stress_scenario_error"] = str(exc)
            st.session_state.pop("ulil_stress_scenario_comparison", None)
    if st.session_state.get("ulil_stress_scenario_error"):
        st.error(st.session_state["ulil_stress_scenario_error"])
    comparison = st.session_state.get("ulil_stress_scenario_comparison")
    if comparison:
        worst = comparison["summary"].iloc[0]
        x1, x2, x3 = st.columns(3)
        x1.metric("SCENARIOS COMPARED", comparison["scenario_count"])
        x2.metric("WORST SCENARIO", comparison["worst_scenario"])
        x3.metric("WORST PORTFOLIO RETURN", f'{worst["Portfolio Return %"]:+.2f}%')
        st.dataframe(comparison["summary"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT SCENARIO COMPARISON", comparison["summary"].to_csv(index=False).encode(), "ulil_stress_scenario_comparison.csv", "text/csv")
        chosen = st.selectbox("Scenario detail", list(comparison["details"]), key="stress_scenario_detail")
        st.dataframe(comparison["details"][chosen]["by_asset_class"], use_container_width=True, hide_index=True)


    st.divider()
    st.subheader("HISTORICAL CRISIS REPLAY")
    st.caption("Replay actual historical daily asset returns against current portfolio weights. Upload decimal returns (0.01 = +1%) with Date and one column per holding ticker.")
    replay_file = st.file_uploader("Historical returns CSV", type=["csv"], key="ulil_crisis_replay_csv")
    if replay_file is not None and st.button("RUN HISTORICAL CRISIS REPLAY", type="primary", key="ulil_run_crisis_replay"):
        try:
            replay = calculate_historical_crisis_replay(holdings_edit, pd.read_csv(replay_file))
            st.session_state["ulil_crisis_replay_result"] = replay
            st.session_state.pop("ulil_crisis_replay_error", None)
        except (ValueError, TypeError) as exc:
            st.session_state["ulil_crisis_replay_error"] = str(exc)
            st.session_state.pop("ulil_crisis_replay_result", None)
    if st.session_state.get("ulil_crisis_replay_error"):
        st.error(st.session_state["ulil_crisis_replay_error"])
    replay = st.session_state.get("ulil_crisis_replay_result")
    if replay:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("REPLAY TOTAL RETURN", f'{replay["total_return_pct"]:+.2f}%')
        q2.metric("MAX DRAWDOWN", f'{replay["max_drawdown_pct"]:.2f}%')
        q3.metric("WORST DAY", f'{replay["worst_day_pct"]:.2f}%', str(replay["worst_day_date"].date()))
        q4.metric("ANNUALIZED VOL.", f'{replay["annualized_volatility_pct"]:.2f}%')
        st.line_chart(replay["daily"][["Growth of 1"]])
        st.area_chart(replay["daily"][["Drawdown %"]])
        st.dataframe(replay["daily"], use_container_width=True)
        st.download_button("EXPORT CRISIS REPLAY", replay["daily"].to_csv(index=True).encode(), "ulil_historical_crisis_replay.csv", "text/csv")

    st.warning("Model limits: linear percentage shocks only. No option convexity/Greeks, FX translation, cross-asset contagion, liquidity haircuts, funding, taxes, leverage, short positions, or dynamic rebalancing. Illustrative default holdings are examples only; replace them with actual portfolio values.")


def compare_portfolio_scenarios(holdings: pd.DataFrame, scenarios: pd.DataFrame) -> dict:
    """Run a set of named asset-class shock scenarios against the same holdings."""
    required = {"Scenario", "Asset Class", "Shock %"}
    if not isinstance(scenarios, pd.DataFrame) or not required.issubset(scenarios.columns):
        raise ValueError("scenarios must contain Scenario, Asset Class and Shock %")
    frame = scenarios[list(required)].copy()
    frame["Scenario"] = frame["Scenario"].astype(str).str.strip()
    if frame.empty or frame["Scenario"].eq("").any():
        raise ValueError("At least one named scenario is required.")
    if frame.duplicated(["Scenario", "Asset Class"]).any():
        raise ValueError("Each scenario may define only one shock per asset class.")
    base = normalize_holdings(holdings)
    required_classes = set(base["Asset Class"])
    detail = {}
    rows = []
    for name, group in frame.groupby("Scenario", sort=False):
        shock_frame = group[["Asset Class", "Shock %"]].copy()
        missing = required_classes - set(shock_frame["Asset Class"].astype(str))
        if missing:
            raise ValueError(f"Scenario '{name}' is missing shocks for: " + ", ".join(sorted(missing)))
        result = calculate_portfolio_stress(base, shock_frame)
        detail[name] = result
        rows.append({
            "Scenario": name,
            "Portfolio P&L": result["pnl"],
            "Portfolio Return %": result["return_pct"],
            "Stressed Value": result["stressed_value"],
            "Downside Loss %": result["loss_pct"],
            "Worst Asset Class": result["by_asset_class"].iloc[0]["Asset Class"],
        })
    summary = pd.DataFrame(rows).sort_values("Portfolio Return %").reset_index(drop=True)
    return {
        "summary": summary,
        "details": detail,
        "worst_scenario": str(summary.iloc[0]["Scenario"]),
        "scenario_count": len(summary),
    }

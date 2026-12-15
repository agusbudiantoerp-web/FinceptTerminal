from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

try:
    from .concentration_hhi_limits import evaluate_hhi_limits
except ImportError:  # Streamlit direct-script execution
    from concentration_hhi_limits import evaluate_hhi_limits

try:
    from .concentration_stress import calculate_concentration_stress
except ImportError:  # Streamlit direct-script execution
    from concentration_stress import calculate_concentration_stress


def normalize_holdings(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"Date", "Symbol", "Market Value"}
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Holdings harus berupa DataFrame yang tidak kosong.")
    if frame.columns.has_duplicates:
        raise ValueError("Kolom holdings tidak boleh duplikat.")
    if not required.issubset(frame.columns):
        raise ValueError("Holdings CSV wajib memuat Date, Symbol, Market Value.")
    data = frame.copy()
    if data[["Date", "Symbol"]].isna().any().any():
        raise ValueError("Tanggal dan Symbol harus valid serta tidak boleh kosong.")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    data["Symbol"] = data["Symbol"].astype(str).str.strip().str.upper()
    if data["Market Value"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Market Value tidak boleh berisi nilai boolean.")
    data["Market Value"] = pd.to_numeric(data["Market Value"], errors="coerce")
    if data["Date"].isna().any() or data["Symbol"].eq("").any():
        raise ValueError("Tanggal dan Symbol harus valid serta tidak boleh kosong.")
    values = data["Market Value"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Market Value harus finite dan lebih besar dari nol.")
    for optional in ("Sector", "Industry", "Issuer", "Account", "Currency"):
        if optional not in data:
            data[optional] = "UNCLASSIFIED"
        data[optional] = data[optional].fillna("UNCLASSIFIED").astype(str).str.strip()
        data.loc[data[optional].eq(""), optional] = "UNCLASSIFIED"
        if optional == "Currency":
            data[optional] = data[optional].str.upper()
    if data.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Duplikasi Symbol pada tanggal yang sama. Konsolidasikan posisi terlebih dahulu.")
    data = data.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    return data


def _entropy_metrics(group: pd.DataFrame) -> tuple[float, float]:
    """Return entropy-equivalent group count and normalized Shannon entropy."""
    weights = group["Weight"].to_numpy(dtype=float)
    weights = weights[weights > 0]
    if not len(weights) or not np.isfinite(weights).all():
        raise ValueError("Entropy requires finite positive group weights.")
    entropy = float(-np.sum(weights * np.log(weights)))
    effective_count = float(np.exp(entropy))
    normalized_entropy = float(entropy / np.log(len(weights))) if len(weights) > 1 else 0.0
    if not np.isfinite([entropy, effective_count, normalized_entropy]).all():
        raise ValueError("Diversification entropy calculation produced non-finite values.")
    return effective_count, min(1.0, max(0.0, normalized_entropy))


def calculate_concentration(frame: pd.DataFrame) -> dict:
    data = normalize_holdings(frame)
    snapshot_date = data["Date"].max()
    snapshot = data.loc[data["Date"].eq(snapshot_date)].copy()
    currencies = sorted(snapshot["Currency"].unique().tolist())
    if len(currencies) != 1:
        raise ValueError(
            "Snapshot memuat beberapa mata uang. Konversikan seluruh Market Value "
            "ke satu mata uang dasar sebelum menghitung konsentrasi."
        )
    currency = currencies[0]
    total = float(snapshot["Market Value"].sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Total portfolio market value harus positif.")
    snapshot["Weight"] = snapshot["Market Value"] / total
    snapshot["Weight %"] = snapshot["Weight"] * 100
    if not np.isfinite(snapshot[["Weight", "Weight %"]].to_numpy(dtype=float)).all():
        raise ValueError("Portfolio weight calculation overflowed.")
    snapshot = snapshot.sort_values("Weight", ascending=False).reset_index(drop=True)
    hhi = float(np.square(snapshot["Weight"]).sum() * 10000)
    squared_weight_sum = float(np.square(snapshot["Weight"]).sum())
    if not np.isfinite([hhi, squared_weight_sum]).all() or squared_weight_sum <= 0:
        raise ValueError("Concentration metrics are not finite.")
    effective = float(1.0 / squared_weight_sum)
    snapshot["Cumulative Weight %"] = snapshot["Weight"].cumsum() * 100
    # Exact additive decomposition: each position contributes w_i^2 to HHI.
    snapshot["HHI Contribution"] = np.square(snapshot["Weight"]) * 10000
    snapshot["HHI Contribution %"] = (
        snapshot["HHI Contribution"] / hhi * 100 if hhi > 0 else 0.0
    )
    snapshot["Cumulative HHI Contribution"] = snapshot["HHI Contribution"].cumsum()
    if not np.isfinite(snapshot[["HHI Contribution", "HHI Contribution %", "Cumulative HHI Contribution"]].to_numpy(dtype=float)).all():
        raise ValueError("Position-level HHI contribution calculation produced non-finite values.")
    if not np.isclose(float(snapshot["HHI Contribution"].sum()), hhi, atol=1e-8):
        raise ValueError("Position-level HHI contributions do not reconcile to portfolio HHI.")
    if not np.isfinite(effective) or effective <= 0:
        raise ValueError("Effective holdings calculation overflowed.")

    def aggregate(column: str) -> pd.DataFrame:
        grouped = snapshot.groupby(column, dropna=False, as_index=False).agg(
            Market_Value=("Market Value", "sum"),
            Weight=("Weight", "sum"),
            Holdings=("Symbol", "count"),
        )
        if not np.isfinite(grouped[["Market_Value", "Weight"]].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} concentration aggregation overflowed.")
        grouped["Weight %"] = grouped["Weight"] * 100
        if not np.isfinite(grouped["Weight %"].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} weight calculation overflowed.")
        return grouped.sort_values("Weight", ascending=False).reset_index(drop=True)

    sector = aggregate("Sector")
    industry = aggregate("Industry")
    issuer = aggregate("Issuer")
    account = aggregate("Account")
    top5 = float(snapshot.head(5)["Weight"].sum())
    top10 = float(snapshot.head(10)["Weight"].sum())
    group_weight_totals = [float(group["Weight"].sum()) for group in (sector, industry, issuer, account)]
    if not np.isfinite([top5, top10, *group_weight_totals]).all():
        raise ValueError("Top holdings or classification concentration aggregation overflowed.")
    if not np.isclose(float(snapshot["Weight"].sum()), 1.0, atol=1e-10):
        raise ValueError("Position weights do not reconcile to 100%.")
    if any(not np.isclose(value, 1.0, atol=1e-10) for value in group_weight_totals):
        raise ValueError("Sector, industry and issuer weights must each reconcile to 100%.")
    if top5 < -1e-12 or top10 < top5 - 1e-12 or top10 > 1.0 + 1e-10:
        raise ValueError("Top-five and top-ten concentration metrics failed reconciliation.")
    minimum_hhi = 10000.0 / len(snapshot)
    if hhi < minimum_hhi - 1e-7 or hhi > 10000.0 + 1e-7:
        raise ValueError("HHI is outside the mathematically valid range for this portfolio.")
    sector_hhi = float(np.square(sector["Weight"]).sum() * 10000)
    industry_hhi = float(np.square(industry["Weight"]).sum() * 10000)
    issuer_hhi = float(np.square(issuer["Weight"]).sum() * 10000)
    account_hhi = float(np.square(account["Weight"]).sum() * 10000)
    sector_entropy_count, sector_entropy = _entropy_metrics(sector)
    industry_entropy_count, industry_entropy = _entropy_metrics(industry)
    issuer_entropy_count, issuer_entropy = _entropy_metrics(issuer)
    account_entropy_count, account_entropy = _entropy_metrics(account)
    if not np.isfinite([sector_hhi, industry_hhi, issuer_hhi, account_hhi]).all():
        raise ValueError("Classification HHI calculation produced non-finite values.")
    return {
        "snapshot_date": snapshot_date,
        "currency": currency,
        "total_market_value": total,
        "holdings_count": int(len(snapshot)),
        "hhi": hhi,
        "effective_holdings": effective,
        "top1_weight": float(snapshot.head(1)["Weight"].sum()),
        "top3_weight": float(snapshot.head(3)["Weight"].sum()),
        "top5_weight": top5,
        "top10_weight": top10,
        "sector_hhi": sector_hhi,
        "industry_hhi": industry_hhi,
        "issuer_hhi": issuer_hhi,
        "account_hhi": account_hhi,
        "sector_entropy_effective_count": sector_entropy_count,
        "industry_entropy_effective_count": industry_entropy_count,
        "issuer_entropy_effective_count": issuer_entropy_count,
        "account_entropy_effective_count": account_entropy_count,
        "sector_normalized_entropy": sector_entropy,
        "industry_normalized_entropy": industry_entropy,
        "issuer_normalized_entropy": issuer_entropy,
        "account_normalized_entropy": account_entropy,
        "holdings": snapshot,
        "sector": sector,
        "industry": industry,
        "issuer": issuer,
        "account": account,
    }



def evaluate_concentration_limits(result: dict, limits: dict[str, float]) -> pd.DataFrame:
    """Compare observed portfolio concentration with explicit user-defined limits (%)."""
    if not isinstance(result, dict) or not isinstance(limits, dict) or not limits:
        raise ValueError("Concentration result and non-empty limits mapping are required.")
    allowed = {"top1_weight", "top5_weight", "top10_weight", "sector", "industry", "issuer", "account"}
    unknown = set(limits) - allowed
    if unknown:
        raise ValueError("Unknown concentration limit keys: " + ", ".join(sorted(unknown)))
    rows = []
    for key, raw_limit in limits.items():
        if isinstance(raw_limit, (bool, np.bool_)):
            raise ValueError(f"Limit for {key} must be numeric, not boolean.")
        try:
            limit = float(raw_limit)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Limit for {key} must be numeric.") from exc
        if not np.isfinite(limit) or not 0 <= limit <= 100:
            raise ValueError(f"Limit for {key} must be finite and between 0 and 100 percent.")
        if key in {"top1_weight", "top5_weight", "top10_weight"}:
            observed = float(result[key]) * 100.0
            label = {"top1_weight": "Top 1 holding", "top5_weight": "Top 5 holdings",
                     "top10_weight": "Top 10 holdings"}[key]
            largest = label
        else:
            groups = result[key]
            if not isinstance(groups, pd.DataFrame) or groups.empty or "Weight %" not in groups:
                raise ValueError(f"Missing concentration group data for {key}.")
            observed_row = groups.sort_values("Weight %", ascending=False).iloc[0]
            observed = float(observed_row["Weight %"])
            group_column = {"sector": "Sector", "industry": "Industry",
                            "issuer": "Issuer", "account": "Account"}[key]
            largest = str(observed_row[group_column])
            label = f"Maximum {key.title()} weight"
        if not np.isfinite(observed) or observed < 0 or observed > 100 + 1e-8:
            raise ValueError(f"Observed concentration for {key} is outside 0–100 percent.")
        headroom = limit - observed
        rows.append({"Metric": label, "Observed %": observed, "Limit %": limit,
                     "Headroom (pp)": headroom, "Largest Group": largest,
                     "Status": "BREACH" if headroom < -1e-9 else "WITHIN LIMIT"})
    return pd.DataFrame(rows)


def evaluate_concentration_history_limits(
    frame: pd.DataFrame, limits: dict[str, float]
) -> pd.DataFrame:
    """Evaluate operator-defined concentration limits independently on every dated snapshot."""
    data = normalize_holdings(frame)
    rows = []
    for snapshot_date, group in data.groupby("Date", sort=True):
        metrics = calculate_concentration(group)
        report = evaluate_concentration_limits(metrics, limits)
        report.insert(0, "Snapshot Date", snapshot_date)
        report.insert(1, "Currency", metrics["currency"])
        rows.append(report)
    if not rows:
        raise ValueError("No dated portfolio snapshots are available for limit monitoring.")
    history_report = pd.concat(rows, ignore_index=True)
    numeric = history_report[["Observed %", "Limit %", "Headroom (pp)"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Historical concentration limit report contains non-finite values.")
    return history_report



def calculate_concentration_deleveraging(
    result: dict, limits: dict[str, float]
) -> pd.DataFrame:
    """Quantify dilution capital or diversified reallocation needed to meet limits.

    Reallocation assumes proceeds remain inside the portfolio and are moved to
    exposures outside the measured group. External capital is assumed to be
    invested outside that group. Neither scenario is an execution instruction.
    """
    if not isinstance(result, dict) or not isinstance(limits, dict) or not limits:
        raise ValueError("Concentration result and non-empty limits mapping are required.")
    allowed = {"top1_weight", "top5_weight", "top10_weight", "sector", "industry", "issuer", "account"}
    unknown = set(limits) - allowed
    if unknown:
        raise ValueError("Unknown concentration limit keys: " + ", ".join(sorted(unknown)))
    total = float(result.get("total_market_value", np.nan))
    currency = str(result.get("currency", ""))
    if not np.isfinite(total) or total <= 0 or not currency:
        raise ValueError("A finite positive portfolio value and base currency are required.")
    holdings = result.get("holdings")
    if not isinstance(holdings, pd.DataFrame) or holdings.empty or not {"Symbol", "Market Value"}.issubset(holdings):
        raise ValueError("Position-level holdings are required for dilution analysis.")
    rows = []
    group_columns = {"sector": "Sector", "industry": "Industry", "issuer": "Issuer", "account": "Account"}
    for key, raw_limit in limits.items():
        if isinstance(raw_limit, (bool, np.bool_)):
            raise ValueError(f"Limit for {key} must be numeric, not boolean.")
        try:
            target_pct = float(raw_limit)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Limit for {key} must be numeric.") from exc
        if not np.isfinite(target_pct) or not 0 <= target_pct <= 100:
            raise ValueError(f"Limit for {key} must be finite and between 0 and 100 percent.")
        if key in {"top1_weight", "top5_weight", "top10_weight"}:
            count = {"top1_weight": 1, "top5_weight": 5, "top10_weight": 10}[key]
            selected = holdings.sort_values("Market Value", ascending=False).head(count)
            group_name = f"Top {count} holdings"
            metric_name = group_name
        else:
            column = group_columns[key]
            groups = result.get(key)
            if not isinstance(groups, pd.DataFrame) or groups.empty or not {"Weight %", column}.issubset(groups):
                raise ValueError(f"Missing concentration group data for {key}.")
            largest = groups.sort_values("Weight %", ascending=False).iloc[0]
            group_name = str(largest[column])
            selected = holdings.loc[holdings[column].astype(str).eq(group_name)]
            metric_name = f"Maximum {key.title()} weight"
        exposure = float(pd.to_numeric(selected["Market Value"], errors="coerce").sum())
        if not np.isfinite(exposure) or exposure < 0 or exposure > total + max(1e-8, total * 1e-10):
            raise ValueError(f"Measured exposure for {key} is invalid.")
        target = target_pct / 100.0
        current_pct = exposure / total * 100.0
        breach = current_pct > target_pct + 1e-9
        reallocation = max(0.0, exposure - target * total)
        injection = (
            np.nan if target == 0 and exposure > 0
            else max(0.0, exposure / target - total) if target > 0
            else 0.0
        )
        rows.append({
            "Metric": metric_name,
            "Largest Group": group_name,
            "Current Exposure": exposure,
            "Current Weight %": current_pct,
            "Target Limit %": target_pct,
            "Required Reallocation": reallocation,
            "Required External Capital": injection,
            "Currency": currency,
            "Status": "BREACH" if breach else "WITHIN LIMIT",
            "Assumption": "Reallocate within portfolio / invest new capital outside measured group",
        })
    return pd.DataFrame(rows)



def portfolio_concentration_page() -> None:
    st.title("PORTFOLIO CONCENTRATION INTELLIGENCE")
    st.caption("Position, issuer, sector, industry and account concentration using actual user-supplied market values. Latest snapshot date is analyzed.")
    template = pd.DataFrame(columns=["Date", "Symbol", "Market Value", "Sector", "Industry", "Issuer", "Account", "Currency"])
    st.download_button("DOWNLOAD HOLDINGS TEMPLATE", template.to_csv(index=False).encode(), "ulil_portfolio_holdings_template.csv", "text/csv")
    upload = st.file_uploader("Upload holdings snapshots CSV", type=["csv"], key="ulil_concentration_holdings")
    if upload is None:
        st.info("Required: Date, Symbol, Market Value. Sector, Industry, Issuer, Account and Currency are optional classification fields.")
        return
    try:
        holdings_frame = pd.read_csv(upload)
        result = calculate_concentration(holdings_frame)
        history = calculate_concentration_history(holdings_frame)
    except (ValueError, KeyError, TypeError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return
    a, b, c, d = st.columns(4)
    a.metric("HOLDINGS", f'{result["holdings_count"]:,}')
    b.metric("HHI", f'{result["hhi"]:.0f}', "0–10,000 scale")
    c.metric("EFFECTIVE HOLDINGS", f'{result["effective_holdings"]:.1f}')
    d.metric("TOP 10 WEIGHT", f'{result["top10_weight"]:.2%}')
    st.caption(f'Snapshot: {result["snapshot_date"].date()} · Total market value: {result["total_market_value"]:,.2f} {result["currency"]}')
    st.subheader("Historical concentration trend")
    st.caption("Each date is calculated independently. Market values are not compared across currencies.")
    st.line_chart(history.set_index("Snapshot Date")[["HHI", "Sector HHI", "Industry HHI", "Issuer HHI", "Account HHI"]])
    if len(history) > 1:
        latest = history.iloc[-1]
        trend_cols = st.columns(3)
        trend_cols[0].metric("LATEST HHI CHANGE", f'{latest["HHI Change"]:+.2f}', latest["Concentration Trend"])
        trend_cols[1].metric("TOP 5 CHANGE", f'{latest["Top 5 Change (pp)"]:+.2f} pp')
        trend_cols[2].metric("EFFECTIVE HOLDINGS CHANGE", f'{latest["Effective Holdings Change"]:+.2f}')
        st.line_chart(history.set_index("Snapshot Date")[["Top 1 %", "Top 5 %", "Top 10 %"]])
    else:
        st.info("Tambahkan snapshot bertanggal lain untuk mengaktifkan analisis perubahan antarperiode.")
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button(
        "EXPORT FULL CONCENTRATION HISTORY CSV",
        history.to_csv(index=False).encode(),
        "ulil_portfolio_concentration_history.csv",
        "text/csv",
    )
    st.subheader("Diversification breadth (Shannon entropy)")
    st.caption("Entropy-equivalent counts complement HHI: they describe the effective number of equally weighted groups. Normalized entropy ranges from 0 (fully concentrated) to 1 (evenly distributed).")
    entropy_cols = st.columns(4)
    for column, label, key, normalized_key in zip(
        entropy_cols,
        ["SECTORS", "INDUSTRIES", "ISSUERS", "ACCOUNTS"],
        ["sector_entropy_effective_count", "industry_entropy_effective_count", "issuer_entropy_effective_count", "account_entropy_effective_count"],
        ["sector_normalized_entropy", "industry_normalized_entropy", "issuer_normalized_entropy", "account_normalized_entropy"],
    ):
        column.metric(label, f'{result[key]:.2f}', f'{result[normalized_key]:.1%} normalized entropy')

    st.subheader("Concentration risk limits & breach monitor")
    st.caption("Limits are configurable monitoring thresholds supplied by the operator. Breaches are alerts only; no orders are blocked or executed.")
    with st.expander("Configure portfolio concentration limits", expanded=True):
        limit_cols = st.columns(4)
        limit_defaults = [
            ("top1_weight", "Maximum top 1 (%)", 20.0),
            ("top5_weight", "Maximum top 5 (%)", 60.0),
            ("top10_weight", "Maximum top 10 (%)", 80.0),
            ("sector", "Maximum sector (%)", 35.0),
            ("industry", "Maximum industry (%)", 25.0),
            ("issuer", "Maximum issuer (%)", 20.0),
            ("account", "Maximum account (%)", 60.0),
        ]
        configured_limits = {}
        for index, (key, label, default) in enumerate(limit_defaults):
            configured_limits[key] = limit_cols[index % 4].number_input(
                label, min_value=0.0, max_value=100.0, value=default, step=1.0,
                key=f"ulil_concentration_limit_{key}")
    limit_report = evaluate_concentration_limits(result, configured_limits)
    st.subheader("HHI concentration risk thresholds")
    st.caption("Separate HHI limits use the 0–10,000 scale; these thresholds complement, not replace, percentage-weight limits.")
    hhi_cols = st.columns(5)
    hhi_groups = [("portfolio", "Portfolio", 1800.0), ("sector", "Sector", 2500.0), ("industry", "Industry", 3000.0), ("issuer", "Issuer", 2000.0), ("account", "Account", 5000.0)]
    hhi_limits = {}
    for index, (group, label, default) in enumerate(hhi_groups):
        hhi_limits[group] = hhi_cols[index].number_input(
            f"Maximum {label} HHI", min_value=0.0, max_value=10000.0,
            value=default, step=50.0, key=f"ulil_hhi_limit_{group}")
    hhi_report = evaluate_hhi_limits(result, hhi_limits)
    hhi_breaches = int(hhi_report["Status"].eq("BREACH").sum())
    st.metric("HHI LIMIT MONITOR", "BREACH" if hhi_breaches else "WITHIN LIMIT", f"{hhi_breaches} breaches")
    st.dataframe(hhi_report, use_container_width=True, hide_index=True)
    st.download_button("EXPORT HHI LIMIT AUDIT", hhi_report.to_csv(index=False).encode(),
                       "ulil_hhi_concentration_limit_audit.csv", "text/csv")
    breach_count = int(limit_report["Status"].eq("BREACH").sum())
    status_col, breach_col = st.columns(2)
    status_col.metric("LIMIT MONITOR", "BREACH" if breach_count else "WITHIN LIMIT")
    breach_col.metric("LIMIT BREACHES", breach_count)
    if breach_count:
        st.warning("Satu atau lebih konsentrasi melampaui limit yang dikonfigurasi.")
    else:
        st.success("Seluruh metrik konsentrasi berada dalam limit yang dikonfigurasi.")
    st.dataframe(limit_report, use_container_width=True, hide_index=True)
    st.download_button("EXPORT CONCENTRATION LIMIT AUDIT", limit_report.to_csv(index=False).encode(),
                       "ulil_concentration_limit_audit.csv", "text/csv")
    historical_limit_report = evaluate_concentration_history_limits(holdings_frame, configured_limits)
    st.subheader("Historical concentration limit surveillance")
    st.caption("Each dated snapshot is tested independently against the same operator-defined limits; no breach is carried forward or inferred between reporting dates.")
    historical_breaches = int(historical_limit_report["Status"].eq("BREACH").sum())
    hist_a, hist_b, hist_c = st.columns(3)
    hist_a.metric("SNAPSHOTS TESTED", f'{historical_limit_report["Snapshot Date"].nunique():,}')
    hist_b.metric("HISTORICAL TESTS", f'{len(historical_limit_report):,}')
    hist_c.metric("HISTORICAL BREACHES", f'{historical_breaches:,}')
    st.dataframe(historical_limit_report, use_container_width=True, hide_index=True)
    st.download_button("EXPORT HISTORICAL LIMIT SURVEILLANCE CSV",
                       historical_limit_report.to_csv(index=False).encode(),
                       "ulil_historical_concentration_limit_surveillance.csv", "text/csv")

    st.subheader("Concentration remediation & capital dilution")
    st.caption("Quantifies the amount to reallocate away from the measured exposure while keeping proceeds inside the portfolio, or the new capital required if invested outside that exposure. Indicative sizing only; no trades or funding actions are created.")
    remediation = calculate_concentration_deleveraging(result, configured_limits)
    st.dataframe(remediation, use_container_width=True, hide_index=True)
    st.download_button("EXPORT CONCENTRATION REMEDIATION PLAN CSV",
                       remediation.to_csv(index=False).encode(),
                       "ulil_concentration_remediation_plan.csv", "text/csv")

    st.subheader("Concentration-driven portfolio stress scenarios")
    st.caption("Apply signed shocks by sector, industry, issuer and/or account. Multiple dimensions are added at position level and capped at a total -100% shock; dimension-level rows are isolated sensitivities and can overlap.")
    with st.expander("Configure deterministic stress shocks", expanded=False):
        stress_cols = st.columns(4)
        stress_dimensions = [
            ("sector", "Sector shock (%)"),
            ("industry", "Industry shock (%)"),
            ("issuer", "Issuer shock (%)"),
            ("account", "Account shock (%)"),
        ]
        stress_shocks = {}
        for index, (dimension, label) in enumerate(stress_dimensions):
            stress_shocks[dimension] = stress_cols[index].number_input(
                label, min_value=-100.0, max_value=100.0, value=0.0, step=5.0,
                key=f"ulil_concentration_stress_{dimension}")
        selected_shocks = {key: value for key, value in stress_shocks.items() if value != 0.0}
        if not selected_shocks:
            st.info("Set at least one non-zero group shock to run the scenario.")
        else:
            stress_positions, stress_summary = calculate_concentration_stress(
                result["holdings"], selected_shocks,
                total_market_value=result["total_market_value"])
            stress_a, stress_b, stress_c, stress_d = st.columns(4)
            stress_a.metric("SCENARIO P&L", f'{stress_summary["scenario_pnl"]:,.2f} {result["currency"]}')
            stress_b.metric("SCENARIO RETURN", f'{stress_summary["scenario_return_pct"]:+.2f}%')
            stress_c.metric("SCENARIO VALUE", f'{stress_summary["scenario_value"]:,.2f} {result["currency"]}')
            stress_d.metric("LOSS AMOUNT", f'{stress_summary["loss_amount"]:,.2f} {result["currency"]}')
            st.caption("Position-level impact is the additive portfolio bridge. Dimension-level impact rows are isolated views and must not be summed when dimensions overlap.")
            st.dataframe(stress_positions, use_container_width=True, hide_index=True)
            st.download_button(
                "EXPORT POSITION STRESS IMPACT CSV",
                stress_positions.to_csv(index=False).encode(),
                "ulil_concentration_stress_position_impact.csv", "text/csv")
            st.dataframe(stress_summary["dimension_detail"], use_container_width=True, hide_index=True)
            st.download_button(
                "EXPORT DIMENSION STRESS SENSITIVITY CSV",
                stress_summary["dimension_detail"].to_csv(index=False).encode(),
                "ulil_concentration_stress_dimension_sensitivity.csv", "text/csv")

    st.subheader("Position-level HHI contribution attribution")
    st.caption("Additive decomposition of portfolio HHI: each holding contributes weight² × 10,000. Contributions reconcile exactly to total HHI; this is concentration attribution, not standalone volatility or loss risk.")
    contribution_columns = ["Symbol", "Sector", "Issuer", "Weight %", "HHI Contribution", "HHI Contribution %", "Cumulative HHI Contribution"]
    contribution_view = result["holdings"][contribution_columns].head(30)
    st.dataframe(contribution_view, use_container_width=True, hide_index=True)
    st.download_button("EXPORT POSITION HHI ATTRIBUTION", result["holdings"][contribution_columns].to_csv(index=False).encode(), "ulil_position_hhi_attribution.csv", "text/csv")
    st.subheader("Largest positions")
    st.dataframe(result["holdings"].head(20), use_container_width=True, hide_index=True)
    tabs = st.tabs(["Sector", "Industry", "Issuer", "Account"])
    for tab, key in zip(tabs, ["sector", "industry", "issuer", "account"]):
        with tab:
            st.dataframe(result[key], use_container_width=True, hide_index=True)
            st.bar_chart(result[key].set_index(key.capitalize() if key != "issuer" else "Issuer")["Weight %"])
    st.subheader("Concentration summary")
    st.write({
        "Top 5 holdings weight": result["top5_weight"],
        "Top 10 holdings weight": result["top10_weight"],
        "Top 1 holding weight": result["top1_weight"],
        "Top 3 holdings weight": result["top3_weight"],
        "Sector HHI": result["sector_hhi"],
        "Industry HHI": result["industry_hhi"],
        "Issuer HHI": result["issuer_hhi"],
        "Account HHI": result["account_hhi"],
    })
    st.download_button("EXPORT CONCENTRATION ANALYSIS CSV", result["holdings"].to_csv(index=False).encode(), "ulil_portfolio_concentration.csv", "text/csv")
    st.caption("HHI is calculated from normalized market-value weights. Effective holdings equals 1 / sum(weight²). Results depend on issuer, account and sector classifications supplied by the user; derivatives look-through, fund-of-funds transparency and FX conversion are not inferred.")


def calculate_concentration_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate reconciled concentration metrics independently for every dated snapshot."""
    data = normalize_holdings(frame)
    rows = []
    for snapshot_date, group in data.groupby("Date", sort=True):
        metrics = calculate_concentration(group)
        rows.append({
            "Snapshot Date": snapshot_date,
            "Currency": metrics["currency"],
            "Total Market Value": metrics["total_market_value"],
            "Holdings": metrics["holdings_count"],
            "HHI": metrics["hhi"],
            "Effective Holdings": metrics["effective_holdings"],
            "Top 1 %": metrics["top1_weight"] * 100,
            "Top 3 %": metrics["top3_weight"] * 100,
            "Top 5 %": metrics["top5_weight"] * 100,
            "Top 10 %": metrics["top10_weight"] * 100,
            "Sector HHI": metrics["sector_hhi"],
            "Industry HHI": metrics["industry_hhi"],
            "Issuer HHI": metrics["issuer_hhi"],
            "Account HHI": metrics["account_hhi"],
            "Sector Entropy Effective Count": metrics["sector_entropy_effective_count"],
            "Industry Entropy Effective Count": metrics["industry_entropy_effective_count"],
            "Issuer Entropy Effective Count": metrics["issuer_entropy_effective_count"],
            "Account Entropy Effective Count": metrics["account_entropy_effective_count"],
            "Sector Normalized Entropy": metrics["sector_normalized_entropy"],
            "Industry Normalized Entropy": metrics["industry_normalized_entropy"],
            "Issuer Normalized Entropy": metrics["issuer_normalized_entropy"],
            "Account Normalized Entropy": metrics["account_normalized_entropy"],
        })
    history = pd.DataFrame(rows).sort_values("Snapshot Date").reset_index(drop=True)
    # Compare observed snapshots only; do not interpolate missing reporting dates.
    change_sources = {
        "HHI": "HHI Change",
        "Top 1 %": "Top 1 Change (pp)",
        "Top 3 %": "Top 3 Change (pp)",
        "Top 5 %": "Top 5 Change (pp)",
        "Top 10 %": "Top 10 Change (pp)",
        "Effective Holdings": "Effective Holdings Change",
        "Sector HHI": "Sector HHI Change",
        "Industry HHI": "Industry HHI Change",
        "Issuer HHI": "Issuer HHI Change",
        "Account HHI": "Account HHI Change",
    }
    for source_column, change_column in change_sources.items():
        history[change_column] = history[source_column].diff()
    history["Concentration Trend"] = np.select(
        [history["HHI Change"] > 1e-9, history["HHI Change"] < -1e-9],
        ["INCREASING", "DECREASING"],
        default="UNCHANGED",
    )
    history.loc[history.index[0], "Concentration Trend"] = "BASELINE"
    change_columns = list(change_sources.values())
    base_numeric = history.drop(columns=change_columns).select_dtypes(include=[np.number]).to_numpy(dtype=float)
    subsequent_changes = history.loc[history.index[1:], change_columns].to_numpy(dtype=float)
    if not np.isfinite(base_numeric).all() or not np.isfinite(subsequent_changes).all():
        raise ValueError("Concentration history contains non-finite metrics.")
    return history

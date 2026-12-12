from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = ["Symbol", "Position Market Value", "Asset Class", "Collateral Eligible", "Haircut %", "Initial Margin %", "Maintenance Margin %", "Concentration Group"]


def calculate_margin(
    positions: pd.DataFrame,
    concentration_threshold: float = 0.20,
    concentration_addon_pct: float = 0.05,
    stress_shock_pct: float = 0.10,
) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in positions.columns]
    if missing:
        raise ValueError("Kolom wajib tidak tersedia: " + ", ".join(missing))
    df = positions[REQUIRED].copy()
    if df.empty:
        raise ValueError("Data posisi kosong.")
    for col in ["Position Market Value", "Haircut %", "Initial Margin %", "Maintenance Margin %"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    numeric = df[["Position Market Value", "Haircut %", "Initial Margin %", "Maintenance Margin %"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Input numerik harus finite.")
    if (df["Position Market Value"] < 0).any():
        raise ValueError("Position Market Value tidak boleh negatif.")
    for col in ["Haircut %", "Initial Margin %", "Maintenance Margin %"]:
        if ((df[col] < 0) | (df[col] > 100)).any():
            raise ValueError(f"{col} harus berada pada rentang 0–100%.")
    if (df["Maintenance Margin %"] > df["Initial Margin %"]).any():
        raise ValueError("Maintenance margin tidak boleh melebihi initial margin.")
    if df["Symbol"].astype(str).str.strip().eq("").any() or df["Asset Class"].astype(str).str.strip().eq("").any():
        raise ValueError("Symbol dan Asset Class wajib diisi.")
    eligible = df["Collateral Eligible"].astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y", "eligible"})
    df["Eligible Collateral Value"] = np.where(eligible, df["Position Market Value"] * (1 - df["Haircut %"] / 100), 0.0)
    df["Initial Margin Requirement"] = df["Position Market Value"] * df["Initial Margin %"] / 100
    df["Maintenance Margin Requirement"] = df["Position Market Value"] * df["Maintenance Margin %"] / 100
    df["Stress Loss"] = df["Position Market Value"] * float(stress_shock_pct)
    if not np.isfinite([concentration_threshold, concentration_addon_pct, stress_shock_pct]).all():
        raise ValueError("Parameter stress harus finite.")
    if not 0 < concentration_threshold <= 1 or not 0 <= concentration_addon_pct <= 1 or not 0 <= stress_shock_pct <= 1:
        raise ValueError("Threshold harus (0,1], addon dan stress harus [0,1].")
    group_totals = df.groupby("Concentration Group", dropna=False)["Position Market Value"].transform("sum")
    portfolio_total = float(df["Position Market Value"].sum())
    df["Concentration Weight"] = group_totals / portfolio_total if portfolio_total else 0.0
    df["Concentration Add-on"] = np.where(
        df["Concentration Weight"] > concentration_threshold,
        df["Position Market Value"] * concentration_addon_pct,
        0.0,
    )
    df["Stressed Margin Requirement"] = df["Maintenance Margin Requirement"] + df["Stress Loss"] + df["Concentration Add-on"]
    return df


def margin_summary(result: pd.DataFrame, available_cash: float = 0.0) -> dict:
    cash = float(available_cash)
    if not np.isfinite(cash) or cash < 0:
        raise ValueError("Available cash harus finite dan tidak negatif.")
    initial = float(result["Initial Margin Requirement"].sum())
    maintenance = float(result["Maintenance Margin Requirement"].sum())
    collateral = float(result["Eligible Collateral Value"].sum())
    stressed = float(result["Stressed Margin Requirement"].sum())
    resources = cash + collateral
    return {
        "gross_exposure": float(result["Position Market Value"].sum()),
        "eligible_collateral": collateral,
        "initial_requirement": initial,
        "maintenance_requirement": maintenance,
        "stressed_requirement": stressed,
        "available_cash": cash,
        "resources": resources,
        "initial_headroom": resources - initial,
        "maintenance_headroom": resources - maintenance,
        "stress_headroom": resources - stressed,
        "margin_call": max(0.0, stressed - resources),
    }



def analyze_funding_facilities(facilities: pd.DataFrame, collateral: pd.DataFrame,
                               as_of: str | pd.Timestamp) -> dict:
    """Analyze revolving facilities, shared borrowing bases, maturity buckets and funding costs."""
    fcols = ["Facility", "Currency", "Collateral Pool", "Commitment", "Drawn",
             "Rate %", "Unused Fee %", "Maturity Date", "Covenant Metric", "Covenant Limit"]
    ccols = ["Collateral Pool", "Asset", "Market Value", "Eligible", "Haircut %", "Advance Rate %"]
    if not isinstance(facilities, pd.DataFrame) or not set(fcols).issubset(facilities.columns):
        raise ValueError("Facility schedule requires: " + ", ".join(fcols))
    if not isinstance(collateral, pd.DataFrame) or not set(ccols).issubset(collateral.columns):
        raise ValueError("Collateral schedule requires: " + ", ".join(ccols))
    if facilities.empty or collateral.empty:
        raise ValueError("Facility and collateral schedules cannot be empty.")
    asof = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(asof):
        raise ValueError("As-of date is invalid.")
    f = facilities[fcols].copy()
    c = collateral[ccols].copy()
    for frame, cols in [(f, ["Commitment", "Drawn", "Rate %", "Unused Fee %", "Covenant Metric", "Covenant Limit"]),
                        (c, ["Market Value", "Haircut %", "Advance Rate %"])]:
        for col in cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        values = frame[cols].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("All funding and collateral numeric inputs must be finite.")
    for frame, col in [(f, "Currency"), (f, "Collateral Pool"), (f, "Facility"), (c, "Collateral Pool"), (c, "Asset")]:
        frame[col] = frame[col].astype(str).str.strip().str.upper()
        if frame[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    if f["Facility"].duplicated().any():
        raise ValueError("Facility names must be unique.")
    if (f[["Commitment", "Drawn", "Rate %", "Unused Fee %", "Covenant Metric", "Covenant Limit"]] < 0).any().any():
        raise ValueError("Funding amounts, rates and covenant metrics cannot be negative.")
    if (f["Drawn"] > f["Commitment"]).any():
        raise ValueError("Drawn amount cannot exceed facility commitment.")
    if (f[["Rate %", "Unused Fee %"]] > 100).any().any():
        raise ValueError("Interest and unused fee rates cannot exceed 100%.")
    if (c["Market Value"] < 0).any() or ((c[["Haircut %", "Advance Rate %"]] < 0) | (c[["Haircut %", "Advance Rate %"]] > 100)).any().any():
        raise ValueError("Collateral value must be non-negative; haircut and advance rate must be 0–100%.")
    c["Eligible Flag"] = c["Eligible"].astype(str).str.strip().str.lower().isin({"true","1","yes","y","eligible"})
    c["Net Eligible Value"] = np.where(c["Eligible Flag"], c["Market Value"] * (1-c["Haircut %"]/100), 0.0)
    c["Borrowing Base Contribution"] = c["Net Eligible Value"] * c["Advance Rate %"] / 100
    pool = c.groupby("Collateral Pool", as_index=False).agg(
        **{"Gross Collateral":("Market Value","sum"), "Net Eligible Collateral":("Net Eligible Value","sum"),
           "Borrowing Base":("Borrowing Base Contribution","sum")})
    drawn_pool = f.groupby("Collateral Pool", as_index=False)["Drawn"].sum().rename(columns={"Drawn":"Total Drawn"})
    pool = pool.merge(drawn_pool, on="Collateral Pool", how="left")
    pool["Total Drawn"] = pool["Total Drawn"].fillna(0.0)
    pool["Borrowing Base Headroom"] = pool["Borrowing Base"] - pool["Total Drawn"]
    pool["Borrowing Base Deficit"] = (-pool["Borrowing Base Headroom"]).clip(lower=0)
    f["Maturity Date"] = pd.to_datetime(f["Maturity Date"], errors="coerce")
    if f["Maturity Date"].isna().any():
        raise ValueError("Every facility needs a valid maturity date.")
    f["Days to Maturity"] = (f["Maturity Date"].dt.normalize() - asof.normalize()).dt.days
    f["Maturity Bucket"] = pd.cut(f["Days to Maturity"], bins=[-np.inf,0,30,90,180,365,np.inf],
                                  labels=["Overdue","0–30D","31–90D","91–180D","181–365D",">365D"])
    f["Undrawn Commitment"] = f["Commitment"] - f["Drawn"]
    f["Annual Interest Cost"] = f["Drawn"] * f["Rate %"] / 100
    f["Annual Unused Fee"] = f["Undrawn Commitment"] * f["Unused Fee %"] / 100
    f["Annual Total Funding Cost"] = f["Annual Interest Cost"] + f["Annual Unused Fee"]
    f["Covenant Headroom"] = f["Covenant Limit"] - f["Covenant Metric"]
    f["Covenant Status"] = np.where(f["Covenant Headroom"] >= 0, "WITHIN LIMIT", "BREACH")
    maturity = f.groupby("Maturity Bucket", observed=False, as_index=False).agg(
        **{"Facility Count":("Facility","count"), "Commitment":("Commitment","sum"),
           "Drawn":("Drawn","sum"), "Undrawn":("Undrawn Commitment","sum")})
    return {"facilities":f, "collateral":c, "borrowing_base":pool, "maturity_ladder":maturity,
            "total_commitment":float(f["Commitment"].sum()), "total_drawn":float(f["Drawn"].sum()),
            "total_undrawn":float(f["Undrawn Commitment"].sum()),
            "annual_funding_cost":float(f["Annual Total Funding Cost"].sum()),
            "weighted_drawn_rate":float(np.average(f["Rate %"], weights=f["Drawn"])) if f["Drawn"].sum()>0 else 0.0,
            "borrowing_base_deficit":float(pool["Borrowing Base Deficit"].sum()),
            "covenant_breaches":int(f["Covenant Status"].eq("BREACH").sum())}


def build_intraday_liquidity_ladder(events: pd.DataFrame, opening_cash: float,
                                    currency: str = "USD") -> dict:
    required = {"Timestamp", "Direction", "Amount", "Reference"}
    if not isinstance(events, pd.DataFrame) or not required.issubset(events.columns):
        raise ValueError("Intraday events require Timestamp, Direction, Amount and Reference.")
    opening_cash = float(opening_cash)
    if not np.isfinite(opening_cash) or opening_cash < 0:
        raise ValueError("Opening cash must be finite and non-negative.")
    df = events[list(required)].copy()
    if df.empty:
        raise ValueError("At least one intraday cash event is required.")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    if df["Timestamp"].isna().any() or not np.isfinite(df["Amount"].to_numpy(dtype=float)).all():
        raise ValueError("Intraday timestamps and amounts must be valid and finite.")
    if (df["Amount"] < 0).any():
        raise ValueError("Event amounts must be non-negative; use Direction for sign.")
    df["Direction"] = df["Direction"].astype(str).str.strip().str.upper()
    if not df["Direction"].isin({"INFLOW", "OUTFLOW"}).all():
        raise ValueError("Direction must be INFLOW or OUTFLOW.")
    if df["Reference"].astype(str).str.strip().eq("").any():
        raise ValueError("Every cash event needs a reference.")
    df["Signed Flow"] = np.where(df["Direction"].eq("INFLOW"), df["Amount"], -df["Amount"])
    df = df.sort_values(["Timestamp", "Reference"], kind="stable").reset_index(drop=True)
    df["Closing Cash"] = opening_cash + df["Signed Flow"].cumsum()
    df["Liquidity Deficit"] = (-df["Closing Cash"]).clip(lower=0)
    breaches = df[df["Closing Cash"] < 0]
    return {"events":df, "opening_cash":opening_cash, "ending_cash":float(df["Closing Cash"].iloc[-1]),
            "intraday_minimum":float(df["Closing Cash"].min()),
            "peak_intraday_funding_gap":float(df["Liquidity Deficit"].max()),
            "first_breach":breaches["Timestamp"].iloc[0] if not breaches.empty else None,
            "currency":str(currency).strip().upper()}


def select_collateral_substitution(assets: pd.DataFrame, required_credit: float) -> dict:
    cols = ["Asset", "Market Value", "Eligible", "Haircut %", "Transfer Cost bps"]
    if not isinstance(assets, pd.DataFrame) or not set(cols).issubset(assets.columns):
        raise ValueError("Collateral candidates require: " + ", ".join(cols))
    required_credit = float(required_credit)
    if not np.isfinite(required_credit) or required_credit < 0:
        raise ValueError("Required collateral credit must be finite and non-negative.")
    df = assets[cols].copy()
    if df.empty or df["Asset"].astype(str).str.strip().eq("").any() or df["Asset"].duplicated().any():
        raise ValueError("Collateral candidates must be non-empty with unique asset names.")
    for col in ["Market Value", "Haircut %", "Transfer Cost bps"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    vals = df[["Market Value", "Haircut %", "Transfer Cost bps"]].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (df["Market Value"] < 0).any() or ((df["Haircut %"] < 0) | (df["Haircut %"] > 100)).any() or (df["Transfer Cost bps"] < 0).any():
        raise ValueError("Market value, haircut and transfer cost inputs are invalid.")
    eligible = df["Eligible"].astype(str).str.strip().str.lower().isin({"yes","true","1","y","eligible"})
    df["Eligible Credit Capacity"] = np.where(eligible, df["Market Value"]*(1-df["Haircut %"]/100), 0.0)
    df["Selected Market Value"] = 0.0
    df["Selected Credit"] = 0.0
    df["Estimated Transfer Cost"] = 0.0
    remaining = required_credit
    df = df.sort_values(["Transfer Cost bps", "Asset"], kind="stable")
    for idx, row in df.iterrows():
        if remaining <= 1e-9:
            break
        capacity = float(row["Eligible Credit Capacity"])
        credit = min(capacity, remaining)
        if credit > 0:
            market_value = credit / (1-float(row["Haircut %"])/100)
            cost = market_value * float(row["Transfer Cost bps"]) / 10_000
            df.loc[idx, "Selected Market Value"] = market_value
            df.loc[idx, "Selected Credit"] = credit
            df.loc[idx, "Estimated Transfer Cost"] = cost
            remaining -= credit
    df = df.sort_values("Asset").reset_index(drop=True)
    selected = df[df["Selected Credit"] > 0].copy()
    return {"schedule":df, "selected":selected, "required_credit":required_credit,
            "allocated_credit":float(selected["Selected Credit"].sum()),
            "remaining_gap":max(0.0, required_credit-float(selected["Selected Credit"].sum())),
            "estimated_transfer_cost":float(selected["Estimated Transfer Cost"].sum())}


def run_margin_call_waterfall(call_amount: float, available_cash: float,
                              releasable_collateral_credit: float,
                              undrawn_facility: float) -> dict:
    values = np.asarray([call_amount, available_cash, releasable_collateral_credit, undrawn_facility], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Margin call and funding resources must be finite and non-negative.")
    remaining = float(call_amount)
    cash_used = min(remaining, float(available_cash)); remaining -= cash_used
    collateral_used = min(remaining, float(releasable_collateral_credit)); remaining -= collateral_used
    facility_used = min(remaining, float(undrawn_facility)); remaining -= facility_used
    return {"call_amount":float(call_amount), "cash_used":cash_used,
            "collateral_credit_used":collateral_used, "facility_draw_used":facility_used,
            "unfunded_gap":max(0.0, remaining),
            "funded_pct":100.0 if call_amount == 0 else 100*(call_amount-remaining)/call_amount}


def optimize_liquidity_buffer(scenarios: pd.DataFrame, confidence: float = 0.95) -> dict:
    required = {"Scenario", "Net Outflow"}
    if not isinstance(scenarios, pd.DataFrame) or not required.issubset(scenarios.columns) or scenarios.empty:
        raise ValueError("Liquidity scenarios require non-empty Scenario and Net Outflow columns.")
    confidence = float(confidence)
    if not np.isfinite(confidence) or not 0.5 < confidence < 1:
        raise ValueError("Confidence must be between 50% and 100%.")
    df = scenarios[["Scenario", "Net Outflow"]].copy()
    df["Net Outflow"] = pd.to_numeric(df["Net Outflow"], errors="coerce")
    if not np.isfinite(df["Net Outflow"].to_numpy(dtype=float)).all() or df["Scenario"].astype(str).str.strip().eq("").any():
        raise ValueError("Scenario labels and net outflows must be valid.")
    df["Required Buffer"] = df["Net Outflow"].clip(lower=0)
    buffer = float(df["Required Buffer"].quantile(confidence, interpolation="higher"))
    tail = df.loc[df["Required Buffer"] >= buffer, "Required Buffer"]
    df["Shortfall at Buffer"] = (df["Required Buffer"]-buffer).clip(lower=0)
    return {"scenarios":df, "confidence":confidence, "recommended_buffer":buffer,
            "expected_shortfall_tail":float(tail.mean()) if not tail.empty else buffer,
            "max_buffer":float(df["Required Buffer"].max()),
            "scenario_shortfall_probability":float((df["Required Buffer"]>buffer).mean())}




def calculate_simm_style_initial_margin(
    sensitivities: pd.DataFrame,
    intra_bucket_correlation: float = 0.25,
    inter_bucket_correlation: float = 0.0,
    concentration_multiplier: float = 1.0,
) -> dict:
    """Transparent sensitivity-based IM proxy; not the licensed ISDA SIMM methodology."""
    required = {"Risk Class", "Risk Measure", "Bucket", "Risk Factor", "Sensitivity", "Risk Weight"}
    if not isinstance(sensitivities, pd.DataFrame) or not required.issubset(sensitivities.columns):
        raise ValueError("Sensitivity data requires: " + ", ".join(sorted(required)))
    if sensitivities.empty:
        raise ValueError("Sensitivity data cannot be empty.")
    df = sensitivities[list(required)].copy()
    for col in ("Risk Class", "Risk Measure", "Bucket", "Risk Factor"):
        df[col] = df[col].astype(str).str.strip()
        if df[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    for col in ("Sensitivity", "Risk Weight"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    values = df[["Sensitivity", "Risk Weight"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (df["Risk Weight"] < 0).any():
        raise ValueError("Sensitivity must be finite and risk weights finite/non-negative.")
    if df.duplicated(["Risk Class", "Risk Measure", "Bucket", "Risk Factor"]).any():
        raise ValueError("Risk factor rows must be unique within class, measure and bucket.")
    rho, gamma, concentration = map(float, (
        intra_bucket_correlation, inter_bucket_correlation, concentration_multiplier
    ))
    if not np.isfinite([rho, gamma, concentration]).all():
        raise ValueError("Correlation and concentration assumptions must be finite.")
    if not 0 <= rho <= 1 or not 0 <= gamma <= 1 or concentration < 1 or concentration > 10:
        raise ValueError("Correlations must be in [0,1] and concentration multiplier in [1,10].")
    df["Weighted Sensitivity"] = df["Sensitivity"] * df["Risk Weight"]
    bucket_rows = []
    for (risk_class, measure, bucket), group in df.groupby(
        ["Risk Class", "Risk Measure", "Bucket"], sort=True
    ):
        ws = group["Weighted Sensitivity"].to_numpy(dtype=float)
        variance = float(np.dot(ws, ws) + rho * (ws.sum() ** 2 - np.dot(ws, ws)))
        bucket_rows.append({
            "Risk Class": risk_class, "Risk Measure": measure, "Bucket": bucket,
            "Weighted Sensitivity Sum": float(ws.sum()),
            "Bucket Margin": float(np.sqrt(max(variance, 0.0))),
            "Risk Factor Count": int(len(group)),
        })
    buckets = pd.DataFrame(bucket_rows)
    class_rows = []
    for (risk_class, measure), group in buckets.groupby(["Risk Class", "Risk Measure"], sort=True):
        ks = group["Bucket Margin"].to_numpy(dtype=float)
        variance = float(np.dot(ks, ks) + gamma * (ks.sum() ** 2 - np.dot(ks, ks)))
        class_rows.append({
            "Risk Class": risk_class, "Risk Measure": measure,
            "Class Margin": float(np.sqrt(max(variance, 0.0))),
            "Bucket Count": int(len(group)),
        })
    classes = pd.DataFrame(class_rows)
    measure_totals = classes.groupby("Risk Measure", as_index=False)["Class Margin"].sum()
    measure_totals = measure_totals.rename(columns={"Class Margin": "Measure Margin"})
    base_margin = float(measure_totals["Measure Margin"].sum())
    final_margin = base_margin * concentration
    return {
        "weighted_sensitivities": df,
        "bucket_margin": buckets,
        "risk_class_margin": classes,
        "measure_margin": measure_totals,
        "base_margin": base_margin,
        "concentration_multiplier": concentration,
        "initial_margin": final_margin,
    }


def calculate_csa_margin_call(
    net_exposure: float,
    collateral_received: float = 0.0,
    collateral_posted: float = 0.0,
    threshold: float = 0.0,
    independent_amount: float = 0.0,
    minimum_transfer_amount: float = 0.0,
    rounding_unit: float = 1.0,
) -> dict:
    """Calculate a simplified bilateral CSA transfer amount and MTA/rounding outcome."""
    vals = np.asarray([
        net_exposure, collateral_received, collateral_posted, threshold,
        independent_amount, minimum_transfer_amount, rounding_unit
    ], dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("CSA inputs must be finite.")
    if (vals[1:] < 0).any() or rounding_unit <= 0:
        raise ValueError("Collateral terms and MTA must be non-negative; rounding unit must be positive.")
    current_collateral = float(collateral_received - collateral_posted)
    target_collateral = max(0.0, float(net_exposure) - threshold - independent_amount)
    raw_transfer = target_collateral - current_collateral
    if abs(raw_transfer) < minimum_transfer_amount:
        transfer = 0.0
        status = "BELOW MTA - NO TRANSFER"
    else:
        transfer = float(np.sign(raw_transfer) * np.ceil(abs(raw_transfer) / rounding_unit) * rounding_unit)
        status = "CALL TO RECEIVE" if transfer > 0 else ("RETURN / POST COLLATERAL" if transfer < 0 else "NO TRANSFER")
    return {
        "net_exposure": float(net_exposure),
        "current_net_collateral": current_collateral,
        "target_net_collateral": target_collateral,
        "raw_transfer": raw_transfer,
        "transfer_amount": transfer,
        "transfer_direction": status,
        "minimum_transfer_amount": float(minimum_transfer_amount),
        "rounding_unit": float(rounding_unit),
    }


def collateral_margin_page() -> None:
    st.title("Collateral & Margin Management")
    st.caption("Scenario-based margin and collateral calculator. Haircuts and margin rates must come from your broker, CCP or internal risk policy; this module does not connect to a clearing house.")
    template = pd.DataFrame([
        {"Symbol":"IDX-EQ-01","Position Market Value":2_000_000_000,"Asset Class":"Equity","Collateral Eligible":"yes","Haircut %":25,"Initial Margin %":40,"Maintenance Margin %":30,"Concentration Group":"IDX Equities"},
        {"Symbol":"UST-01","Position Market Value":1_000_000_000,"Asset Class":"Government Bond","Collateral Eligible":"yes","Haircut %":5,"Initial Margin %":10,"Maintenance Margin %":7,"Concentration Group":"Gov Bonds"},
        {"Symbol":"CRYPTO-01","Position Market Value":250_000_000,"Asset Class":"Digital Asset","Collateral Eligible":"no","Haircut %":100,"Initial Margin %":60,"Maintenance Margin %":45,"Concentration Group":"Digital Assets"},
    ])
    st.download_button("Download CSV template", template.to_csv(index=False).encode(), "ulil_collateral_margin_template.csv", "text/csv")
    upload = st.file_uploader("Upload position and collateral CSV", type=["csv"], key="collateral_margin_csv")
    positions = pd.read_csv(upload) if upload else template
    c1, c2, c3 = st.columns(3)
    with c1:
        cash = st.number_input("Available cash / cash margin", min_value=0.0, value=500_000_000.0, step=50_000_000.0)
    with c2:
        shock = st.slider("Portfolio stress shock", 0, 50, 10) / 100
        threshold = st.slider("Concentration threshold", 5, 100, 20) / 100
    with c3:
        addon = st.slider("Concentration add-on", 0, 50, 5) / 100
    try:
        result = calculate_margin(positions, threshold, addon, shock)
        summary = margin_summary(result, cash)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        return
    a,b,c,d = st.columns(4)
    a.metric("Eligible collateral", f"{summary['eligible_collateral']:,.0f}")
    b.metric("Initial margin", f"{summary['initial_requirement']:,.0f}")
    c.metric("Stressed requirement", f"{summary['stressed_requirement']:,.0f}")
    d.metric("Margin call / gap", f"{summary['margin_call']:,.0f}", delta="Shortfall" if summary["margin_call"] else "Covered")
    st.subheader("Margin headroom")
    st.dataframe(pd.DataFrame([
        {"Scenario":"Initial margin","Requirement":summary["initial_requirement"],"Resources":summary["resources"],"Headroom":summary["initial_headroom"]},
        {"Scenario":"Maintenance margin","Requirement":summary["maintenance_requirement"],"Resources":summary["resources"],"Headroom":summary["maintenance_headroom"]},
        {"Scenario":"Stressed margin","Requirement":summary["stressed_requirement"],"Resources":summary["resources"],"Headroom":summary["stress_headroom"]},
    ]), use_container_width=True, hide_index=True)
    st.subheader("Position-level collateral and margin")
    st.dataframe(result, use_container_width=True, hide_index=True)

    st.download_button("Export margin analysis", result.to_csv(index=False).encode(), "ulil_collateral_margin_analysis.csv", "text/csv")
    st.divider()
    st.subheader("Revolving Facilities, Borrowing Base & Debt Maturity")
    st.caption("Illustrative facility and collateral schedules. Covenant metric definitions, advance rates and fees must be supplied from executed agreements.")
    facility_template = pd.DataFrame([
        {"Facility":"RCF-USD-01","Currency":"USD","Collateral Pool":"POOL-A","Commitment":10_000_000,"Drawn":4_000_000,"Rate %":7.5,"Unused Fee %":0.5,"Maturity Date":"2027-06-30","Covenant Metric":2.5,"Covenant Limit":3.5},
        {"Facility":"RCF-IDR-01","Currency":"IDR","Collateral Pool":"POOL-B","Commitment":50_000_000_000,"Drawn":20_000_000_000,"Rate %":9.0,"Unused Fee %":0.25,"Maturity Date":"2027-12-31","Covenant Metric":2.0,"Covenant Limit":3.0},
    ])
    collateral_template = pd.DataFrame([
        {"Collateral Pool":"POOL-A","Asset":"USD GOV BOND","Market Value":8_000_000,"Eligible":"yes","Haircut %":5,"Advance Rate %":90},
        {"Collateral Pool":"POOL-B","Asset":"IDR RECEIVABLES","Market Value":30_000_000_000,"Eligible":"yes","Haircut %":20,"Advance Rate %":75},
    ])
    with st.expander("Edit funding facility and collateral inputs", expanded=False):
        facilities_in = st.data_editor(facility_template, num_rows="dynamic", use_container_width=True, key="ulil_facility_schedule")
        collateral_in = st.data_editor(collateral_template, num_rows="dynamic", use_container_width=True, key="ulil_borrowing_base_collateral")
        as_of_funding = st.date_input("Funding analysis as-of date", value=pd.Timestamp.today().date(), key="ulil_funding_asof")
    if st.button("RUN FUNDING & MATURITY ANALYSIS", key="run_funding_facilities"):
        try:
            funding = analyze_funding_facilities(facilities_in, collateral_in, as_of_funding)
            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Total commitment", f"{funding['total_commitment']:,.0f}")
            m2.metric("Drawn", f"{funding['total_drawn']:,.0f}")
            m3.metric("Undrawn", f"{funding['total_undrawn']:,.0f}")
            m4.metric("Annual funding cost", f"{funding['annual_funding_cost']:,.0f}")
            m5.metric("Borrowing-base deficit", f"{funding['borrowing_base_deficit']:,.0f}")
            st.caption(f"Weighted drawn rate: {funding['weighted_drawn_rate']:.2f}% · Covenant breaches: {funding['covenant_breaches']}")
            st.markdown("**Debt maturity ladder**")
            st.dataframe(funding["maturity_ladder"], use_container_width=True, hide_index=True)
            st.markdown("**Facility & covenant headroom**")
            st.dataframe(funding["facilities"], use_container_width=True, hide_index=True)
            st.markdown("**Borrowing base by collateral pool**")
            st.dataframe(funding["borrowing_base"], use_container_width=True, hide_index=True)
            st.download_button("Export funding analysis", funding["facilities"].to_csv(index=False).encode(), "ulil_funding_facility_analysis.csv", "text/csv")
            st.download_button("Export borrowing base", funding["borrowing_base"].to_csv(index=False).encode(), "ulil_borrowing_base.csv", "text/csv")
            st.session_state["ulil_funding_analysis"] = funding
        except (ValueError, TypeError, KeyError) as exc:
            st.error(str(exc))


    st.divider()
    st.header("Intraday Liquidity & Margin Call Operations")
    st.caption("Operational planning using supplied cash events, collateral and facility assumptions; not connected to banks, custodians, brokers or CCPs.")
    intraday_template = pd.DataFrame([
        {"Timestamp":"2026-12-12 09:00","Direction":"OUTFLOW","Amount":250000,"Reference":"SETTLEMENT-001"},
        {"Timestamp":"2026-12-12 10:30","Direction":"INFLOW","Amount":400000,"Reference":"RECEIPT-001"},
        {"Timestamp":"2026-12-12 13:00","Direction":"OUTFLOW","Amount":500000,"Reference":"MARGIN-001"},
    ])
    st.subheader("Intraday cash ladder")
    intraday_in = st.data_editor(intraday_template, num_rows="dynamic", use_container_width=True, key="ulil_intraday_cash_events")
    opening_cash = st.number_input("Intraday opening cash", min_value=0.0, value=300000.0, step=25000.0, key="ulil_intraday_open_cash")
    if st.button("RUN INTRADAY LIQUIDITY", key="run_ulil_intraday"):
        try:
            intraday = build_intraday_liquidity_ladder(intraday_in, opening_cash)
            st.metric("Peak intraday funding gap", f"{intraday['peak_intraday_funding_gap']:,.2f}")
            st.metric("Minimum intraday cash", f"{intraday['intraday_minimum']:,.2f}")
            st.metric("Ending cash", f"{intraday['ending_cash']:,.2f}")
            st.caption(f"First negative-cash timestamp: {intraday['first_breach'] if intraday['first_breach'] is not None else 'No breach'}")
            st.dataframe(intraday["events"], use_container_width=True, hide_index=True)
            st.download_button("Export intraday ladder", intraday["events"].to_csv(index=False).encode(), "ulil_intraday_liquidity.csv", "text/csv")
        except (ValueError, TypeError) as exc:
            st.error(str(exc))

    st.subheader("Collateral substitution optimizer")
    substitution_template = pd.DataFrame([
        {"Asset":"GOV-BOND-A","Market Value":1000000,"Eligible":"yes","Haircut %":5,"Transfer Cost bps":4},
        {"Asset":"CORP-BOND-B","Market Value":800000,"Eligible":"yes","Haircut %":15,"Transfer Cost bps":8},
        {"Asset":"EQUITY-C","Market Value":500000,"Eligible":"no","Haircut %":30,"Transfer Cost bps":2},
    ])
    substitution_in = st.data_editor(substitution_template, num_rows="dynamic", use_container_width=True, key="ulil_substitution_assets")
    collateral_need = st.number_input("Required collateral credit", min_value=0.0, value=750000.0, step=25000.0, key="ulil_collateral_need")
    if st.button("OPTIMIZE COLLATERAL SUBSTITUTION", key="run_ulil_substitution"):
        try:
            sub = select_collateral_substitution(substitution_in, collateral_need)
            st.metric("Allocated collateral credit", f"{sub['allocated_credit']:,.2f}")
            st.metric("Remaining collateral gap", f"{sub['remaining_gap']:,.2f}")
            st.metric("Estimated transfer cost", f"{sub['estimated_transfer_cost']:,.2f}")
            st.dataframe(sub["selected"], use_container_width=True, hide_index=True)
            st.download_button("Export substitution schedule", sub["selected"].to_csv(index=False).encode(), "ulil_collateral_substitution.csv", "text/csv")
        except (ValueError, TypeError) as exc:
            st.error(str(exc))

    st.subheader("Margin-call funding waterfall")
    w1,w2,w3,w4 = st.columns(4)
    with w1: call_amt = st.number_input("Margin call", min_value=0.0, value=500000.0, step=25000.0, key="ulil_waterfall_call")
    with w2: cash_amt = st.number_input("Available cash", min_value=0.0, value=150000.0, step=25000.0, key="ulil_waterfall_cash")
    with w3: collateral_amt = st.number_input("Releasable collateral credit", min_value=0.0, value=200000.0, step=25000.0, key="ulil_waterfall_collateral")
    with w4: facility_amt = st.number_input("Undrawn facility", min_value=0.0, value=100000.0, step=25000.0, key="ulil_waterfall_facility")
    if st.button("RUN MARGIN-CALL WATERFALL", key="run_ulil_waterfall"):
        try:
            waterfall = run_margin_call_waterfall(call_amt, cash_amt, collateral_amt, facility_amt)
            st.dataframe(pd.DataFrame([waterfall]), use_container_width=True, hide_index=True)
        except ValueError as exc:
            st.error(str(exc))

    st.subheader("Liquidity buffer optimization")
    buffer_template = pd.DataFrame([
        {"Scenario":"Base","Net Outflow":100000},
        {"Scenario":"Elevated settlement","Net Outflow":250000},
        {"Scenario":"Market stress","Net Outflow":500000},
        {"Scenario":"Severe stress","Net Outflow":800000},
    ])
    buffer_in = st.data_editor(buffer_template, num_rows="dynamic", use_container_width=True, key="ulil_buffer_scenarios")
    confidence = st.slider("Liquidity buffer confidence", 50, 99, 95, key="ulil_buffer_confidence")/100
    if st.button("OPTIMIZE LIQUIDITY BUFFER", key="run_ulil_buffer"):
        try:
            buf = optimize_liquidity_buffer(buffer_in, confidence)
            b1,b2,b3 = st.columns(3)
            b1.metric("Recommended buffer", f"{buf['recommended_buffer']:,.2f}")
            b2.metric("Tail expected outflow", f"{buf['expected_shortfall_tail']:,.2f}")
            b3.metric("Maximum scenario outflow", f"{buf['max_buffer']:,.2f}")
            st.dataframe(buf["scenarios"], use_container_width=True, hide_index=True)
            st.download_button("Export liquidity buffer scenarios", buf["scenarios"].to_csv(index=False).encode(), "ulil_liquidity_buffer_scenarios.csv", "text/csv")
        except (ValueError, TypeError) as exc:
            st.error(str(exc))


    st.divider()
    st.header("Sensitivity-Based Initial Margin (SIMM-Style Proxy)")
    st.caption("Illustrative weighted-sensitivity aggregation. Risk weights and correlations are user-supplied assumptions; this is not the official ISDA SIMM calculation or a substitute for CCP/broker margin.")
    simm_template = pd.DataFrame([
        {"Risk Class":"Rates","Risk Measure":"Delta","Bucket":"USD 2Y","Risk Factor":"USD-SWAP-2Y","Sensitivity":120000,"Risk Weight":0.012},
        {"Risk Class":"Rates","Risk Measure":"Delta","Bucket":"USD 2Y","Risk Factor":"USD-SWAP-5Y","Sensitivity":-70000,"Risk Weight":0.014},
        {"Risk Class":"Rates","Risk Measure":"Delta","Bucket":"USD 10Y","Risk Factor":"USD-SWAP-10Y","Sensitivity":90000,"Risk Weight":0.018},
        {"Risk Class":"FX","Risk Measure":"Delta","Bucket":"G10","Risk Factor":"USD-IDR","Sensitivity":250000,"Risk Weight":0.08},
        {"Risk Class":"Equity","Risk Measure":"Vega","Bucket":"IDX","Risk Factor":"IDX-VOL","Sensitivity":40000,"Risk Weight":0.25},
        {"Risk Class":"Commodity","Risk Measure":"Delta","Bucket":"Energy","Risk Factor":"OIL","Sensitivity":30000,"Risk Weight":0.20},
    ])
    simm_in = st.data_editor(simm_template, num_rows="dynamic", use_container_width=True, key="ulil_simm_sensitivities")
    s1, s2, s3 = st.columns(3)
    with s1:
        intra_corr = st.slider("Intra-bucket correlation", 0, 100, 25, key="ulil_simm_intra") / 100
    with s2:
        inter_corr = st.slider("Inter-bucket correlation", 0, 100, 0, key="ulil_simm_inter") / 100
    with s3:
        concentration_mult = st.number_input("Concentration multiplier", min_value=1.0, max_value=10.0, value=1.0, step=0.1, key="ulil_simm_concentration")
    if st.button("CALCULATE SENSITIVITY INITIAL MARGIN", key="run_ulil_simm"):
        try:
            simm = calculate_simm_style_initial_margin(simm_in, intra_corr, inter_corr, concentration_mult)
            st.metric("SIMM-style initial margin proxy", f"{simm['initial_margin']:,.2f}")
            st.caption(f"Base sensitivity margin: {simm['base_margin']:,.2f} · Concentration multiplier: {simm['concentration_multiplier']:.2f}x")
            st.markdown("**Margin by risk class and measure**")
            st.dataframe(simm["risk_class_margin"], use_container_width=True, hide_index=True)
            st.markdown("**Bucket aggregation**")
            st.dataframe(simm["bucket_margin"], use_container_width=True, hide_index=True)
            st.download_button("Export SIMM-style margin detail", simm["risk_class_margin"].to_csv(index=False).encode(), "ulil_simm_style_initial_margin.csv", "text/csv")
            st.session_state["ulil_simm_style_results"] = simm
        except (ValueError, TypeError) as exc:
            st.error(str(exc))

    st.divider()
    st.header("CSA Margin Call Calculator")
    st.caption("Simplified collateral transfer workflow using exposure, threshold, independent amount, MTA and rounding unit. Confirm direction, eligible collateral and settlement terms against the executed CSA.")
    csa_cols = st.columns(4)
    with csa_cols[0]:
        csa_exposure = st.number_input("Net exposure", value=1_250_000.0, step=50_000.0, key="ulil_csa_exposure")
        csa_received = st.number_input("Collateral received", min_value=0.0, value=300_000.0, step=25_000.0, key="ulil_csa_received")
    with csa_cols[1]:
        csa_posted = st.number_input("Collateral posted", min_value=0.0, value=0.0, step=25_000.0, key="ulil_csa_posted")
        csa_threshold = st.number_input("CSA threshold", min_value=0.0, value=100_000.0, step=10_000.0, key="ulil_csa_threshold")
    with csa_cols[2]:
        csa_ia = st.number_input("Independent amount", min_value=0.0, value=50_000.0, step=10_000.0, key="ulil_csa_ia")
        csa_mta = st.number_input("Minimum transfer amount", min_value=0.0, value=25_000.0, step=5_000.0, key="ulil_csa_mta")
    with csa_cols[3]:
        csa_round = st.number_input("Rounding unit", min_value=0.01, value=1_000.0, step=100.0, key="ulil_csa_round")
    if st.button("CALCULATE CSA MARGIN CALL", key="run_ulil_csa_call"):
        try:
            csa = calculate_csa_margin_call(csa_exposure, csa_received, csa_posted,
                                            csa_threshold, csa_ia, csa_mta, csa_round)
            st.metric("Collateral transfer", f"{csa['transfer_amount']:,.2f}", csa["transfer_direction"])
            st.dataframe(pd.DataFrame([csa]), use_container_width=True, hide_index=True)
            st.download_button("Export CSA margin call", pd.DataFrame([csa]).to_csv(index=False).encode(),
                               "ulil_csa_margin_call.csv", "text/csv")
        except (ValueError, TypeError) as exc:
            st.error(str(exc))


PORTFOLIO_MARGIN_REQUIRED = [
    "Symbol", "Product Group", "Netting Group", "Side", "Quantity", "Multiplier",
    "Price", "Initial Margin %", "Maintenance Margin %", "Worst Scenario Loss",
]


def calculate_portfolio_margin(
    positions: pd.DataFrame,
    offset_credit_rate: float = 0.50,
    concentration_threshold: float = 0.25,
    concentration_addon_rate: float = 0.05,
) -> dict:
    """Illustrative cross-margin engine with capped long/short offsets and scenario-loss floor."""
    if not isinstance(positions, pd.DataFrame):
        raise ValueError("Positions must be supplied as a DataFrame.")
    missing = [c for c in PORTFOLIO_MARGIN_REQUIRED if c not in positions.columns]
    if missing:
        raise ValueError("Portfolio margin schedule requires: " + ", ".join(missing))
    if positions.empty:
        raise ValueError("Portfolio margin schedule cannot be empty.")
    df = positions[PORTFOLIO_MARGIN_REQUIRED].copy()
    for col in ["Quantity", "Multiplier", "Price", "Initial Margin %", "Maintenance Margin %", "Worst Scenario Loss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    numeric = df[["Quantity", "Multiplier", "Price", "Initial Margin %", "Maintenance Margin %", "Worst Scenario Loss"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Portfolio margin numeric inputs must be finite.")
    if (df[["Quantity", "Multiplier", "Price"]] <= 0).any().any():
        raise ValueError("Quantity, multiplier and price must be positive.")
    if (df["Worst Scenario Loss"] < 0).any():
        raise ValueError("Worst Scenario Loss must be non-negative.")
    for col in ["Initial Margin %", "Maintenance Margin %"]:
        if ((df[col] < 0) | (df[col] > 100)).any():
            raise ValueError(f"{col} must be between 0 and 100.")
    if (df["Maintenance Margin %"] > df["Initial Margin %"]).any():
        raise ValueError("Maintenance margin cannot exceed initial margin.")
    for col in ["Symbol", "Product Group", "Netting Group", "Side"]:
        df[col] = df[col].astype(str).str.strip()
        if df[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    df["Side"] = df["Side"].str.upper()
    if not df["Side"].isin(["LONG", "SHORT"]).all():
        raise ValueError("Side must be LONG or SHORT.")
    params = np.asarray([offset_credit_rate, concentration_threshold, concentration_addon_rate], dtype=float)
    if not np.isfinite(params).all():
        raise ValueError("Portfolio margin parameters must be finite.")
    if not 0 <= offset_credit_rate <= 1 or not 0 < concentration_threshold <= 1 or not 0 <= concentration_addon_rate <= 1:
        raise ValueError("Offset rate and concentration add-on must be 0–100%; threshold must be in (0,1].")
    df["Notional"] = df["Quantity"] * df["Multiplier"] * df["Price"]
    df["Gross Initial Margin"] = df["Notional"] * df["Initial Margin %"] / 100
    df["Gross Maintenance Margin"] = df["Notional"] * df["Maintenance Margin %"] / 100
    df["Side Sign"] = np.where(df["Side"].eq("LONG"), 1.0, -1.0)
    df["Signed Notional"] = df["Notional"] * df["Side Sign"]
    df["Initial Margin Offset Credit"] = 0.0
    df["Maintenance Margin Offset Credit"] = 0.0
    df["Scenario Loss Offset Credit"] = 0.0
    group_rows = []
    for group, idx in df.groupby("Netting Group", sort=True).groups.items():
        part = df.loc[idx]
        long_im = float(part.loc[part["Side"].eq("LONG"), "Gross Initial Margin"].sum())
        short_im = float(part.loc[part["Side"].eq("SHORT"), "Gross Initial Margin"].sum())
        long_mm = float(part.loc[part["Side"].eq("LONG"), "Gross Maintenance Margin"].sum())
        short_mm = float(part.loc[part["Side"].eq("SHORT"), "Gross Maintenance Margin"].sum())
        long_loss = float(part.loc[part["Side"].eq("LONG"), "Worst Scenario Loss"].sum())
        short_loss = float(part.loc[part["Side"].eq("SHORT"), "Worst Scenario Loss"].sum())
        im_credit = min(long_im, short_im) * offset_credit_rate
        mm_credit = min(long_mm, short_mm) * offset_credit_rate
        loss_credit = min(long_loss, short_loss) * offset_credit_rate
        for side, im_total, mm_total, loss_total in [
            ("LONG", long_im, long_mm, long_loss),
            ("SHORT", short_im, short_mm, short_loss),
        ]:
            side_idx = part.index[part["Side"].eq(side)]
            if im_total > 0:
                df.loc[side_idx, "Initial Margin Offset Credit"] = (
                    df.loc[side_idx, "Gross Initial Margin"] / im_total * im_credit * 0.5
                )
            if mm_total > 0:
                df.loc[side_idx, "Maintenance Margin Offset Credit"] = (
                    df.loc[side_idx, "Gross Maintenance Margin"] / mm_total * mm_credit * 0.5
                )
            if loss_total > 0:
                df.loc[side_idx, "Scenario Loss Offset Credit"] = (
                    df.loc[side_idx, "Worst Scenario Loss"] / loss_total * loss_credit * 0.5
                )
        group_rows.append({
            "Netting Group": group,
            "Gross Initial Margin": long_im + short_im,
            "Initial Margin Offset Credit": im_credit,
            "Net Initial Margin": long_im + short_im - im_credit,
            "Gross Maintenance Margin": long_mm + short_mm,
            "Maintenance Margin Offset Credit": mm_credit,
            "Net Maintenance Margin": long_mm + short_mm - mm_credit,
            "Gross Scenario Loss": long_loss + short_loss,
            "Scenario Loss Offset Credit": loss_credit,
            "Net Scenario Loss": long_loss + short_loss - loss_credit,
            "Net Signed Notional": float(part["Signed Notional"].sum()),
        })
    groups = pd.DataFrame(group_rows)
    df["Concentration Weight"] = df.groupby("Product Group")["Notional"].transform("sum") / float(df["Notional"].sum())
    df["Concentration Add-on"] = np.where(
        df["Concentration Weight"] > concentration_threshold,
        df["Notional"] * concentration_addon_rate, 0.0
    )
    gross_im = float(groups["Gross Initial Margin"].sum())
    im_credit = float(groups["Initial Margin Offset Credit"].sum())
    net_im = gross_im - im_credit
    gross_mm = float(groups["Gross Maintenance Margin"].sum())
    mm_credit = float(groups["Maintenance Margin Offset Credit"].sum())
    net_mm = gross_mm - mm_credit
    gross_scenario = float(groups["Gross Scenario Loss"].sum())
    scenario_credit = float(groups["Scenario Loss Offset Credit"].sum())
    net_scenario = gross_scenario - scenario_credit
    concentration_addon = float(df["Concentration Add-on"].sum())
    initial = max(net_im, net_scenario) + concentration_addon
    maintenance = max(net_mm, net_scenario * 0.75) + concentration_addon
    summary = {
        "gross_notional": float(df["Notional"].sum()),
        "gross_initial_margin": gross_im,
        "initial_margin_offset_credit": im_credit,
        "net_initial_margin_before_scenario_floor": net_im,
        "gross_maintenance_margin": gross_mm,
        "maintenance_margin_offset_credit": mm_credit,
        "net_maintenance_margin_before_scenario_floor": net_mm,
        "gross_scenario_loss": gross_scenario,
        "scenario_loss_offset_credit": scenario_credit,
        "net_scenario_loss": net_scenario,
        "concentration_addon": concentration_addon,
        "initial_margin_requirement": initial,
        "maintenance_margin_requirement": maintenance,
        "offset_credit_rate": float(offset_credit_rate),
        "methodology": "Illustrative user-assumption cross-margin proxy; not an exchange, CCP, broker or regulatory margin model.",
    }
    return {"positions": df, "netting_groups": groups, "summary": summary}


    st.divider()
    st.header("Institutional Cross-Margin & Portfolio Margin Engine")
    st.caption("Netting-group offsets, scenario-loss floor, concentration add-ons and maintenance margin. Supply broker/CCP assumptions and per-position worst-scenario loss; this is an illustrative model, not an official clearing methodology.")
    portfolio_margin_template = pd.DataFrame([
        {"Symbol":"IDX-FUT-1","Product Group":"IDX Futures","Netting Group":"IDX-BOOK","Side":"LONG","Quantity":10,"Multiplier":100,"Price":7000,"Initial Margin %":12,"Maintenance Margin %":9,"Worst Scenario Loss":420000},
        {"Symbol":"IDX-FUT-2","Product Group":"IDX Futures","Netting Group":"IDX-BOOK","Side":"SHORT","Quantity":5,"Multiplier":100,"Price":6950,"Initial Margin %":12,"Maintenance Margin %":9,"Worst Scenario Loss":160000},
        {"Symbol":"GOLD-FUT","Product Group":"Commodity","Netting Group":"COMMODITY-BOOK","Side":"LONG","Quantity":3,"Multiplier":100,"Price":2300,"Initial Margin %":15,"Maintenance Margin %":11,"Worst Scenario Loss":180000},
    ])
    st.download_button("DOWNLOAD PORTFOLIO MARGIN TEMPLATE", portfolio_margin_template.to_csv(index=False).encode(), "ulil_portfolio_margin_template.csv", "text/csv")
    margin_upload = st.file_uploader("Upload positions and scenario loss CSV", type=["csv"], key="ulil_portfolio_margin_upload")
    margin_positions = pd.read_csv(margin_upload) if margin_upload is not None else portfolio_margin_template.copy()
    with st.expander("Review margin positions", expanded=margin_upload is not None):
        st.dataframe(margin_positions, use_container_width=True, hide_index=True)
    pm1,pm2,pm3 = st.columns(3)
    with pm1:
        pm_offset = st.slider("Cross-margin offset credit", 0, 100, 50, key="ulil_pm_offset") / 100
    with pm2:
        pm_concentration = st.slider("Concentration threshold", 5, 100, 25, key="ulil_pm_concentration") / 100
    with pm3:
        pm_addon = st.slider("Concentration add-on rate", 0, 25, 5, key="ulil_pm_addon") / 100
    if st.button("CALCULATE CROSS-MARGIN REQUIREMENTS", type="primary", key="ulil_run_portfolio_margin"):
        try:
            pm_result = calculate_portfolio_margin(margin_positions, pm_offset, pm_concentration, pm_addon)
            st.session_state["ulil_portfolio_margin_result"] = pm_result
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Portfolio margin calculation: {exc}")
    pm_result = st.session_state.get("ulil_portfolio_margin_result")
    if pm_result:
        pm = pm_result["summary"]
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Initial Margin", f'{pm["initial_margin_requirement"]:,.2f}')
        m2.metric("Maintenance Margin", f'{pm["maintenance_margin_requirement"]:,.2f}')
        m3.metric("Net Scenario Loss", f'{pm["net_scenario_loss"]:,.2f}')
        m4.metric("Concentration Add-on", f'{pm["concentration_addon"]:,.2f}')
        st.subheader("Netting group offsets")
        st.dataframe(pm_result["netting_groups"], use_container_width=True, hide_index=True)
        st.subheader("Position-level margin and credit allocation")
        st.dataframe(pm_result["positions"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT PORTFOLIO MARGIN DETAIL", pm_result["positions"].to_csv(index=False).encode(), "ulil_portfolio_margin_positions.csv", "text/csv")
        st.download_button("EXPORT NETTING GROUP SUMMARY", pm_result["netting_groups"].to_csv(index=False).encode(), "ulil_portfolio_margin_netting_groups.csv", "text/csv")
        st.caption(pm["methodology"])

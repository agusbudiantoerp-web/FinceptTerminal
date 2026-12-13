from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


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
    numeric = history.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Concentration history contains non-finite metrics.")
    return history

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st


def data_mapping_page():
    st.title("DATA MAPPING & IMPORT STUDIO")
    st.caption("Bring your own CSV data, map source fields into a normalized research schema, validate rows, and export the mapped dataset.")
    upload = st.file_uploader("Upload source CSV", type=["csv"], key="mapping_upload")
    if upload is None:
        st.info("Upload a CSV to begin. The source file is processed in the current session and is not written to a permanent server database.")
        st.code("date,symbol,close,volume\n2026-01-02,BBCA.JK,9000,12500000\n2026-01-05,BBCA.JK,9100,13000000", language="csv")
        return
    try:
        source = pd.read_csv(upload)
    except Exception as exc:
        st.error(f"CSV could not be read: {exc}")
        return
    if source.empty or len(source.columns) == 0:
        st.warning("The uploaded CSV contains no data rows or columns.")
        return
    st.subheader("Source preview")
    st.caption(f"{len(source):,} rows · {len(source.columns)} columns")
    st.dataframe(source.head(30), use_container_width=True, hide_index=True)
    schema = {
        "Date / Timestamp": ["date", "datetime", "timestamp", "time", "period"],
        "Instrument / Entity": ["symbol", "ticker", "instrument", "asset", "security", "entity"],
        "Open": ["open", "opening_price"],
        "High": ["high", "day_high"],
        "Low": ["low", "day_low"],
        "Close / Value": ["close", "price", "last", "value", "nav"],
        "Volume": ["volume", "vol", "quantity"],
        "Currency": ["currency", "ccy"],
        "Source": ["source", "provider", "vendor"],
    }
    lower = {str(col).strip().lower(): col for col in source.columns}
    suggestions = {}
    for target, aliases in schema.items():
        suggestions[target] = next((lower[a] for a in aliases if a in lower), None)
    st.subheader("Field mapping")
    mapping = {}
    options = ["— Not mapped —"] + [str(c) for c in source.columns]
    for target, suggested in suggestions.items():
        default = str(suggested) if suggested is not None else "— Not mapped —"
        idx = options.index(default) if default in options else 0
        chosen = st.selectbox(f"{target}", options, index=idx, key=f"map_{target}")
        if chosen != "— Not mapped —":
            mapping[target] = chosen
    selected_sources = list(mapping.values())
    if len(selected_sources) != len(set(selected_sources)):
        st.warning("One source column is mapped to multiple targets. Confirm this is intentional before exporting.")
    mapped = pd.DataFrame(index=source.index)
    for target, source_col in mapping.items():
        mapped[target] = source[source_col]
    st.subheader("Validation rules")
    issues = []
    if "Date / Timestamp" in mapped:
        parsed = pd.to_datetime(mapped["Date / Timestamp"], errors="coerce", utc=True)
        bad = int(parsed.isna().sum())
        if bad:
            issues.append(f"{bad} rows have invalid or missing dates.")
        mapped["Date / Timestamp"] = parsed
    for field in ["Open", "High", "Low", "Close / Value", "Volume"]:
        if field in mapped:
            original_nonempty = mapped[field].notna().sum()
            numeric = pd.to_numeric(mapped[field], errors="coerce")
            bad = int((mapped[field].notna() & numeric.isna()).sum())
            if bad:
                issues.append(f"{field}: {bad} non-numeric values.")
            mapped[field] = numeric
    if all(x in mapped for x in ["High", "Low"]):
        invalid_range = int((mapped["High"] < mapped["Low"]).fillna(False).sum())
        if invalid_range:
            issues.append(f"{invalid_range} rows have High below Low.")
    duplicate_rows = int(mapped.duplicated().sum()) if not mapped.empty else 0
    if duplicate_rows:
        issues.append(f"{duplicate_rows} duplicate mapped rows.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Mapped fields", len(mapping))
    c2.metric("Rows", len(mapped))
    c3.metric("Duplicate rows", duplicate_rows)
    if issues:
        for issue in issues:
            st.warning(issue)
    else:
        st.success("No basic type/range/duplicate issues detected in the mapped fields.")
    st.subheader("Mapped data preview")
    st.dataframe(mapped.head(50), use_container_width=True, hide_index=True)
    st.download_button("EXPORT MAPPED CSV", mapped.to_csv(index=False).encode("utf-8"), "ulil_mapped_dataset.csv", "text/csv", disabled=mapped.empty)
    st.caption("This tool performs structural checks only. It does not verify the truth, provenance, accounting definitions, corporate-action adjustments, or market-data entitlements of uploaded values.")


def report_builder_page():
    st.title("RESEARCH REPORT BUILDER")
    st.caption("Create a compact, evidence-linked report from a CSV dataset you provide. No external data or unsupported claims are added.")
    upload = st.file_uploader("Upload report dataset (CSV)", type=["csv"], key="report_builder_upload")
    if upload is None:
        st.info("Upload a dataset to build a report.")
        return
    try:
        frame = pd.read_csv(upload)
    except Exception as exc:
        st.error(f"Unable to read CSV: {exc}")
        return
    if frame.empty:
        st.warning("Dataset is empty.")
        return
    title = st.text_input("Report title", "Market / Portfolio Research Note", key="report_title")
    description = st.text_area("Analyst commentary", "", height=100, key="report_commentary")
    numeric = frame.select_dtypes(include="number").columns.tolist()
    date_cols = [c for c in frame.columns if any(t in str(c).lower() for t in ["date", "time", "period"])]
    a, b = st.columns(2)
    with a:
        metric_col = st.selectbox("Numeric field for analysis", ["—"] + numeric, key="report_metric")
    with b:
        dimension = st.selectbox("Grouping / category field", ["—"] + [str(c) for c in frame.columns], key="report_dimension")
    st.subheader("Dataset profile")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(frame):,}")
    c2.metric("Columns", len(frame.columns))
    c3.metric("Missing cells", f"{int(frame.isna().sum().sum()):,}")
    st.dataframe(frame.head(25), use_container_width=True, hide_index=True)
    if metric_col != "—":
        series = pd.to_numeric(frame[metric_col], errors="coerce")
        a, b, c, d = st.columns(4)
        a.metric("Mean", f"{series.mean():,.4g}" if series.notna().any() else "—")
        b.metric("Median", f"{series.median():,.4g}" if series.notna().any() else "—")
        c.metric("Minimum", f"{series.min():,.4g}" if series.notna().any() else "—")
        d.metric("Maximum", f"{series.max():,.4g}" if series.notna().any() else "—")
        if dimension != "—" and dimension != metric_col:
            grouped = pd.DataFrame({"Group": frame[dimension].astype(str), "Value": series}).dropna().groupby("Group", as_index=False)["Value"].mean().sort_values("Value", ascending=False).head(30)
            fig = px.bar(grouped, x="Group", y="Value", title=f"Average {metric_col} by {dimension}")
            fig.update_layout(template="plotly_dark", height=380)
            st.plotly_chart(fig, use_container_width=True)
    st.subheader("Analyst note")
    st.write(description or "No analyst commentary supplied.")
    report = [
        f"# {title}",
        "",
        f"Generated from uploaded dataset: **{upload.name}**",
        f"Rows: {len(frame):,} · Columns: {len(frame.columns)} · Missing cells: {int(frame.isna().sum().sum()):,}",
        "",
        "## Analyst commentary",
        description or "No analyst commentary supplied.",
        "",
        "## Dataset fields",
        ", ".join(map(str, frame.columns)),
        "",
        "## Numeric summary",
        "\\n```csv\\n" + frame.describe(include="all").transpose().to_csv() + "```" if not frame.empty else "No data.",
        "",
        "## Data limitations",
        "This report summarizes only the uploaded dataset. No external validation, source verification, or investment recommendation is provided.",
    ]
    st.download_button("EXPORT RESEARCH NOTE (MARKDOWN)", "\n".join(report).encode("utf-8"), "ulil_research_report.md", "text/markdown")

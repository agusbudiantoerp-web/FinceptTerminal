from __future__ import annotations

from datetime import datetime, timezone
import streamlit as st


def support_page() -> None:
    st.title("SUPPORT & ISSUE REPORT")
    st.caption("Prepare a reproducible bug report for the Ulil Terminal repository. Reports are generated locally for review; this page does not transmit private data or create a GitHub issue automatically.")
    with st.form("ulil_support_form"):
        category = st.selectbox("Issue category", ["Bug / Error", "Data quality", "Feature request", "User interface", "Performance", "Documentation"])
        module = st.selectbox("Affected module", [
            "Advanced Market Monitor", "Equity Research", "Portfolio Analytics",
            "Backtesting", "AI Research Desk", "Excel Workbench", "File Manager",
            "MCP Servers", "Alpha Arena", "Code Editor", "Other"
        ])
        severity = st.selectbox("Severity", ["Low", "Medium", "High", "Blocking"])
        summary = st.text_input("Short summary")
        steps = st.text_area("Steps to reproduce", height=110)
        expected = st.text_area("Expected result")
        actual = st.text_area("Actual result / error message")
        environment = st.text_input("Browser / OS (optional)", placeholder="Edge on Windows 10")
        submit = st.form_submit_button("GENERATE SUPPORT REPORT", type="primary")
    if submit:
        if not summary.strip() or not actual.strip():
            st.error("Provide a short summary and actual result before generating the report.")
        else:
            report = f"""# Ulil Terminal Support Report

- Created: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- Category: {category}
- Module: {module}
- Severity: {severity}
- Environment: {environment or 'Not supplied'}

## Summary
{summary}

## Steps to reproduce
{steps or 'Not supplied'}

## Expected result
{expected or 'Not supplied'}

## Actual result
{actual}

## Privacy checklist
- Remove API keys, passwords, access tokens and personal account identifiers.
- Remove private portfolio data and personal information from screenshots or logs.
- Include only the minimum diagnostic information required to reproduce the issue.
"""
            st.session_state["ulil_support_report"] = report
            st.success("Support report generated. Review it before sharing.")
    report = st.session_state.get("ulil_support_report")
    if report:
        st.markdown(report)
        st.download_button("DOWNLOAD SUPPORT REPORT", report.encode("utf-8"),
                           "ulil_terminal_support_report.md", "text/markdown")
    st.markdown("[Open Ulil Terminal GitHub repository](https://github.com/agusbudiantoerp-web/FinceptTerminal)")
    st.caption("Never include passwords, API keys, broker tokens or private financial records in a support report.")

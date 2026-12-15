from __future__ import annotations

from datetime import date, datetime, time, timedelta
from io import BytesIO
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import streamlit as st


QUOTE_COLUMNS = ["Symbol", "Provider", "Last", "Timestamp"]
OPTIONAL_COLUMNS = ["Bid", "Ask", "Volume"]


def _column_map(frame: pd.DataFrame) -> dict[str, str]:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Tabular input must be a pandas DataFrame.")
    keys = [str(col).strip().lower().replace("_", " ") for col in frame.columns]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate columns after normalization are not allowed.")
    return dict(zip(keys, frame.columns))


def _finite_nonnegative(value, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a finite non-negative number, not boolean.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite non-negative number.") from exc
    if not np.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number.")
    return number


def normalize_provider_quotes(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize provider snapshots. Required: Symbol, Provider, Last, Timestamp."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Quote input is empty.")
    mapping = _column_map(frame)
    aliases = {
        "symbol": ("symbol", "ticker", "instrument"),
        "provider": ("provider", "source", "feed"),
        "last": ("last", "price", "last price", "close"),
        "timestamp": ("timestamp", "timestamp utc", "time", "datetime", "as of"),
        "bid": ("bid", "best bid"),
        "ask": ("ask", "best ask"),
        "volume": ("volume", "vol"),
    }
    selected = {}
    for target, choices in aliases.items():
        found = next((mapping[c] for c in choices if c in mapping), None)
        if found is not None:
            selected[target] = found
    missing = [name for name in ("symbol", "provider", "last", "timestamp") if name not in selected]
    if missing:
        raise ValueError("Missing required quote columns: " + ", ".join(missing))
    for field in ("last", "bid", "ask", "volume"):
        if field in selected:
            raw = frame[selected[field]]
            if raw.map(lambda value: isinstance(value, (bool, np.bool_))).any():
                raise ValueError(f"{field.title()} values cannot be boolean.")
            parsed = pd.to_numeric(raw, errors="coerce")
            supplied = raw.notna() & raw.astype(str).str.strip().ne("")
            invalid = supplied & (parsed.isna() | ~np.isfinite(parsed))
            if invalid.any():
                raise ValueError(f"{field.title()} contains non-numeric or non-finite supplied values.")
    out = pd.DataFrame({
        "Symbol": frame[selected["symbol"]].astype(str).str.strip().str.upper(),
        "Provider": frame[selected["provider"]].astype(str).str.strip(),
        "Last": pd.to_numeric(frame[selected["last"]], errors="coerce"),
        "Timestamp": pd.to_datetime(frame[selected["timestamp"]], errors="coerce", utc=True),
    })
    for name in OPTIONAL_COLUMNS:
        key = name.lower()
        out[name] = pd.to_numeric(frame[selected[key]], errors="coerce") if key in selected else float("nan")
    out["Symbol"] = out["Symbol"].replace({"NAN": "", "NONE": ""})
    out["Provider"] = out["Provider"].replace({"nan": "", "None": ""})
    for name in OPTIONAL_COLUMNS:
        out[name] = out[name].where(np.isfinite(out[name]), float("nan"))
    valid = (
        out["Symbol"].ne("") & out["Provider"].ne("") &
        out["Last"].gt(0) & np.isfinite(out["Last"]) & out["Timestamp"].notna()
    )
    valid &= out["Volume"].isna() | (np.isfinite(out["Volume"]) & out["Volume"].ge(0))
    valid &= out["Bid"].isna() | (np.isfinite(out["Bid"]) & out["Bid"].gt(0))
    valid &= out["Ask"].isna() | (np.isfinite(out["Ask"]) & out["Ask"].gt(0))
    valid &= ~(out["Bid"].notna() & out["Ask"].notna() & out["Ask"].lt(out["Bid"]))
    if not valid.all():
        raise ValueError("One or more quote rows are invalid. Check identifiers, finite positive prices, timestamps, nonnegative volume and non-crossed bid/ask.")
    out = out[valid].copy()
    if out.empty:
        raise ValueError("No valid quote rows. Check identifiers, finite positive prices, timestamps and market depth.")
    if out.duplicated(["Symbol", "Provider", "Timestamp"]).any():
        raise ValueError("Duplicate symbol/provider/timestamp quote observations are not allowed.")
    return out.sort_values(["Symbol", "Timestamp", "Provider"]).reset_index(drop=True)


def reconcile_quotes(
    frame: pd.DataFrame,
    price_tolerance_bps: float = 50.0,
    max_timestamp_skew_seconds: int = 900,
    stale_after_seconds: int = 3600,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """Compare each provider with per-symbol median; flags are quality diagnostics, not trade signals."""
    price_tolerance_bps = _finite_nonnegative(price_tolerance_bps, "Price tolerance")
    max_timestamp_skew_seconds = _finite_nonnegative(max_timestamp_skew_seconds, "Timestamp skew")
    stale_after_seconds = _finite_nonnegative(stale_after_seconds, "Stale threshold")
    quotes = normalize_provider_quotes(frame)
    now = pd.Timestamp(as_of or datetime.now().astimezone())
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    rows = []
    for symbol, group in quotes.groupby("Symbol", sort=True):
        reference = float(group["Last"].median())
        min_time, max_time = group["Timestamp"].min(), group["Timestamp"].max()
        skew = float((max_time - min_time).total_seconds())
        for _, quote in group.iterrows():
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                divergence = ((float(quote["Last"]) / reference) - 1.0) * 10000 if reference else float("nan")
            age_raw = float((now - quote["Timestamp"]).total_seconds())
            future_timestamp = age_raw < 0
            age = max(0.0, age_raw)
            flags = []
            if not np.isfinite(divergence):
                flags.append("NONFINITE_DIVERGENCE")
            elif abs(divergence) > price_tolerance_bps:
                flags.append("PRICE_OUTLIER")
            if skew > max_timestamp_skew_seconds:
                flags.append("TIMESTAMP_SKEW")
            if age > stale_after_seconds:
                flags.append("STALE")
            if future_timestamp:
                flags.append("FUTURE_TIMESTAMP")
            rows.append({
                **quote.to_dict(),
                "Consensus Median": reference,
                "Divergence (bps)": divergence,
                "Age (sec)": age,
                "Symbol Timestamp Skew (sec)": skew,
                "Quality": "|".join(flags) if flags else "OK",
            })
    return pd.DataFrame(rows).sort_values(["Symbol", "Provider"]).reset_index(drop=True)


def summarize_provider_reliability(reconciliation: pd.DataFrame) -> pd.DataFrame:
    """Summarize observable quote-quality outcomes by provider; not a predictive score."""
    required = {"Symbol", "Provider", "Divergence (bps)", "Age (sec)", "Quality"}
    if not isinstance(reconciliation, pd.DataFrame):
        raise ValueError("Reconciliation input must be a pandas DataFrame.")
    if reconciliation.columns.has_duplicates:
        raise ValueError("Reconciliation columns must be unique.")
    if reconciliation.empty:
        raise ValueError("Reconciliation input cannot be empty.")
    missing = required - set(reconciliation.columns)
    if missing:
        raise ValueError("Reconciliation input missing: " + ", ".join(sorted(missing)))
    frame = reconciliation.copy()
    for column in ("Symbol", "Provider", "Quality"):
        frame[column] = frame[column].astype("string").str.strip()
        if frame[column].isna().any() or frame[column].eq("").any():
            raise ValueError(f"{column} must contain non-empty values.")
    for column in ("Divergence (bps)", "Age (sec)"):
        raw = frame[column]
        if raw.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} cannot contain boolean values.")
        parsed = pd.to_numeric(raw, errors="coerce")
        if parsed.isna().any() or not np.isfinite(parsed.to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite numeric values.")
        if column == "Age (sec)" and (parsed < 0).any():
            raise ValueError("Age (sec) cannot be negative.")
        frame[column] = parsed.astype(float)
    rows = []
    for provider, group in frame.groupby("Provider", sort=True):
        flags = group["Quality"].fillna("").astype(str)
        tokens = flags.map(lambda value: set(filter(None, value.split("|"))))
        clean = flags.eq("OK")
        divergence = group["Divergence (bps)"].abs()
        rows.append({
            "Provider": provider,
            "Quote_Rows": int(len(group)),
            "Symbol_Coverage": int(group["Symbol"].nunique()),
            "Clean_Rows": int(clean.sum()),
            "Flagged_Rows": int((~clean).sum()),
            "Clean_Rate_Pct": float(clean.mean() * 100.0),
            "Price_Outlier_Rows": int(tokens.map(lambda value: "PRICE_OUTLIER" in value).sum()),
            "Stale_Rows": int(tokens.map(lambda value: "STALE" in value).sum()),
            "Future_Timestamp_Rows": int(tokens.map(lambda value: "FUTURE_TIMESTAMP" in value).sum()),
            "Timestamp_Skew_Rows": int(tokens.map(lambda value: "TIMESTAMP_SKEW" in value).sum()),
            "Median_Abs_Divergence_Bps": float(divergence.median()),
            "Max_Abs_Divergence_Bps": float(divergence.max()),
            "Median_Age_Seconds": float(group["Age (sec)"].median()),
        })
    result = pd.DataFrame(rows)
    numeric = result.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Provider reliability summary contains non-finite values.")
    return result.sort_values(
        ["Clean_Rate_Pct", "Symbol_Coverage", "Quote_Rows", "Provider"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def build_session_calendar(
    start_date: date,
    end_date: date,
    timezone_name: str = "Asia/Jakarta",
    open_time: time = time(9, 0),
    close_time: time = time(16, 0),
    weekdays: tuple[int, ...] = (0, 1, 2, 3, 4),
    holidays: pd.DataFrame | None = None,
    calendar_name: str = "Configurable reference",
) -> pd.DataFrame:
    """Generate configurable local sessions. Holidays must be supplied; this is not an official exchange calendar."""
    if not isinstance(start_date, date) or not isinstance(end_date, date):
        raise ValueError("Start and end dates must be date values.")
    if end_date < start_date:
        raise ValueError("End date must be on or after start date.")
    if not isinstance(calendar_name, str) or not calendar_name.strip():
        raise ValueError("Calendar name must be a non-empty string.")
    if (end_date - start_date).days > 3660:
        raise ValueError("Calendar range cannot exceed 10 years.")
    if (not isinstance(weekdays, tuple) or not weekdays
            or any(isinstance(day, bool) or not isinstance(day, int) or day < 0 or day > 6 for day in weekdays)
            or len(set(weekdays)) != len(weekdays)):
        raise ValueError("Weekdays must be a unique non-empty tuple of integers from 0 to 6.")
    if not isinstance(open_time, time) or not isinstance(close_time, time):
        raise ValueError("Session open and close must be local time values.")
    if open_time.tzinfo is not None or close_time.tzinfo is not None:
        raise ValueError("Session times must be timezone-naive local times.")
    if close_time <= open_time:
        raise ValueError("Close time must be later than open time; overnight sessions are not supported.")
    try:
        zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {timezone_name}") from exc
    holiday_map: dict[date, str] = {}
    if holidays is not None and not isinstance(holidays, pd.DataFrame):
        raise ValueError("Holiday input must be a dataframe.")
    if holidays is not None and not holidays.empty:
        cols = _column_map(holidays)
        date_col = next((cols[k] for k in ("date", "holiday date") if k in cols), None)
        if date_col is None:
            raise ValueError("Holiday file requires a Date column.")
        desc_col = next((cols[k] for k in ("description", "holiday", "name") if k in cols), None)
        parsed_dates = pd.to_datetime(holidays[date_col], errors="coerce")
        if parsed_dates.isna().any():
            raise ValueError("Every holiday row must contain a valid date.")
        if parsed_dates.dt.date.duplicated().any():
            raise ValueError("Holiday dates must be unique.")
        for (_, row), parsed in zip(holidays.iterrows(), parsed_dates):
            holiday_map[parsed.date()] = str(row[desc_col]).strip() if desc_col and pd.notna(row[desc_col]) else "Holiday"
    rows = []
    current = start_date
    while current <= end_date:
        if current.weekday() in weekdays:
            holiday = holiday_map.get(current)
            local_open = datetime.combine(current, open_time, tzinfo=zone)
            local_close = datetime.combine(current, close_time, tzinfo=zone)
            rows.append({
                "Calendar": calendar_name,
                "Date": current.isoformat(),
                "Weekday": current.strftime("%A"),
                "Status": "HOLIDAY" if holiday else "SESSION",
                "Description": holiday or "",
                "Open Local": local_open.isoformat() if not holiday else "",
                "Close Local": local_close.isoformat() if not holiday else "",
                "Open UTC": local_open.astimezone(ZoneInfo("UTC")).isoformat() if not holiday else "",
                "Close UTC": local_close.astimezone(ZoneInfo("UTC")).isoformat() if not holiday else "",
                "Timezone": timezone_name,
            })
        current += timedelta(days=1)
    return pd.DataFrame(rows)


def market_data_reconciliation_page() -> None:
    st.title("Multi-Provider Market Data Reconciliation & Exchange Calendar")
    st.caption("Provider-supplied quote comparison, timestamp quality checks and configurable session calendars. Reference analytics only.")
    tab_quotes, tab_calendar, tab_quality = st.tabs(["Provider Reconciliation", "Session Calendar", "Data Quality"])
    with tab_quotes:
        st.subheader("Cross-provider quote comparison")
        uploaded = st.file_uploader("Upload quote snapshot CSV", type=["csv"], key="mdr_quotes")
        st.caption("Required columns: Symbol, Provider, Last, Timestamp. Optional: Bid, Ask, Volume.")
        tolerance = st.number_input("Price tolerance (bps)", min_value=0.0, max_value=10000.0, value=50.0, step=5.0)
        skew_limit = st.number_input("Maximum timestamp skew (seconds)", min_value=0, value=900, step=60)
        stale_limit = st.number_input("Stale threshold (seconds)", min_value=0, value=3600, step=300)
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                result = reconcile_quotes(raw, tolerance, int(skew_limit), int(stale_limit))
                c1, c2, c3 = st.columns(3)
                c1.metric("Quote rows", f"{len(result):,}")
                c2.metric("Symbols", f"{result['Symbol'].nunique():,}")
                c3.metric("Flagged rows", f"{int(result['Quality'].ne('OK').sum()):,}")
                st.dataframe(result, use_container_width=True, hide_index=True)
                provider_summary = summarize_provider_reliability(result)
                st.subheader("Provider reliability diagnostics")
                st.caption("Descriptive quality outcomes for this uploaded snapshot; coverage and clean rate are not independent provider ratings.")
                st.dataframe(provider_summary, use_container_width=True, hide_index=True)
                st.download_button("Download provider diagnostics CSV", provider_summary.to_csv(index=False).encode("utf-8"), "provider_reliability_diagnostics.csv", "text/csv")
                st.download_button("Download reconciliation CSV", result.to_csv(index=False).encode("utf-8"), "market_data_reconciliation.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
        else:
            st.info("Upload snapshots from two or more providers to compare price dispersion and timestamp skew.")
    with tab_calendar:
        st.subheader("Configurable exchange session calendar")
        c1, c2, c3 = st.columns(3)
        calendar_name = c1.text_input("Calendar label", "IDX reference session")
        timezone_name = c2.text_input("IANA timezone", "Asia/Jakarta")
        weekdays_label = c3.multiselect("Trading weekdays", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], ["Mon", "Tue", "Wed", "Thu", "Fri"])
        weekday_ids = tuple(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(x) for x in weekdays_label)
        c4, c5, c6, c7 = st.columns(4)
        start = c4.date_input("Start date", date.today())
        end = c5.date_input("End date", date.today() + timedelta(days=30))
        open_value = c6.time_input("Local open", time(9, 0))
        close_value = c7.time_input("Local close", time(16, 0))
        holiday_file = st.file_uploader("Optional holiday CSV (Date, Description)", type=["csv"], key="mdr_holidays")
        if st.button("Generate session calendar", key="mdr_build_calendar"):
            try:
                holiday_frame = pd.read_csv(holiday_file) if holiday_file is not None else None
                calendar = build_session_calendar(start, end, timezone_name, open_value, close_value, weekday_ids, holiday_frame, calendar_name)
                st.session_state["mdr_calendar"] = calendar
            except Exception as exc:
                st.error(str(exc))
        calendar = st.session_state.get("mdr_calendar")
        if calendar is not None:
            st.dataframe(calendar, use_container_width=True, hide_index=True)
            st.download_button("Download session calendar CSV", calendar.to_csv(index=False).encode("utf-8"), "exchange_session_calendar.csv", "text/csv")
        st.caption("Holidays are only recognized when supplied by the user. Verify official exchange notices before operational use.")
    with tab_quality:
        st.subheader("Quality rules and interpretation")
        st.markdown(
            "- **PRICE_OUTLIER**: provider last price deviates from the symbol median beyond configured basis points.\n"
            "- **TIMESTAMP_SKEW**: newest and oldest provider timestamps for a symbol exceed the configured interval.\n"
            "- **STALE**: quote age exceeds the configured threshold at analysis time.\n"
            "- **OK**: no configured rule was breached; this does not certify accuracy or executability."
        )
        st.warning("This module does not establish an official consolidated tape, independent provider quality, exchange-authorized holiday schedule, or executable bid/ask. Input timestamps and provider labels remain user-supplied.")

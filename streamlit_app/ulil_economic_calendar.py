from __future__ import annotations

import io
import math
import os
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st


FRED_RELEASE_DATES_URL = "https://api.stlouisfed.org/fred/releases/dates"
MAX_CALENDAR_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_CALENDAR_ROWS = 50_000
CALENDAR_COLUMNS = [
    "Date", "Event", "Country", "Currency", "Impact",
    "Forecast", "Previous", "Actual", "Source",
]
_COLUMN_ALIASES = {
    "date": "Date", "release_date": "Date", "event_date": "Date",
    "event": "Event", "title": "Event", "release": "Event",
    "release_name": "Event", "name": "Event",
    "country": "Country", "region": "Country",
    "currency": "Currency", "ccy": "Currency",
    "impact": "Impact", "importance": "Impact",
    "forecast": "Forecast", "consensus": "Forecast",
    "previous": "Previous", "prior": "Previous",
    "actual": "Actual", "result": "Actual",
    "source": "Source", "provider": "Source",
}
_ALLOWED_IMPACT = {"HIGH", "MEDIUM", "LOW", "UNKNOWN"}


def normalize_calendar_csv(content: bytes, max_rows: int = MAX_CALENDAR_ROWS) -> pd.DataFrame:
    """Parse and validate an uploaded economic calendar CSV into a stable schema."""
    if not isinstance(content, (bytes, bytearray)):
        raise ValueError("Isi CSV harus berupa bytes.")
    if not content:
        raise ValueError("Berkas CSV kosong.")
    if len(content) > MAX_CALENDAR_UPLOAD_BYTES:
        raise ValueError("Ukuran CSV melebihi batas 5 MB.")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or not 1 <= max_rows <= MAX_CALENDAR_ROWS:
        raise ValueError("Batas baris harus integer antara 1 dan 50.000.")
    try:
        raw = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise ValueError(f"CSV tidak dapat dibaca: {type(exc).__name__}.") from exc
    if raw.empty:
        raise ValueError("CSV tidak memiliki baris data.")
    if len(raw) > max_rows:
        raise ValueError(f"Jumlah baris melebihi batas {max_rows:,}.")
    rename = {}
    for column in raw.columns:
        key = str(column).strip().casefold().replace(" ", "_").replace("-", "_")
        canonical = _COLUMN_ALIASES.get(key)
        if canonical:
            if canonical in rename.values():
                raise ValueError(f"Kolom duplikat untuk field {canonical}.")
            rename[column] = canonical
    raw = raw.rename(columns=rename)
    if "Date" not in raw.columns or "Event" not in raw.columns:
        raise ValueError("CSV must include Date and Event columns.")
    for column in raw.columns:
        if column not in CALENDAR_COLUMNS:
            raw = raw.drop(columns=[column])
    for column in CALENDAR_COLUMNS:
        if column not in raw.columns:
            raw[column] = ""
    raw = raw[CALENDAR_COLUMNS].copy()
    for column in CALENDAR_COLUMNS:
        raw[column] = raw[column].astype(str).str.strip()
    parsed_dates = pd.to_datetime(raw["Date"], errors="coerce", utc=True)
    invalid_dates = parsed_dates.isna()
    if invalid_dates.any():
        raise ValueError(f"{int(invalid_dates.sum())} baris memiliki tanggal yang tidak valid.")
    if raw["Event"].eq("").any():
        raise ValueError("Kolom Event tidak boleh kosong.")
    for column in ("Event", "Country", "Currency", "Impact", "Forecast", "Previous", "Actual", "Source"):
        if raw[column].str.len().gt(500 if column == "Event" else 100).any():
            raise ValueError(f"Ada nilai terlalu panjang pada kolom {column}.")
    raw["Date"] = parsed_dates.dt.tz_convert(None).dt.normalize()
    raw["Impact"] = raw["Impact"].str.upper().replace("", "UNKNOWN")
    invalid_impact = ~raw["Impact"].isin(_ALLOWED_IMPACT)
    if invalid_impact.any():
        raise ValueError("Impact hanya boleh HIGH, MEDIUM, LOW, atau UNKNOWN.")
    raw["Source"] = raw["Source"].replace("", "User import")
    impact_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "UNKNOWN": 3}
    raw["_impact_rank"] = raw["Impact"].map(impact_rank)
    return raw.drop_duplicates(subset=["Date", "Event", "Country", "Currency"]).sort_values(
        ["Date", "_impact_rank", "Event"], ascending=[True, True, True], kind="stable"
    ).drop(columns=["_impact_rank"]).reset_index(drop=True)


def filter_calendar(frame: pd.DataFrame, start: date, end: date, impacts=None, countries=None) -> pd.DataFrame:
    """Return a date/impact/country-filtered copy without mutating the source frame."""
    if start > end:
        raise ValueError("Start date must be on or before end date.")
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Calendar harus berupa DataFrame.")
    required = {"Date", "Event", "Impact", "Country"}
    if not required.issubset(frame.columns):
        raise ValueError("Calendar tidak memiliki skema kolom yang diperlukan.")
    result = frame.copy()
    dates = pd.to_datetime(result["Date"], errors="coerce")
    result = result.loc[dates.notna()].copy()
    dates = pd.to_datetime(result["Date"], errors="coerce")
    result = result.loc[dates.dt.date.between(start, end)].copy()
    if impacts is not None:
        selected = {str(value).strip().upper() for value in impacts}
        result = result[result["Impact"].astype(str).str.upper().isin(selected)]
    if countries is not None:
        selected = {str(value).strip().casefold() for value in countries}
        result = result[result["Country"].astype(str).str.casefold().isin(selected)]
    return result.reset_index(drop=True)


def normalize_release_dates(payload: dict) -> pd.DataFrame:
    """Validate and normalize FRED release-date payloads without inventing events."""
    records = payload.get("release_dates", []) if isinstance(payload, dict) else []
    rows = []
    for item in records:
        if not isinstance(item, dict):
            continue
        raw_date = item.get("date")
        release_id = item.get("release_id")
        name = item.get("release_name") or item.get("name")
        parsed = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(parsed) or not name:
            continue
        rows.append({
            "Date": parsed.normalize(),
            "Event": str(name).strip(),
            "Release": str(name).strip(),
            "Country": "",
            "Currency": "",
            "Impact": "UNKNOWN",
            "Forecast": "",
            "Previous": "",
            "Actual": "",
            "Source": "FRED",
            "Release ID": str(release_id) if release_id is not None else "",
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=CALENDAR_COLUMNS + ["Release", "Release ID"])
    return frame.drop_duplicates(subset=["Date", "Event", "Release ID"]).sort_values(
        ["Date", "Event"], kind="stable"
    ).reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fred_release_dates(api_key: str, realtime_start: str, realtime_end: str) -> pd.DataFrame:
    """Fetch official FRED release dates for the selected real-time date window."""
    if not api_key or not api_key.strip():
        raise ValueError("FRED API key is required.")
    all_records = []
    page_size = 1000
    max_records = 10_000
    for offset in range(0, max_records, page_size):
        response = requests.get(
            FRED_RELEASE_DATES_URL,
            params={
                "api_key": api_key.strip(),
                "file_type": "json",
                "include_release_dates_with_no_data": "true",
                "sort_order": "asc",
                "limit": page_size,
                "offset": offset,
                "realtime_start": realtime_start,
                "realtime_end": realtime_end,
            },
            timeout=30,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"FRED API returned HTTP {response.status_code}: {response.text[:300]}")
        payload = response.json()
        if not isinstance(payload, dict) or "error_code" in payload:
            message = payload.get("error_message", "FRED API request failed") if isinstance(payload, dict) else "Invalid FRED response"
            raise RuntimeError(str(message))
        records = payload.get("release_dates", [])
        if not isinstance(records, list):
            raise RuntimeError("FRED API returned an invalid release_dates payload.")
        all_records.extend(records)
        if len(records) < page_size:
            break
    return normalize_release_dates({"release_dates": all_records})


def calculate_calendar_surprises(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate actual-versus-consensus surprises for numeric event observations.

    Surprise is Actual minus Forecast in the provider's reported units. Percentage
    surprise is omitted when consensus is zero or either value is unavailable.
    The sign is not interpreted as economically positive or negative.
    """
    required = {"Date", "Event", "Forecast", "Actual"}
    if not isinstance(frame, pd.DataFrame) or not required.issubset(frame.columns):
        raise ValueError("Calendar must include Date, Event, Forecast and Actual columns.")
    result = frame.copy()
    def parse_numeric(value):
        if value is None or pd.isna(value):
            return float("nan")
        raw = str(value).strip().replace(",", "")
        if not raw or raw.casefold() in {"n/a", "na", "--", "null"}:
            return float("nan")
        if raw.endswith("%"):
            raw = raw[:-1].strip()
        try:
            number = float(raw)
        except (TypeError, ValueError):
            return float("nan")
        return number if math.isfinite(number) else float("nan")
    forecast = result["Forecast"].map(parse_numeric)
    actual = result["Actual"].map(parse_numeric)
    result["Forecast numeric"] = forecast
    result["Actual numeric"] = actual
    result["Surprise"] = actual - forecast
    result["Surprise % of consensus"] = ((actual - forecast) / forecast.abs() * 100.0).where(forecast.ne(0))
    result["Surprise status"] = "PENDING / UNAVAILABLE"
    valid = actual.notna() & forecast.notna()
    result.loc[valid, "Surprise status"] = "IN LINE"
    result.loc[valid & result["Surprise"].gt(0), "Surprise status"] = "ABOVE CONSENSUS"
    result.loc[valid & result["Surprise"].lt(0), "Surprise status"] = "BELOW CONSENSUS"
    return result

def calculate_surprise_history(
    frame: pd.DataFrame,
    lookback: int = 20,
    min_history: int = 5,
) -> pd.DataFrame:
    """Add expanding/rolling historical surprise z-scores without look-ahead.

    Observations are grouped by normalized event, country and currency. Each
    row is standardized only against earlier reported surprises in its group.
    A score is emitted only after min_history prior observations and when the
    prior-window sample standard deviation is finite and non-zero.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Surprise history must be a DataFrame.")
    required = {"Date", "Event", "Country", "Currency", "Forecast", "Actual"}
    if not required.issubset(frame.columns):
        raise ValueError("Surprise history requires Date, Event, Country, Currency, Forecast and Actual.")
    if isinstance(lookback, bool) or not isinstance(lookback, int) or not 5 <= lookback <= 250:
        raise ValueError("Lookback must be an integer from 5 to 250.")
    if isinstance(min_history, bool) or not isinstance(min_history, int) or not 3 <= min_history <= lookback:
        raise ValueError("Minimum history must be an integer from 3 to lookback.")
    result = calculate_calendar_surprises(frame)
    result["_event_key"] = result["Event"].astype(str).str.strip().str.casefold()
    result["_country_key"] = result["Country"].fillna("").astype(str).str.strip().str.casefold()
    result["_currency_key"] = result["Currency"].fillna("").astype(str).str.strip().str.upper()
    result["_date_key"] = pd.to_datetime(result["Date"], errors="coerce", utc=True)
    result["_row_order"] = range(len(result))
    if result["_date_key"].isna().any():
        raise ValueError("Surprise history contains invalid or missing dates.")
    if result["_event_key"].eq("").any():
        raise ValueError("Surprise history contains blank event names.")
    result = result.sort_values(["_date_key", "_row_order"], kind="stable")
    result["Prior surprise mean"] = float("nan")
    result["Prior surprise std"] = float("nan")
    result["Historical surprise z-score"] = float("nan")
    keys = ["_event_key", "_country_key", "_currency_key"]
    for _, group in result.groupby(keys, dropna=False, sort=False):
        prior_values = []
        # All observations sharing a release date use the same strictly-prior
        # baseline. Same-day rows are appended only after every row for that
        # date has been scored, avoiding an artificial intra-day ordering.
        for _, same_date in group.groupby("_date_key", sort=True):
            history = pd.Series(prior_values[-lookback:], dtype="float64")
            if len(history) >= min_history:
                mean = float(history.mean())
                std = float(history.std(ddof=1))
                if math.isfinite(std) and std > 0:
                    current = pd.to_numeric(same_date["Surprise"], errors="coerce")
                    result.loc[same_date.index, "Prior surprise mean"] = mean
                    result.loc[same_date.index, "Prior surprise std"] = std
                    result.loc[same_date.index, "Historical surprise z-score"] = (current - mean) / std
            current_values = pd.to_numeric(same_date["Surprise"], errors="coerce").dropna().tolist()
            prior_values.extend(float(value) for value in current_values if math.isfinite(float(value)))
    result = result.sort_values("_row_order", kind="stable").drop(
        columns=["_event_key", "_country_key", "_currency_key", "_date_key", "_row_order"]
    )
    result["Historical surprise signal"] = "INSUFFICIENT HISTORY"
    valid = result["Historical surprise z-score"].notna()
    result.loc[valid, "Historical surprise signal"] = "NORMAL RANGE"
    result.loc[valid & result["Historical surprise z-score"].abs().ge(2), "Historical surprise signal"] = "UNUSUAL (|Z| >= 2)"
    return result.reset_index(drop=True)

def economic_calendar_page() -> None:
    st.title("GLOBAL ECONOMIC RELEASE CALENDAR")
    st.caption("Official FRED release-date feed plus validated user-imported events. Dates are provider-supplied; this page does not forecast release times or market impact.")
    today = date.today()
    left, right = st.columns(2)
    with left:
        start = st.date_input("Start date", value=today, key="fred_calendar_start")
    with right:
        end = st.date_input("End date", value=today + timedelta(days=90), key="fred_calendar_end")
    if start > end:
        st.error("Start date must be on or before end date.")
        return

    saved_key = ""
    try:
        saved_key = st.secrets.get("FRED_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input(
        "FRED API key",
        value=saved_key or os.getenv("FRED_API_KEY", ""),
        type="password",
        help="Store FRED_API_KEY in Streamlit Secrets for deployment. The key is not written to the repository.",
        key="fred_calendar_api_key",
    )
    if st.button("LOAD OFFICIAL RELEASE DATES", type="primary", key="load_fred_release_dates"):
        try:
            with st.spinner("Loading official FRED release dates…"):
                frame = fetch_fred_release_dates(api_key, start.isoformat(), end.isoformat())
            if not frame.empty:
                frame = frame[(frame["Date"].dt.date >= start) & (frame["Date"].dt.date <= end)]
            st.session_state["fred_release_calendar"] = frame
            st.session_state["fred_release_calendar_window"] = (start.isoformat(), end.isoformat())
        except Exception as exc:
            st.error(f"FRED calendar unavailable: {type(exc).__name__}: {exc}")

    fred_frame = st.session_state.get("fred_release_calendar", pd.DataFrame())
    if not fred_frame.empty and st.session_state.get("fred_release_calendar_window") == (start.isoformat(), end.isoformat()):
        st.metric("OFFICIAL RELEASE DATES", len(fred_frame))
        st.dataframe(fred_frame, use_container_width=True, hide_index=True)
        st.download_button("EXPORT FRED CALENDAR CSV", fred_frame.to_csv(index=False).encode("utf-8"),
                           "fred_economic_release_calendar.csv", "text/csv")
    elif not api_key:
        st.info("Masukkan FRED API key untuk mengambil jadwal resmi. Anda juga dapat mengimpor kalender CSV di bawah.")

    st.subheader("Import external economic calendar")
    upload = st.file_uploader("Calendar CSV (Date and Event required)", type=["csv"], key="global_economic_calendar_csv")
    if upload:
        try:
            imported = normalize_calendar_csv(upload.getvalue())
            st.session_state["imported_economic_calendar"] = imported
            st.success(f"{len(imported):,} event valid berhasil dimuat.")
        except Exception as exc:
            st.error(f"Calendar CSV ditolak: {type(exc).__name__}: {exc}")
    imported = st.session_state.get("imported_economic_calendar", pd.DataFrame())
    if not imported.empty:
        c1, c2 = st.columns(2)
        with c1:
            impact_options = sorted(imported["Impact"].unique().tolist())
            selected_impacts = st.multiselect("Impact", impact_options, default=impact_options, key="calendar_impact_filter")
        with c2:
            country_options = sorted(value for value in imported["Country"].unique().tolist() if value)
            selected_countries = st.multiselect("Country", country_options, default=country_options, key="calendar_country_filter")
        filtered = filter_calendar(imported, start, end, selected_impacts, selected_countries if country_options else None)
        st.metric("IMPORTED EVENTS IN SELECTED WINDOW", len(filtered))
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        if {"Forecast", "Actual"}.issubset(filtered.columns):
            st.subheader("Actual vs consensus surprise monitor")
            st.caption("Historical z-score compares each release only with prior observations for the same event, country and currency. Requires at least five prior observations; it is a statistical outlier flag, not a market-direction or trading signal.")
            # Build the historical baseline from the full imported dataset first.
            # Applying the visible date filter before this calculation would discard
            # earlier releases and bias/disable the prior-observation z-score.
            full_history = calculate_surprise_history(imported)
            surprise_frame = filter_calendar(
                full_history, start, end, selected_impacts,
                selected_countries if country_options else None,
            )
            completed_surprises = surprise_frame[surprise_frame["Surprise status"] != "PENDING / UNAVAILABLE"]
            s1, s2, s3 = st.columns(3)
            s1.metric("REPORTED EVENTS", f"{len(completed_surprises):,}")
            above_count = int(completed_surprises["Surprise status"].eq("ABOVE CONSENSUS").sum())
            below_count = int(completed_surprises["Surprise status"].eq("BELOW CONSENSUS").sum())
            s2.metric("ABOVE CONSENSUS", f"{above_count:,}")
            s3.metric("BELOW CONSENSUS", f"{below_count:,}")
            st.dataframe(surprise_frame, use_container_width=True, hide_index=True)
            st.download_button("EXPORT SURPRISE ANALYSIS CSV", surprise_frame.to_csv(index=False).encode("utf-8"), "ulil_economic_surprise_analysis.csv", "text/csv")
            st.caption("Surprise = Actual minus Forecast in provider-reported units. A positive surprise is not automatically economically favorable; interpretation depends on the indicator and market regime.")
        st.download_button("EXPORT FILTERED CALENDAR CSV", filtered.to_csv(index=False).encode("utf-8"),
                           "ulil_filtered_economic_calendar.csv", "text/csv")
    st.caption("FRED dates are release dates, not guaranteed publication times. Coverage, revisions, and release schedules are controlled by source agencies. No surprise-index, consensus, or actual-versus-forecast values are fabricated.")

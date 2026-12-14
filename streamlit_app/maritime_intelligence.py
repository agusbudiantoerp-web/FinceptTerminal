from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd
import requests
import streamlit as st


WIKIDATA_ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "ULIL-Terminal/1.0 (public maritime port catalogue)"
PORT_COLUMNS = ["Name", "Country", "UN/LOCODE", "Latitude", "Longitude", "Source", "Wikidata URL"]


def _sparql_literal(value: str) -> str:
    """Escape user text before embedding it in a SPARQL string literal."""
    raw = str(value).strip()
    if not raw or len(raw) > 100:
        raise ValueError("Enter a port name between 1 and 100 characters.")
    if any(ord(char) < 32 for char in raw):
        raise ValueError("Control characters are not allowed in a port search.")
    return raw.replace("\\", "\\\\").replace('"', '\\"')


def normalize_wikidata_ports(payload: Any, limit: int = 50) -> pd.DataFrame:
    """Normalize Wikidata SPARQL port bindings and reject invalid coordinates."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("Port result limit must be an integer from 1 to 100.")
    if not isinstance(payload, dict):
        raise ValueError("Wikidata response must be a JSON object.")
    bindings = payload.get("results", {}).get("bindings", [])
    if not isinstance(bindings, list):
        raise ValueError("Wikidata response has no valid results.bindings list.")
    rows = []
    for item in bindings[:limit]:
        if not isinstance(item, dict):
            continue
        def field(name: str) -> str:
            node = item.get(name, {})
            return str(node.get("value", "")).strip() if isinstance(node, dict) else ""
        name, coord = field("portLabel"), field("coord")
        match = re.fullmatch(r"Point\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", coord)
        if not name or not match:
            continue
        try:
            longitude, latitude = float(match.group(1)), float(match.group(2))
        except ValueError:
            continue
        if not (math.isfinite(latitude) and math.isfinite(longitude)
                and -90 <= latitude <= 90 and -180 <= longitude <= 180):
            continue
        uri = field("port")
        if not uri.startswith("http://www.wikidata.org/entity/") and not uri.startswith("https://www.wikidata.org/entity/"):
            uri = ""
        rows.append({
            "Name": name,
            "Country": field("countryLabel"),
            "UN/LOCODE": field("unlocode").upper(),
            "Latitude": latitude,
            "Longitude": longitude,
            "Source": "Wikidata",
            "Wikidata URL": uri,
        })
    frame = pd.DataFrame(rows, columns=PORT_COLUMNS)
    if frame.empty:
        return frame
    frame = frame.drop_duplicates(subset=["UN/LOCODE", "Name", "Latitude", "Longitude"], keep="first")
    return frame.sort_values(["Country", "Name"], na_position="last").reset_index(drop=True)



def ports_to_geojson(frame: pd.DataFrame) -> dict:
    """Convert validated port rows to GeoJSON Point features for GIS workflows."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Port records must be a pandas DataFrame.")
    required = {"Name", "Country", "UN/LOCODE", "Latitude", "Longitude", "Source", "Wikidata URL"}
    if not required.issubset(frame.columns):
        raise ValueError("Port records are missing required catalogue columns.")
    features = []
    for row in frame.to_dict(orient="records"):
        try:
            latitude, longitude = float(row["Latitude"]), float(row["Longitude"])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(latitude) and math.isfinite(longitude)
                and -90 <= latitude <= 90 and -180 <= longitude <= 180):
            continue
        properties = {
            "name": str(row.get("Name", "")),
            "country": str(row.get("Country", "")),
            "unlocode": str(row.get("UN/LOCODE", "")),
            "source": str(row.get("Source", "")),
            "source_url": _safe_source_url(row.get("Wikidata URL", "")),
        }
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [longitude, latitude]},
            "properties": properties,
        })
    return {"type": "FeatureCollection", "features": features}


def _safe_source_url(value: object) -> str:
    from urllib.parse import urlparse
    raw = str(value or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or parsed.netloc not in {"www.wikidata.org", "wikidata.org"}:
        return ""
    return raw


def build_port_name_query(name: str, limit: int = 50) -> str:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("Port result limit must be an integer from 1 to 100.")
    literal = _sparql_literal(name)
    return f'''
SELECT DISTINCT ?port ?portLabel ?countryLabel ?coord ?unlocode WHERE {{
  ?port wdt:P31/wdt:P279* wd:Q44782 .
  ?port wdt:P625 ?coord .
  ?port rdfs:label ?label .
  FILTER(LANG(?label) = "en") .
  FILTER(CONTAINS(LCASE(?label), LCASE("{literal}"))) .
  OPTIONAL {{ ?port wdt:P17 ?country . }}
  OPTIONAL {{ ?port wdt:P1937 ?unlocode . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}} LIMIT {limit}
'''.strip()


@st.cache_data(ttl=86400, show_spinner=False)
def search_wikidata_ports(name: str, limit: int = 50) -> pd.DataFrame:
    query = build_port_name_query(name, limit)
    response = requests.get(
        WIKIDATA_ENDPOINT,
        params={"query": query, "format": "json"},
        headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
        timeout=25,
        allow_redirects=False,
    )
    if 300 <= response.status_code < 400:
        raise RuntimeError("Wikidata returned an unexpected redirect; request blocked.")
    response.raise_for_status()
    return normalize_wikidata_ports(response.json(), limit=limit)


def maritime_port_catalog_page() -> None:
    st.subheader("GLOBAL MARITIME PORT DIRECTORY")
    st.caption("Public port discovery from Wikidata: port name, country, coordinates and UN/LOCODE where available. Directory metadata is not live port activity or vessel AIS.")
    left, right = st.columns([3, 1])
    with left:
        query = st.text_input("Port or city name", "Singapore", key="ulil_port_search")
    with right:
        limit = st.selectbox("Maximum records", [10, 25, 50, 100], index=2, key="ulil_port_limit")
    if st.button("SEARCH PUBLIC PORT CATALOGUE", type="primary", key="ulil_port_search_button"):
        if not query.strip():
            st.error("Enter a port or city name.")
        else:
            try:
                with st.spinner("Searching Wikidata public port catalogue..."):
                    st.session_state["ulil_port_results"] = search_wikidata_ports(query.strip(), int(limit))
                st.session_state["ulil_port_query"] = query.strip()
                st.session_state.pop("ulil_port_error", None)
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                st.session_state["ulil_port_error"] = str(exc)
                st.session_state["ulil_port_results"] = pd.DataFrame(columns=PORT_COLUMNS)
    if st.session_state.get("ulil_port_error"):
        st.error("Port catalogue request failed: " + st.session_state["ulil_port_error"])
    frame = st.session_state.get("ulil_port_results", pd.DataFrame(columns=PORT_COLUMNS))
    if isinstance(frame, pd.DataFrame) and not frame.empty:
        a, b, c = st.columns(3)
        a.metric("PORT RECORDS", f"{len(frame):,}")
        b.metric("COUNTRIES", f"{frame['Country'].replace('', pd.NA).nunique():,}")
        c.metric("UN/LOCODE AVAILABLE", f"{(frame['UN/LOCODE'] != '').sum():,}")
        st.dataframe(frame, use_container_width=True, hide_index=True,
                     column_config={"Wikidata URL": st.column_config.LinkColumn("Source record", display_text="Open")})
        st.map(frame.rename(columns={"Latitude": "lat", "Longitude": "lon"})[["lat", "lon"]])
        st.download_button("EXPORT PORT DIRECTORY CSV", frame.to_csv(index=False).encode("utf-8"),
                           "ulil_maritime_port_directory.csv", "text/csv", key="ulil_port_export")
        import json
        geojson = ports_to_geojson(frame)
        st.download_button("EXPORT PORT DIRECTORY GEOJSON", json.dumps(geojson, ensure_ascii=False, indent=2).encode("utf-8"),
                           "ulil_maritime_port_directory.geojson", "application/geo+json", key="ulil_port_geojson_export")
        st.caption("Search: " + str(st.session_state.get("ulil_port_query", "")))
    else:
        st.info("Search for a port or city to populate the public directory.")
    st.caption("Source: Wikidata SPARQL service. Coordinates and UN/LOCODE are shown only when present in the returned record. No live AIS positions, port throughput, congestion, berth availability or vessel schedules are inferred.")

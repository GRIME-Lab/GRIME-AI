#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugin_lib/usgs.py
#
# The USGS Water Data APIs, the same way in every plugin. Only the current
# endpoints (api.waterdata.usgs.gov) are used; the legacy waterservices.usgs.gov
# services are not.
#
#   API key        from the application's key storage (APIKeyManager), never typed
#   NIMS           HIVIS camera list; the stored endpoint when it is a current one
#   OGC API        monitoring locations, time-series metadata, daily values
#   dataretrieval  the USGS package, configured with the stored key

import re
import time

import requests

NIMS_DEFAULT_ENDPOINT = "https://api.waterdata.usgs.gov/nims/v0"
CURRENT_API_HOST = "api.waterdata.usgs.gov"
OGC_API = "https://api.waterdata.usgs.gov/ogcapi/v0"
SERIES_METADATA_ITEMS = f"{OGC_API}/collections/time-series-metadata/items"
MONITORING_LOCATION_ITEMS = f"{OGC_API}/collections/monitoring-locations/items"
DAILY_ITEMS = f"{OGC_API}/collections/daily/items"

API_KEY_HEADER = "X-Api-Key"
RATE_REMAINING_HEADER = "X-RateLimit-Remaining"
GAGE_HEIGHT_CODE = "00065"           # USGS parameter code: gage height, feet
DAILY_MEAN_STATISTIC = "00003"       # USGS statistic code: mean


# ======================================================================================================================
# Key and endpoints
# ======================================================================================================================
def load_usgs_key():
    """The USGS API key from the application's key storage, or "" when none is stored."""
    try:
        from appcore.dialogs.api_keys.api_key_manager import APIKeyManager
        return APIKeyManager().get_usgs_key() or ""
    except Exception:
        return ""


def nims_endpoint():
    """The stored NIMS endpoint when it is on the current API host, else the current default."""
    try:
        from appcore.dialogs.api_keys.api_key_manager import APIKeyManager
        endpoint = (APIKeyManager().get_usgs_endpoint() or "").rstrip("/")
    except Exception:
        endpoint = ""
    return endpoint if CURRENT_API_HOST in endpoint else NIMS_DEFAULT_ENDPOINT


def usgs_session(key=None):
    """A requests session that sends the USGS key. Use it for USGS Water Data hosts only."""
    session = requests.Session()
    key = load_usgs_key() if key is None else key
    if key:
        session.headers[API_KEY_HEADER] = key
    return session


def get_with_retries(session, url, timeout_s, retries, retry_wait_s, params=None, headers=None):
    """GET that retries a connection that fails or times out; raises on HTTP errors."""
    attempts = int(retries) + 1
    for attempt in range(1, attempts + 1):
        try:
            r = session.get(url, params=params, headers=headers, timeout=float(timeout_s))
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts:
                raise
            time.sleep(float(retry_wait_s))


# ======================================================================================================================
# IDs and codes
# ======================================================================================================================
def site_id(nwis_id):
    """'06768000' -> 'USGS-06768000'; an ID that already has an agency prefix is returned as given."""
    text = str(nwis_id or "").strip()
    if not text:
        return ""
    return text if "-" in text else f"USGS-{text}"


def parameter_code(props):
    """The five-digit parameter code of a series record, leading zeros kept."""
    code = str(props.get("parameter_code") or "")
    return code.zfill(5) if code.isdigit() else code


def flatten_qualifier(value):
    """"['ESTIMATED', 'ICE']" or a list -> 'ESTIMATED; ICE'."""
    import pandas as pd
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (list, tuple)):
        items = value
    else:
        text = str(value).strip()
        if text.lower() in ("", "nan", "none", "[]"):
            return ""
        items = re.findall(r"'([^']*)'|\"([^\"]*)\"", text)
        items = [a or b for a, b in items] or [text.strip("[]")]
    return "; ".join(str(i).strip() for i in items if str(i).strip())


# ======================================================================================================================
# dataretrieval
# ======================================================================================================================
def dataretrieval_config(key=None):
    """Context manager applying the stored USGS key (if any) to dataretrieval calls on this thread."""
    import dataretrieval
    kwargs = {"progress": False}
    key = load_usgs_key() if key is None else key
    if key:
        kwargs["api_key"] = key
    return dataretrieval.configure(dataretrieval.Configuration(**kwargs))


def location_lat_lon(row):
    """(lat, lon) from a monitoring-location row: shapely point, [lon, lat], 'POINT (lon lat)', or x/y columns."""
    geom = row.get("geometry")
    if geom is not None and hasattr(geom, "x") and hasattr(geom, "y"):
        return float(geom.y), float(geom.x)
    if isinstance(geom, (list, tuple)) and len(geom) >= 2:
        return float(geom[1]), float(geom[0])
    if isinstance(geom, str):
        m = re.search(r"POINT\s*\(\s*([-\d.eE]+)\s+([-\d.eE]+)", geom)
        if m:
            return float(m.group(2)), float(m.group(1))
    for ylab, xlab in (("y", "x"), ("latitude", "longitude")):
        if row.get(ylab) is not None and row.get(xlab) is not None:
            try:
                return float(row[ylab]), float(row[xlab])
            except (TypeError, ValueError):
                pass
    return None, None


def monitoring_location(site, key=None):
    """
    The monitoring-location record for a site, as a dict of the API's fields, with
    "latitude" and "longitude" added. Raises ValueError when the site is unknown.
    Fields used for gage datums: altitude (feet) and vertical_datum.
    """
    from dataretrieval import waterdata as wd
    site = site_id(site)
    with dataretrieval_config(key):
        df, _meta = wd.get_monitoring_locations(monitoring_location_id=site)
    if df.empty:
        raise ValueError(f"No USGS monitoring location {site}.")
    row = df.iloc[0].to_dict()
    row["latitude"], row["longitude"] = location_lat_lon(row)
    if row["latitude"] is None:
        raise ValueError(f"USGS monitoring location {site} has no coordinates.")
    return row


def daily_values(site, parameter, start, end, statistic=DAILY_MEAN_STATISTIC, key=None):
    """
    [(YYYY-MM-DD, value)] of one daily statistic for one site and parameter, start
    to end inclusive (dates), oldest first. Missing and non-numeric values are left out.
    """
    import pandas as pd
    from dataretrieval import waterdata as wd
    with dataretrieval_config(key):
        df, _meta = wd.get_daily(monitoring_location_id=site_id(site), parameter_code=parameter,
                                 statistic_id=statistic, time=f"{start.isoformat()}/{end.isoformat()}")
    if df.empty or "time" not in df.columns or "value" not in df.columns:
        return []
    out = pd.DataFrame({"date": df["time"].astype(str).str[:10],
                        "value": pd.to_numeric(df["value"], errors="coerce")})
    out = out.dropna().drop_duplicates(subset=["date"]).sort_values("date")
    return list(zip(out["date"], out["value"].astype(float)))

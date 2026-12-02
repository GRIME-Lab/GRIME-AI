#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_common.py
#
# Smart Sample Builder: pieces every other module uses. No Qt here, so the builder core
# runs without the GUI.
#   - Candidate: one thing a data source found (a camera or a sensor series)
#   - RequestLog: every request made, for Provenance.json
#   - distance, time and file helpers

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

# Distances and UTC times come from plugin_lib so every plugin computes them the same way;
# they are re-exported here for the other smart_sample modules.
from plugin_lib.geo_time import EARTH_RADIUS_KM, haversine_km, parse_utc, utc_text, iso_utc  # noqa: F401

try:
    from zoneinfo import ZoneInfo
except ImportError:                     # Python older than 3.9
    ZoneInfo = None

SECONDS_PER_DAY = 86400

KIND_CAMERA = "camera"
KIND_SENSOR = "sensor series"

GROUND_TRUTH = "Ground truth"
DERIVED = "Derived"


# ======================================================================================================================
# What a source found
# ======================================================================================================================
@dataclass
class Candidate:
    """One camera or one sensor series found near the location."""
    kind: str                     # KIND_CAMERA or KIND_SENSOR
    source: str                   # data source name, e.g. "USGS HIVIS"
    id: str                       # camera ID, or the series' time series ID
    label: str                    # what the user sees
    site_id: str = ""             # agency site ID (USGS-06770500); a camera's own gage for a camera
    lat: float = None
    lon: float = None
    distance_km: float = None
    first_utc: datetime = None    # first image or reading
    last_utc: datetime = None     # newest image or reading
    geoconnex_uri: str = ""
    how_found: str = ""
    details: dict = field(default_factory=dict)    # source-specific fields, kept as returned

    @property
    def key(self):
        return f"{self.kind}|{self.source}|{self.id}"


# ======================================================================================================================
# Provenance of requests
# ======================================================================================================================
class RequestLog:
    """
    Every request a build makes: what was asked, when, and a checksum of what came back.
    The responses themselves are held in raw (file name -> bytes) until the sample is written.
    """

    def __init__(self):
        self.entries = []
        self.raw = {}

    def add(self, name, url, params=None, status=None, content=None, suffix=".json", note=""):
        raw_file, digest = "", ""
        if content is not None:
            data = content if isinstance(content, bytes) else str(content).encode("utf-8")
            raw_file = self._unique(safe_name(name) + suffix)
            self.raw[raw_file] = data
            digest = sha256_bytes(data)
        self.entries.append({
            "name": name,
            "url": url,
            "params": {k: str(v) for k, v in (params or {}).items()},
            "status": status,
            "retrieved_utc": utc_text(datetime.now(timezone.utc)),
            "raw_file": f"raw/{raw_file}" if raw_file else "",
            "raw_sha256": digest,
            "note": note,
        })

    def _unique(self, name):
        if name not in self.raw:
            return name
        stem, dot, ext = name.rpartition(".")
        n = 2
        while f"{stem}_{n}.{ext}" in self.raw:
            n += 1
        return f"{stem}_{n}.{ext}"


# ======================================================================================================================
# Distance
# ======================================================================================================================


# ======================================================================================================================
# Time
# ======================================================================================================================


def site_zone(tz_name):
    """A tzinfo for a camera's time zone name (e.g. 'US/Central'), or UTC when unknown."""
    if tz_name and ZoneInfo is not None:
        try:
            return ZoneInfo(tz_name)
        except Exception:
            pass
    try:
        import pytz
        return pytz.timezone(tz_name) if tz_name else timezone.utc
    except Exception:
        return timezone.utc


def local_midnight_utc(day, zone):
    """UTC time of local midnight starting a date. Works for zoneinfo and pytz zones (pytz must localize;
    attaching a pytz zone directly gives its old local mean time offset)."""
    naive = datetime.combine(day, datetime.min.time())
    if hasattr(zone, "localize"):
        return zone.localize(naive).astimezone(timezone.utc)
    return naive.replace(tzinfo=zone).astimezone(timezone.utc)


def local_day(t_utc, zone):
    return t_utc.astimezone(zone).date()


def days_between(first, last):
    """Every date from first to last, inclusive."""
    out, d = [], first
    while d <= last:
        out.append(d)
        d += timedelta(days=1)
    return out


def seconds_text(seconds):
    """'15 min', '1 h 12 min', '1 day' for a duration in seconds."""
    if seconds is None:
        return ""
    s = int(round(seconds))
    days, s = divmod(s, SECONDS_PER_DAY)
    hours, s = divmod(s, 3600)
    minutes, s = divmod(s, 60)
    parts = []
    if days:
        parts.append(f"{days} day" + ("s" if days != 1 else ""))
    if hours:
        parts.append(f"{hours} h")
    if minutes:
        parts.append(f"{minutes} min")
    if s and not days and not hours:
        parts.append(f"{s} s")
    return " ".join(parts) or "0 s"


def iso_duration_seconds(text):
    """Seconds in an ISO 8601 duration such as 'PT1H12M' or 'P1D', else None."""
    import re
    if not text:
        return None
    m = re.fullmatch(r"P(?:(\d+(?:\.\d+)?)D)?(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?",
                     str(text).strip())
    if not m or not any(m.groups()):
        return None
    d, h, mi, s = (float(g) if g else 0.0 for g in m.groups())
    return d * SECONDS_PER_DAY + h * 3600 + mi * 60 + s


# ======================================================================================================================
# Files
# ======================================================================================================================
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk_bytes=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_bytes), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, default=_json_default)
    path.write_text(text, encoding="utf-8")
    return sha256_bytes(text.encode("utf-8"))


def _json_default(value):
    if isinstance(value, datetime):
        return iso_utc(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def safe_name(text):
    """A file-system-safe version of an ID (keeps letters, digits, - and _)."""
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(text)).strip("_") or "item"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugin_lib/geo_time.py
#
# Distances, boxes and UTC times, the same way in every plugin.

import math
from datetime import datetime, timezone

EARTH_RADIUS_KM = 6371.0088          # IUGG mean Earth radius
MIN_COS_LATITUDE = 1e-12             # keeps a box finite at the poles


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points, in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def bbox_around(lat, lon, radius_km):
    """'minlon,minlat,maxlon,maxlat' of the box that contains the circle."""
    dlat = math.degrees(radius_km / EARTH_RADIUS_KM)
    dlon = dlat / max(math.cos(math.radians(lat)), MIN_COS_LATITUDE)
    return f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}"


def to_float(x):
    """A finite float, or None."""
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def point_lat_lon(geometry):
    """(lat, lon) from a GeoJSON point, else (None, None)."""
    if isinstance(geometry, dict) and geometry.get("type") == "Point":
        c = geometry.get("coordinates") or []
        if len(c) >= 2:
            return to_float(c[1]), to_float(c[0])
    return None, None


def parse_utc(text):
    """A timezone-aware UTC datetime from ISO text ('2026-10-13T00:00:00+00:00', '...Z') or a datetime, else None."""
    if text is None or text == "":
        return None
    if isinstance(text, datetime):
        return text.astimezone(timezone.utc) if text.tzinfo else text.replace(tzinfo=timezone.utc)
    try:
        t = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return t.astimezone(timezone.utc) if t.tzinfo else t.replace(tzinfo=timezone.utc)


def utc_text(t):
    """'YYYY-MM-DD HH:MM:SS' in UTC, or '' for None."""
    return t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if t else ""


def iso_utc(t):
    """'YYYY-MM-DDTHH:MM:SSZ', or '' for None."""
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if t else ""

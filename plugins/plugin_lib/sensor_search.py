#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugin_lib/sensor_search.py
#
# USGS sensors near camera locations, shared so every plugin finds the same sensors
# the same way (Cameras and Sensors, Smart Sample Builder).
#
# Two searches, because not every sensor is on the river:
#   - Within radius: every USGS time series at sites within a straight-line distance of the
#     camera, any site type. USGS Water Data API, time-series-metadata collection, queried by
#     a box and filtered to the circle.
#   - On the river: USGS stream gages up and down the river from the camera's reach, within an
#     along-river distance, from USGS NLDI.
# Every site found is then checked in Geoconnex (OKN) for its linkable URI and the number of
# dataset records the graph holds for it.
#
# No Qt, so it can be tested on its own.

import time
from datetime import datetime, timezone

import requests

from plugin_lib.geo_time import haversine_km, bbox_around, point_lat_lon
from plugin_lib.usgs import SERIES_METADATA_ITEMS, usgs_session

SPARQL_JSON = "application/sparql-results+json"
SCHEMA_SUBJECT_OF = "https://schema.org/subjectOf"

FOUND_WITHIN_RADIUS = "Within radius"
FOUND_UPSTREAM = "Upstream on river"
FOUND_DOWNSTREAM = "Downstream on river"
NLDI_DIRECTIONS = {"UM": FOUND_UPSTREAM, "DM": FOUND_DOWNSTREAM}

# Search tuning values. Plugins merge these into their own settings, so every one can be
# changed in the plugin's settings file.
SEARCH_DEFAULTS = {
    "radius_km":            1.0,       # straight-line search radius around each camera
    "river_km":             1.0,       # along-river search distance, up and down
    "series_url":           SERIES_METADATA_ITEMS,
    "nldi_url":             "https://api.water.usgs.gov/nldi/linked-data",
    "nldi_source":          "nwissite",
    "geoconnex_sparql":     "https://apps.okn.us/geoconnex/sparql",
    "geoconnex_site_uri":   "https://geoconnex.us/usgs/monitoring-location/{site_id}",
    "site_chunk":           200,       # site IDs per series request (URL length limit)
    "geoconnex_chunk":      50,        # site URIs per Geoconnex query
    "page_rows":            10000,     # rows per page for paged requests
    "request_timeout_s":    120,
    "retries":              2,         # extra attempts for a request that fails to connect
    "retry_wait_s":         3.0,
}


class SensorSearch:
    """Runs both searches and the Geoconnex check for a list of cameras."""

    def __init__(self, settings, usgs_key="", status=print):
        self.s = dict(settings)
        self.status = status
        self.requests_made = 0
        self.raw = {}             # file name -> response as returned
        self.queries = []         # Geoconnex query texts, for provenance
        # The key goes to the USGS Water Data API only, never to NLDI or Geoconnex.
        self._usgs = usgs_session(usgs_key)
        self._public = requests.Session()

    # ------------------------------------------------------------------------------------------------------------------
    def _get(self, session, url, params=None, headers=None):
        attempts = int(self.s["retries"]) + 1
        for attempt in range(1, attempts + 1):
            try:
                r = session.get(url, params=params, headers=headers, timeout=float(self.s["request_timeout_s"]))
                self.requests_made += 1
                r.raise_for_status()
                return r.json()
            except requests.ConnectionError:
                if attempt == attempts:
                    raise
                time.sleep(float(self.s["retry_wait_s"]))

    def _series_pages(self, params, raw_name):
        """All time-series-metadata features for a query, following rel=next pages."""
        features, pages = [], []
        data = self._get(self._usgs, self.s["series_url"], params)
        while True:
            pages.append(data)
            page = data.get("features", [])
            features += page
            nxt = next((l["href"] for l in data.get("links", []) if l.get("rel") == "next"), None)
            if not nxt or not page:
                break
            data = self._get(self._usgs, nxt)
        self.raw[raw_name] = pages
        return features

    # ------------------------------------------------------------------------------------------------------------------
    def series_within_radius(self, n, lat, lon):
        radius = float(self.s["radius_km"])
        features = self._series_pages({"bbox": bbox_around(lat, lon, radius), "limit": int(self.s["page_rows"]),
                                       "f": "json"}, f"Camera{n}_Series_In_Box.json")
        inside = []
        for f in features:
            slat, slon = point_lat_lon(f.get("geometry"))
            if slat is not None and haversine_km(lat, lon, slat, slon) <= radius:
                inside.append(f)
        return inside

    def series_for_sites(self, n, site_ids):
        chunk = int(self.s["site_chunk"])
        features = []
        for i in range(0, len(site_ids), chunk):
            features += self._series_pages({"monitoring_location_id": ",".join(site_ids[i:i + chunk]),
                                            "limit": int(self.s["page_rows"]), "f": "json"},
                                           f"Camera{n}_Series_River_Gages_{i // chunk + 1}.json")
        return features

    def river_gages(self, n, lat, lon):
        """(reach comid, {site ID: (direction label, lat, lon)}) from NLDI."""
        base = self.s["nldi_url"].rstrip("/")
        reach = self._get(self._public, f"{base}/comid/position", {"coords": f"POINT({lon} {lat})"})
        self.raw[f"Camera{n}_NLDI_Reach.json"] = reach
        feats = reach.get("features") or []
        comid = feats[0].get("properties", {}).get("comid") if feats else None
        gages = {}
        if comid is None:
            return None, gages
        for code, label in NLDI_DIRECTIONS.items():
            data = self._get(self._public, f"{base}/comid/{comid}/navigation/{code}/{self.s['nldi_source']}",
                             {"distance": float(self.s["river_km"])})
            self.raw[f"Camera{n}_NLDI_{label.replace(' ', '_')}.json"] = data
            for f in data.get("features") or []:
                sid = f.get("id") or f.get("properties", {}).get("identifier")
                if sid:
                    glat, glon = point_lat_lon(f.get("geometry"))
                    gages.setdefault(sid, (label, glat, glon))
        return comid, gages

    def geoconnex_datasets(self, site_ids):
        """{site ID: dataset records} for the sites Geoconnex holds; absent sites are left out."""
        found = {}
        chunk = int(self.s["geoconnex_chunk"])
        pattern = self.s["geoconnex_site_uri"]
        for i in range(0, len(site_ids), chunk):
            part = site_ids[i:i + chunk]
            uris = {pattern.format(site_id=sid): sid for sid in part}
            values = " ".join(f"<{u}>" for u in uris)
            query = (f"SELECT ?site (COUNT(DISTINCT ?dataset) AS ?datasets) WHERE {{\n"
                     f"  VALUES ?site {{ {values} }}\n"
                     f"  ?site ?p ?o .\n"
                     f"  OPTIONAL {{ ?site <{SCHEMA_SUBJECT_OF}> ?dataset }}\n"
                     f"}} GROUP BY ?site")
            self.queries.append(query)
            data = self._get(self._public, self.s["geoconnex_sparql"], {"query": query}, {"Accept": SPARQL_JSON})
            self.raw[f"Geoconnex_Sites_{i // chunk + 1}.json"] = data
            for b in data.get("results", {}).get("bindings", []):
                sid = uris.get(b.get("site", {}).get("value"))
                if sid:
                    found[sid] = int(b.get("datasets", {}).get("value", 0))
        return found

    # ------------------------------------------------------------------------------------------------------------------
    def run(self, cameras):
        run_time = datetime.now(timezone.utc)
        results = []
        for n, (name, lat, lon) in enumerate(cameras, start=1):
            cam = {"name": name, "lat": lat, "lon": lon, "comid": None, "errors": [], "sites": {}}
            results.append(cam)

            def site(sid, slat, slon):
                entry = cam["sites"].setdefault(sid, {"lat": slat, "lon": slon, "found_by": [], "series": {}})
                if entry["lat"] is None and slat is not None:
                    entry["lat"], entry["lon"] = slat, slon
                return entry

            self.status(f"{name}: sensors within {float(self.s['radius_km']):g} km…")
            try:
                for f in self.series_within_radius(n, lat, lon):
                    p = f.get("properties", {})
                    slat, slon = point_lat_lon(f.get("geometry"))
                    entry = site(p.get("monitoring_location_id"), slat, slon)
                    if FOUND_WITHIN_RADIUS not in entry["found_by"]:
                        entry["found_by"].append(FOUND_WITHIN_RADIUS)
                    entry["series"][f.get("id") or p.get("id")] = p
            except Exception as e:
                cam["errors"].append(f"Within-radius search: {type(e).__name__}: {e}")

            self.status(f"{name}: gages within {float(self.s['river_km']):g} km along the river…")
            try:
                cam["comid"], gages = self.river_gages(n, lat, lon)
                for sid, (label, glat, glon) in gages.items():
                    entry = site(sid, glat, glon)
                    if label not in entry["found_by"]:
                        entry["found_by"].append(label)
                missing = sorted(sid for sid in gages if not cam["sites"][sid]["series"])
                for f in self.series_for_sites(n, missing) if missing else []:
                    p = f.get("properties", {})
                    sid = p.get("monitoring_location_id")
                    if sid in cam["sites"]:
                        cam["sites"][sid]["series"][f.get("id") or p.get("id")] = p
            except Exception as e:
                cam["errors"].append(f"Along-river search: {type(e).__name__}: {e}")

            for entry in cam["sites"].values():
                entry["distance_km"] = (haversine_km(lat, lon, entry["lat"], entry["lon"])
                                        if entry["lat"] is not None else None)

        all_sites = sorted({sid for cam in results for sid in cam["sites"] if sid})
        geoconnex, geoconnex_error = {}, None
        if all_sites:
            self.status(f"Checking {len(all_sites)} sites in Geoconnex…")
            try:
                geoconnex = self.geoconnex_datasets(all_sites)
            except Exception as e:
                geoconnex_error = f"{type(e).__name__}: {e}"
        return {"run_time": run_time, "cameras": results, "geoconnex": geoconnex,
                "geoconnex_error": geoconnex_error, "requests": self.requests_made,
                "raw": self.raw, "queries": self.queries, "settings": self.s}

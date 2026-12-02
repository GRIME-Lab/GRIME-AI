#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_usgs.py
#
# Smart Sample Builder: the two USGS data sources. Every source has the same calls:
#     find(lat, lon)              -> [Candidate]      what is near the location
#     coverage times / readings   -> what exists in a time window, for coverage analysis
#     fetch                       -> the files themselves, for the sample
#
# USGS HIVIS cameras
#   Camera list: USGS NIMS API, /cameras.
#   Image lists: the public S3 image folder, listed one month at a time. S3 lists names in
#   order, and each name carries its UTC capture time (<camId>___YYYY-MM-DDTHH-MM-SSZ.jpg).
#   S3 also returns each file's size and ETag, so a sample's size is known before download.
#
# USGS sensors
#   Finding them: the Camera Sensor Links plugin's search (sensors within a radius, gages up
#   and down the river through NLDI, Geoconnex URIs for every site).
#   Readings: the USGS Water Data APIs through the dataretrieval package (waterdata module),
#   the same calls as the USGS Water Data Downloader plugin. Instantaneous series ("Points")
#   come from the continuous collection, daily series from the daily collection.

import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

from plugin_lib import sensor_search
from plugin_lib import usgs as usgs_api
from plugin_lib.usgs import (load_usgs_key, parameter_code, usgs_session, dataretrieval_config,
                             flatten_qualifier as _flatten_qualifier, location_lat_lon as _lat_lon)

from smart_sample_common import (Candidate, KIND_CAMERA, KIND_SENSOR, haversine_km, parse_utc, iso_utc, safe_name,
                           sha256_file, iso_duration_seconds)

SOURCE_HIVIS = "USGS HIVIS"
SOURCE_USGS_SENSORS = "USGS Water Data"

S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"     # S3 ListObjectsV2 XML namespace
IMAGE_NAME = re.compile(r"___(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})Z\.(jpe?g|png)$", re.IGNORECASE)

PERIOD_INSTANTANEOUS = "Points"
PERIOD_DAILY = "Daily"
COLLECTIONS = {PERIOD_INSTANTANEOUS: "continuous", PERIOD_DAILY: "daily"}


# ======================================================================================================================
# Keys and shared requests
# ======================================================================================================================
def get_with_retries(session, url, settings, params=None, headers=None):
    """GET that retries a failed connection; raises on HTTP errors. Timeout and retries from settings."""
    return usgs_api.get_with_retries(session, url, settings["request_timeout_s"], settings["retries"],
                                     settings["retry_wait_s"], params=params, headers=headers)




# ======================================================================================================================
# USGS HIVIS cameras
# ======================================================================================================================
class HivisCameras:

    def __init__(self, settings, usgs_key, log, status=print):
        self.s = settings
        self.log = log
        self.status = status
        # The key goes to the NIMS API only, never to the public S3 image bucket.
        self._nims = usgs_session(usgs_key)
        self._s3 = requests.Session()
        self.cameras = None                 # the camera list, loaded once

    # ------------------------------------------------------------------------------------------------------------------
    def camera_list(self):
        if self.cameras is None:
            url = f"{self.s['nims_url'].rstrip('/')}/cameras"
            r = get_with_retries(self._nims, url, self.s)
            self.log.add("NIMS_Cameras", url, status=r.status_code, content=r.content)
            self.cameras = r.json()
        return self.cameras

    def camera(self, cam_id):
        return next((c for c in self.camera_list() if c.get("camId") == cam_id), None)

    # ------------------------------------------------------------------------------------------------------------------
    def find(self, lat, lon):
        """Cameras within the search radius, nearest first, each with its first and newest image times."""
        radius = float(self.s["radius_km"])
        found = []
        for cam in self.camera_list():
            if cam.get("hideCam") and not self.s["include_hidden_cameras"]:
                continue
            try:
                clat, clon = float(cam.get("lat")), float(cam.get("lng"))
            except (TypeError, ValueError):
                continue
            dist = haversine_km(lat, lon, clat, clon)
            if dist > radius:
                continue
            nwis = cam.get("nwisId") or ""
            found.append(Candidate(
                kind=KIND_CAMERA, source=SOURCE_HIVIS, id=cam["camId"],
                label=cam.get("camName") or cam["camId"],
                site_id=f"USGS-{nwis}" if nwis else "", lat=clat, lon=clon, distance_km=dist,
                last_utc=parse_utc(cam.get("newestImageDT")),
                how_found="Within radius", details=dict(cam)))
        found.sort(key=lambda c: c.distance_km)
        for cand in found:
            self.status(f"{cand.id}: first image…")
            cand.first_utc = self.first_image_time(cand)
        return found

    # ------------------------------------------------------------------------------------------------------------------
    def _folder(self, cand):
        """(bucket URL, key prefix) of the camera's image folder chosen in settings."""
        folder = cand.details.get(self.s["image_folder_field"]) or cand.details.get("overlayDir") or ""
        u = urlparse(folder)
        prefix = u.path.lstrip("/")
        if prefix and not prefix.endswith("/"):
            prefix += "/"
        return f"{u.scheme}://{u.netloc}/", prefix

    def _list_page(self, bucket, prefix, token, max_keys, name):
        params = {"list-type": "2", "prefix": prefix, "max-keys": int(max_keys)}
        if token:
            params["continuation-token"] = token
        r = get_with_retries(self._s3, bucket, self.s, params=params)
        self.log.add(name, bucket, params, r.status_code, r.content, suffix=".xml")
        root = ET.fromstring(r.text)
        items = []
        for node in root.findall(f"{S3_NS}Contents"):
            key = node.findtext(f"{S3_NS}Key") or ""
            m = IMAGE_NAME.search(key)
            if not m:
                continue
            items.append({
                "name": os.path.basename(key),
                "key": key,
                "url": f"{bucket}{key}",
                "time_utc": datetime.strptime(m.group(1), "%Y-%m-%dT%H-%M-%S").replace(tzinfo=timezone.utc),
                "size": int(node.findtext(f"{S3_NS}Size") or 0),
                "etag": (node.findtext(f"{S3_NS}ETag") or "").strip('"'),
            })
        truncated = (root.findtext(f"{S3_NS}IsTruncated") or "").lower() == "true"
        return items, root.findtext(f"{S3_NS}NextContinuationToken") if truncated else None

    def first_image_time(self, cand):
        bucket, prefix = self._folder(cand)
        if not prefix:
            return None
        try:
            items, _ = self._list_page(bucket, prefix, None, self.s["first_image_list_keys"],
                                       f"S3_First_{cand.id}")
        except Exception as e:
            self.status(f"{cand.id}: first image unavailable ({type(e).__name__}: {e})")
            return None
        return min((i["time_utc"] for i in items), default=None)

    def list_images(self, cand, start_utc, end_utc, cancelled=lambda: False):
        """Every image of the camera from start_utc to end_utc, oldest first. One S3 listing per month."""
        bucket, prefix = self._folder(cand)
        if not prefix:
            return []
        out = []
        month = datetime(start_utc.year, start_utc.month, 1, tzinfo=timezone.utc)
        while month <= end_utc and not cancelled():
            self.status(f"{cand.id}: listing images for {month:%Y-%m}…")
            token = None
            while True:
                items, token = self._list_page(bucket, f"{prefix}{cand.id}___{month:%Y-%m}", token,
                                               self.s["s3_page_keys"], f"S3_List_{cand.id}_{month:%Y-%m}")
                out += [i for i in items if start_utc <= i["time_utc"] <= end_utc]
                if not token or cancelled():
                    break
            month = (month + timedelta(days=32)).replace(day=1)
        out.sort(key=lambda i: i["time_utc"])
        return out

    def download(self, image, folder):
        """Save one image into folder (kept when already there); returns (path, sha256)."""
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / image["name"]
        if not dest.is_file() or dest.stat().st_size == 0:
            r = get_with_retries(self._s3, image["url"], self.s)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
        return dest, sha256_file(dest)


# ======================================================================================================================
# USGS sensors
# ======================================================================================================================


class UsgsSensors:

    def __init__(self, settings, usgs_key, log, status=print):
        self.s = settings
        self.key = usgs_key
        self.log = log
        self.status = status
        self.not_readable = []          # series found but not readable as values (e.g. water-year peaks)
        self.geoconnex_error = None
        self.reach_comid = None

    # ------------------------------------------------------------------------------------------------------------------
    def find(self, lat, lon):
        search_settings = dict(sensor_search.SEARCH_DEFAULTS)
        for k in ("radius_km", "river_km", "request_timeout_s", "retries", "retry_wait_s"):
            search_settings[k] = self.s[k]
        search = sensor_search.SensorSearch(search_settings, self.key, self.status)
        result = search.run([("Location", lat, lon)])

        for name, data in result["raw"].items():
            self.log.add(f"Sensors_{Path(name).stem}", "", content=_json_text(data))
        for i, q in enumerate(result["queries"], start=1):
            self.log.add(f"Geoconnex_Query_{i}", search_settings["geoconnex_sparql"], content=q, suffix=".rq")
        self.geoconnex_error = result.get("geoconnex_error")

        cam = result["cameras"][0]
        self.reach_comid = cam["comid"]
        for err in cam["errors"]:
            self.status(f"Sensor search: {err}")
        pattern = search_settings["geoconnex_site_uri"]
        found = []
        for sid, entry in cam["sites"].items():
            if not sid:
                continue
            in_graph = sid in result["geoconnex"]
            for series_id, p in entry["series"].items():
                period = p.get("computation_period_identifier") or ""
                code = parameter_code(p)
                label = f"{p.get('parameter_name') or code} ({p.get('unit_of_measure') or ''}), " \
                        f"{p.get('computation_identifier') or period}"
                cand = Candidate(
                    kind=KIND_SENSOR, source=SOURCE_USGS_SENSORS, id=series_id, label=label, site_id=sid,
                    lat=entry["lat"], lon=entry["lon"], distance_km=entry["distance_km"],
                    first_utc=parse_utc(p.get("begin_utc")), last_utc=parse_utc(p.get("end_utc")),
                    geoconnex_uri=pattern.format(site_id=sid) if in_graph else "",
                    how_found="; ".join(entry["found_by"]),
                    details={**p, "parameter_code": code, "geoconnex_site_uri": pattern.format(site_id=sid),
                             "in_geoconnex": in_graph if not self.geoconnex_error else None})
                if period in COLLECTIONS and cand.first_utc is not None:
                    found.append(cand)
                else:
                    self.not_readable.append(cand)
        found.sort(key=lambda c: (c.distance_km is None, c.distance_km or 0, c.site_id, c.label))
        return found

    # ------------------------------------------------------------------------------------------------------------------
    def readings(self, cand, start_utc, end_utc, cancelled=lambda: False):
        """
        The series' readings from start_utc to end_utc as a DataFrame:
            time_utc (instantaneous) or date (daily, site local), value, unit, approval_status,
            qualifier, last_modified
        Requested in chunks so a long window stays within one request's row limits.
        """
        from dataretrieval import waterdata as wd

        period = cand.details.get("computation_period_identifier")
        collection = COLLECTIONS[period]
        fetch = wd.get_continuous if collection == "continuous" else wd.get_daily
        step = timedelta(days=int(self.s["readings_chunk_days"]))
        frames, cur = [], start_utc
        with dataretrieval_config(self.key):
            while cur < end_utc and not cancelled():
                nxt = min(cur + step, end_utc)
                self.status(f"{cand.site_id} {cand.label}: readings {cur:%Y-%m-%d} to {nxt:%Y-%m-%d}…")
                df, meta = fetch(time_series_id=cand.id, time=f"{iso_utc(cur)}/{iso_utc(nxt)}")
                self.log.add(f"Readings_{safe_name(cand.site_id)}_{cand.id}_{cur:%Y%m%d}",
                             getattr(meta, "url", ""), status=200,
                             content=df.to_csv(index=False), suffix=".csv")
                if not df.empty:
                    frames.append(df)
                cur = nxt
        if not frames:
            return pd.DataFrame(columns=["time_utc" if collection == "continuous" else "date", "value", "unit",
                                         "approval_status", "qualifier", "last_modified"])
        raw = pd.concat(frames, ignore_index=True)
        id_col = f"{collection}_id"
        if id_col in raw.columns:
            raw = raw.drop_duplicates(subset=[id_col])          # chunk edges overlap

        out = pd.DataFrame({
            "value": pd.to_numeric(raw["value"], errors="coerce"),
            "unit": raw.get("unit_of_measure", ""),
            "approval_status": raw.get("approval_status", "").fillna("").astype(str),
            "qualifier": raw["qualifier"].map(_flatten_qualifier) if "qualifier" in raw.columns else "",
            "last_modified": raw.get("last_modified", ""),
        })
        if collection == "continuous":
            out.insert(0, "time_utc", pd.to_datetime(raw["time"], utc=True, errors="coerce"))
            out = out.dropna(subset=["time_utc"]).sort_values("time_utc")
        else:
            out.insert(0, "date", pd.to_datetime(raw["time"].astype(str).str[:10], errors="coerce").dt.date)
            out = out.dropna(subset=["date"]).sort_values("date")
        return out.reset_index(drop=True)

    @staticmethod
    def gap_seconds(cand):
        """USGS's own gap rule for the series (data_gap_interval), in seconds, or None."""
        return iso_duration_seconds(cand.details.get("data_gap_interval"))


def _json_text(data):
    import json
    return json.dumps(data)


# ======================================================================================================================
# Location lookup
# ======================================================================================================================
def resolve_location(text, cameras: HivisCameras, settings, usgs_key, log):
    """
    (label, lat, lon) for what the user typed: 'lat, lon', a HIVIS camera ID, or a USGS site
    number (with or without 'USGS-'). Raises ValueError when nothing matches.
    """
    text = text.strip()
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*", text)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return f"{lat:.6f}, {lon:.6f}", lat, lon
        raise ValueError("Latitude must be -90 to 90 and longitude -180 to 180.")

    cam = cameras.camera(text)
    if cam:
        return cam.get("camName") or text, float(cam["lat"]), float(cam["lng"])

    site = text if "-" in text else f"USGS-{text}"
    from dataretrieval import waterdata as wd
    with dataretrieval_config(usgs_key):
        df, meta = wd.get_monitoring_locations(monitoring_location_id=site)
    log.add(f"Location_{safe_name(site)}", getattr(meta, "url", ""), status=200,
            content=df.to_csv(index=False), suffix=".csv")
    if df.empty:
        raise ValueError(f"No HIVIS camera or USGS site matches {text!r}.")
    row = df.iloc[0].to_dict()
    lat, lon = _lat_lon(row)
    if lat is None:
        raise ValueError(f"USGS site {site} has no coordinates.")
    return f"{row.get('monitoring_location_name') or site} ({site})", lat, lon



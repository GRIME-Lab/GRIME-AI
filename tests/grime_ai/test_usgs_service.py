#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""usgs/usgs_service.py: camera list, hidden cameras, image dates, image lists, midday image, NWIS parameters and
stage/discharge files.

Server responses are real ones saved in data/sources (USGS NIMS camera list, listFiles, S3 listings, NWIS IV JSON
and RDB for Missouri River at Hermann), trimmed. No test uses the network. Runs in a temporary GRIME-AI folder.

"""
import io
import json
import os
import shutil
import time as time_module
from datetime import date, datetime, time, timezone
from pathlib import Path

import pandas as pd
import pytest
import requests

import GRIME_AI.usgs.usgs_service as us
from GRIME_AI.usgs.usgs_types import CameraInfo

SRC = Path(__file__).parent / "data" / "sources"
HERMANN = "MO_Missouri_River_at_Hermann"
EMPTY_S3 = ('<?xml version="1.0" encoding="UTF-8"?><ListBucketResult '
            'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><KeyCount>0</KeyCount></ListBucketResult>')


def text(name):
    return (SRC / name).read_text(encoding="utf-8")


class Resp:
    def __init__(self, body="", status=200):
        self.text = body
        self.status_code = status
        self.content = body.encode() if isinstance(body, str) else body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code}", response=self)

    def json(self):
        return json.loads(self.text)


class Opened(io.BytesIO):
    """What urllib.request.urlopen returns, enough for the code under test."""


@pytest.fixture
def svc(user_root, monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/cameras"):
            return Resp(text("usgs_cameras.json"))
        return Resp(EMPTY_S3)
    monkeypatch.setattr(us.requests, "get", fake_get)
    service = us.USGSService()
    service.calls = calls
    return service


@pytest.fixture
def loaded(svc):
    svc.initialize()
    return svc


# ----------------------------------------------------------------------------------------------------------------------
# Endpoint, key, URLs
# ----------------------------------------------------------------------------------------------------------------------
def test_defaults_to_new_endpoint_without_key(svc):
    assert svc._endpoint == us.ENDPOINT_NEW
    assert svc.api_headers() == {}
    assert svc.list_files_url() == us.ENDPOINT_NEW + "/listFiles"


def test_key_and_endpoint_setters(svc):
    svc.set_api_key("abc")
    assert svc.api_headers() == {"X-Api-Key": "abc"}
    svc.set_api_key(None)
    assert svc.api_headers() == {}
    svc.set_endpoint("https://example.org/nims/v0/")
    assert svc.list_files_url() == "https://example.org/nims/v0/listFiles"
    svc.set_endpoint("")
    assert svc._endpoint == us.ENDPOINT_NEW


# ----------------------------------------------------------------------------------------------------------------------
# Camera list and hidden cameras
# ----------------------------------------------------------------------------------------------------------------------
def test_fetch_cameras_real_list(svc):
    cams = svc.fetch_cameras()
    assert set(cams) == {HERMANN, "NE_Platte_River_near_Grand_Island", "HI_Kilauea_KWcam",
                         "CA_Connection_Slough_A_Swing_Br_nr_Orwood"}
    assert svc.camera_list() == []           # fetching does not use the list yet


def test_hidden_cameras(loaded):
    visible = [HERMANN, "NE_Platte_River_near_Grand_Island"]
    assert loaded.camera_list() == visible                    # hideCam true or missing = hidden
    assert loaded.is_hidden("HI_Kilauea_KWcam") and loaded.is_hidden("CA_Connection_Slough_A_Swing_Br_nr_Orwood")
    assert not loaded.is_hidden(HERMANN)
    loaded.set_show_hidden(True)
    assert loaded.show_hidden() and len(loaded.camera_list()) == 4
    loaded.set_show_hidden(False)
    assert loaded.camera_list() == visible
    assert loaded.is_hidden("not_a_camera")


@pytest.mark.parametrize("saved", ["https://jj5utwupk5.execute-api.us-east-1.amazonaws.com",
                                   "https://jj5utwupk5.execute-api.us-east-1.amazonaws.com/", "", None])
def test_retired_or_empty_endpoint_uses_nims(svc, saved):
    svc.set_endpoint(saved)
    assert svc.list_files_url() == us.ENDPOINT_NEW + "/listFiles"


def test_fetch_cameras_uses_only_the_nims_endpoint(svc):
    svc.fetch_cameras()
    assert [(url, kw["timeout"]) for url, kw in svc.calls] == [(us.ENDPOINT_NEW + "/cameras", us.DEFAULT_TIMEOUT)]
    assert not hasattr(us, "ENDPOINT_LEGACY")


def test_fetch_cameras_all_fail_returns_empty(svc, monkeypatch):
    def fail(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(us.requests, "get", fail)
    monkeypatch.setattr(us.urllib.request, "urlopen", fail)
    assert svc.fetch_cameras() == {}


def test_camera_info(loaded):
    assert loaded.camera_info(HERMANN) == CameraInfo(HERMANN, "06934500", "Missouri River at Hermann",
                                                     38.70980556, -91.4385, "US/Central",
                                                     "Missouri River at Hermann, MO")
    assert loaded.camera_info("nope") == CameraInfo("nope", None, None, None, None, None, None)
    assert us._to_float("x") is None and us._to_float(None) is None


# ----------------------------------------------------------------------------------------------------------------------
# Image date range (S3 listing + newestImageDT)
# ----------------------------------------------------------------------------------------------------------------------
def test_image_date_range_real(loaded, monkeypatch):
    seen = []
    monkeypatch.setattr(us.requests, "get",
                        lambda url, **k: seen.append((url, k["params"])) or Resp(text("usgs_s3_first.xml")))
    first, newest = loaded.image_date_range(HERMANN, 5, 10)
    assert first == datetime(2022, 11, 14, 19, 1, 4, tzinfo=timezone.utc)
    assert newest == datetime(2026, 12, 3, 23, 0, 2, tzinfo=timezone.utc)
    assert seen == [("https://usgs-nims-images.s3.amazonaws.com/",
                     {"list-type": "2", "prefix": f"overlay/{HERMANN}/", "max-keys": 5})]


def test_image_date_range_listing_fails(loaded, monkeypatch):
    def fail(*a, **k):
        raise requests.exceptions.Timeout("slow")
    monkeypatch.setattr(us.requests, "get", fail)
    first, newest = loaded.image_date_range(HERMANN, 5, 10)
    assert first is None and newest.year == 2026
    assert loaded.image_date_range("unknown_cam", 5, 10) == (None, None)


# ----------------------------------------------------------------------------------------------------------------------
# Dates, times and listFiles URLs
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value, expected", [("2026-11-30", date(2026, 11, 30)), (date(2026, 1, 2), date(2026, 1, 2)),
                                             (datetime(2026, 1, 2, 5), date(2026, 1, 2))])
def test_to_date(value, expected):
    assert us._to_date(value) == expected


@pytest.mark.parametrize("value, expected", [("12:30", time(12, 30)), ("12:30:15", time(12, 30, 15)),
                                             (time(1, 2), time(1, 2)), (datetime(2026, 1, 1, 7, 8), time(7, 8))])
def test_to_time(value, expected):
    assert us._to_time(value) == expected


def test_build_hivis_urls_and_count():
    n, urls = us.build_hivis_urls_and_count(us.ENDPOINT_NEW + "/listFiles?", HERMANN, "2026-11-30", "2026-12-01",
                                            "12:00", "13:30")
    assert n == 2
    assert urls[1] == (f"{us.ENDPOINT_NEW}/listFiles?camId={HERMANN}"
                       "&after=2026-12-01:12:00:00&before=2026-12-01:13:30:00")
    _, whole = us.build_hivis_urls_and_count("e", "a b", "2026-11-30", "2026-11-30", "00:00", "00:00")
    assert whole == ["e?camId=a%20b&after=2026-11-30:00:00:00&before=2026-11-30:23:59:59"]
    assert us.build_hivis_urls_and_count("e", "c", "2026-11-30", "2026-11-30", "13:00", "12:00") == (-2, [])


def test_build_image_datetime_filter_pads_30_seconds(svc):
    assert svc._build_image_datetime_filter(0, date(2026, 11, 30), time(8), time(12)) == (
        "&after=2026-11-30:07:59:30", "&before=2026-11-30:12:00:30")
    assert svc._build_image_datetime_filter(1, date(2026, 11, 30), time(0), time(0)) == (
        "&after=2026-11-30:23:59:30", "&before=2026-12-02:00:00:29")


def test_build_hivis_command(svc):
    assert svc.build_hivis_command("e?", HERMANN, "2026-11-30", date(2026, 12, 1), "12:00", time(13, 0, 5)) == (
        f"e?camId={HERMANN}&after=2026-11-30:12:00:00&before=2026-12-01:13:00:05")


# ----------------------------------------------------------------------------------------------------------------------
# Image lists
# ----------------------------------------------------------------------------------------------------------------------
def test_collect_image_names_from_real_list(svc, monkeypatch):
    asked = []
    responses = iter([text("usgs_listfiles.json"), "[]"])
    monkeypatch.setattr(svc, "_fetch_list_of_images", lambda site, a, b: asked.append((a, b)) or next(responses))
    progress = []
    names = svc._collect_image_names(HERMANN, date(2026, 11, 30), date(2026, 12, 1), time(0), time(0),
                                     lambda i, n, label: progress.append((i, n)))
    assert len(names) == 11 and names[0] == f"{HERMANN}___2026-11-30T23-00-03Z.jpg"
    assert progress == [(0, 2), (1, 2)] and len(asked) == 2


def test_image_count(svc, monkeypatch):
    monkeypatch.setattr(svc, "_fetch_list_of_images", lambda site, a, b: text("usgs_listfiles.json"))
    assert svc.image_count(HERMANN, date(2026, 11, 30), date(2026, 11, 30), time(0), time(0)) == 11
    monkeypatch.setattr(svc, "_fetch_list_of_images", lambda site, a, b: "[]")
    assert svc.image_count(HERMANN, date(2026, 11, 30), date(2026, 11, 30), time(0), time(0)) == 0


def test_fetch_list_of_images_retries_connection_errors(svc, monkeypatch):
    monkeypatch.setattr(time_module, "sleep", lambda s: None)
    outcomes = [requests.exceptions.ConnectionError("Failed to resolve host"), Resp(text("usgs_listfiles.json"))]
    seen = []

    def fake_get(url, **k):
        seen.append(url)
        o = outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o
    monkeypatch.setattr(us.requests, "get", fake_get)
    assert svc._fetch_list_of_images(HERMANN, "&after=x", "&before=y") == text("usgs_listfiles.json")
    assert seen[0] == f"{us.ENDPOINT_NEW}/listFiles?camId={HERMANN}&after=x&before=y" and len(seen) == 2


def test_fetch_list_of_images_does_not_retry_http_errors(svc, monkeypatch):
    seen = []
    monkeypatch.setattr(us.requests, "get", lambda url, **k: seen.append(url) or Resp("", 404))
    with pytest.raises(requests.exceptions.HTTPError):
        svc._fetch_list_of_images(HERMANN, "", "")
    assert len(seen) == 1


def test_fetch_list_of_images_gives_up_after_three(svc, monkeypatch):
    monkeypatch.setattr(time_module, "sleep", lambda s: None)

    def slow(url, **k):
        raise requests.exceptions.Timeout("slow")
    monkeypatch.setattr(us.requests, "get", slow)
    with pytest.raises(requests.exceptions.Timeout):
        svc._fetch_list_of_images(HERMANN, "", "")


# ----------------------------------------------------------------------------------------------------------------------
# Latest and midday images
# ----------------------------------------------------------------------------------------------------------------------
def test_latest_image(svc, monkeypatch):
    monkeypatch.setattr(us.requests, "get", lambda url, **k: Resp("", 404))
    assert svc.latest_image(HERMANN).error_code == 404
    monkeypatch.setattr(us.requests, "get", lambda url, **k: Resp(b"jpegbytes"))
    monkeypatch.setattr(us.urllib.request, "urlopen", lambda url: Opened(b"jpegbytes"))
    latest = svc.latest_image(HERMANN)
    assert (latest.error_code, latest.content) == (0, b"jpegbytes")


def test_latest_image_downloads_once(svc, monkeypatch):
    downloads = []
    monkeypatch.setattr(us.requests, "get", lambda url, **k: downloads.append((url, k)) or Resp(b"jpegbytes"))
    monkeypatch.setattr(us.urllib.request, "urlopen", lambda url: downloads.append(url) or Opened(b"jpegbytes"))
    assert svc.latest_image(HERMANN).content == b"jpegbytes"
    assert downloads == [(f"{us.IMAGE_ENDPOINT}/{HERMANN}/{HERMANN}_newest.jpg", {"timeout": us.DEFAULT_TIMEOUT})]


class FixedNow(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 2, 2, 0, tzinfo=timezone.utc).astimezone(tz)   # Dec 1, 20:00 CST


def test_midday_image_finds_real_noon_image(loaded, monkeypatch):
    monkeypatch.setattr(us, "datetime", FixedNow)
    asked = []

    def fake_get(url, params=None, timeout=None, **k):
        if params:
            asked.append(params["prefix"])
            return Resp(text("usgs_s3_hour.xml") if params["prefix"].endswith("2026-12-01T18") else EMPTY_S3)
        return Resp(b"noon jpeg")
    monkeypatch.setattr(us.requests, "get", fake_get)
    latest, is_midday = loaded.midday_image(HERMANN, "US/Central", 2.0, 3, 50, 10)
    assert is_midday and latest.content == b"noon jpeg"
    # The two UTC hours touching 12:00 CST (17:00 and 18:00 UTC) are asked first
    assert set(asked[:2]) == {f"overlay/{HERMANN}/{HERMANN}___2026-12-01T17",
                              f"overlay/{HERMANN}/{HERMANN}___2026-12-01T18"}


def test_midday_image_falls_back_to_newest(loaded, monkeypatch):
    monkeypatch.setattr(us, "datetime", FixedNow)
    monkeypatch.setattr(us.requests, "get", lambda url, params=None, **k: Resp(EMPTY_S3))
    monkeypatch.setattr(loaded, "latest_image", lambda site: us.LatestImage(0, b"newest"))
    latest, is_midday = loaded.midday_image(HERMANN, "Not/AZone", 1.0, 2, 50, 10)
    assert (latest.content, is_midday) == (b"newest", False)


# ----------------------------------------------------------------------------------------------------------------------
# NWIS parameters and stage/discharge
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def water_data(svc, monkeypatch):
    """USGS Water Data API answers from the saved real responses for Hermann (06934500), 2026-11-30:
    the site's time-series metadata, and one local day of readings in two pages. Requests are recorded."""
    asked = []

    def fake_get(url, params=None, headers=None, timeout=None, **kwargs):
        asked.append((url, params, headers, timeout))
        if "time-series-metadata" in url:
            return Resp(text("nwis_v1_time_series_metadata.json"))
        if "cursor=" in url:
            return Resp(text("nwis_v1_continuous_p2.json"))
        if "/continuous/items" in url:
            return Resp(text("nwis_v1_continuous_p1.json"))
        return Resp(text("usgs_cameras.json"))
    monkeypatch.setattr(us.requests, "get", fake_get)
    svc.asked = asked
    return svc


def test_get_available_parameters_real(water_data):
    params = water_data.get_available_parameters("06934500")
    assert [p["code"] for p in params] == ["00010", "00060", "00065", "00095", "00300", "00301", "00400",
                                           "32295", "32319", "32321", "63680", "99133", "99416"]
    assert params[1] == {"code": "00060", "description": "Discharge, cubic feet per second",
                         "ts_id": "58e3917dbd20444fa9a018994c70d683"}
    url, params_sent, _, timeout = water_data.asked[0]
    assert url == us.WATER_DATA_API + "/collections/time-series-metadata/items"
    assert params_sent["monitoring_location_id"] == "USGS-06934500" and timeout == us.WATER_DATA_TIMEOUT_S
    assert not any("waterservices" in u for u, *_ in water_data.asked)


def test_get_available_parameters_without_id_or_on_error(svc, monkeypatch):
    assert svc.get_available_parameters("") == []

    def fail(*a, **k):
        raise requests.exceptions.ConnectionError("offline")
    monkeypatch.setattr(us.requests, "get", fail)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert svc.get_available_parameters("06934500") == []


def test_water_data_sends_api_key_and_follows_pages(water_data):
    water_data.set_api_key("k")
    items = water_data._water_data_items("continuous", {"monitoring_location_id": "USGS-06934500"})
    assert len(items) == 999                                           # 600 + 399
    first, second = water_data.asked
    assert first[1]["limit"] == us.WATER_DATA_PAGE_SIZE and first[2] == {"X-Api-Key": "k"}
    assert "cursor=" in second[0] and second[1] is None and second[2] == {"X-Api-Key": "k"}


@pytest.mark.parametrize("status, tries", [(503, 3), (429, 3), (404, 1)])
def test_water_data_retries_server_errors_only(svc, monkeypatch, status, tries):
    asked = []
    monkeypatch.setattr(us.requests, "get", lambda url, **k: asked.append(url) or Resp("", status))
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(requests.exceptions.HTTPError):
        svc._water_data_items("continuous", {})
    assert len(asked) == tries


def test_reformat_file_real_rdb(svc, tmp_path):
    out = tmp_path / "o.csv"
    svc._reformat_file(str(SRC / "usgs_nwis_iv.rdb"), str(out))
    df = pd.read_csv(out, dtype=str)
    assert df.columns[:4].tolist() == ["agency_cd", "site_no", "datetime", "tz_cd"]
    assert len(df) == 192 and not (df["agency_cd"] == "5s").any()   # the RDB column-format row is dropped
    assert df["datetime"].iloc[0] == "2026-11-30 00:00"
    assert df["site_no"].iloc[0] == "06934500"                       # leading zero kept


def test_fetch_stage_and_discharge(water_data, tmp_path):
    water_data.initialize()
    json_path, csv_path = water_data.fetch_stage_and_discharge(
        "06934500", HERMANN, date(2026, 11, 30), date(2026, 11, 30), time(8), time(17), str(tmp_path / "data"))
    stem = f"{HERMANN} - 06934500 - 2026-11-30T0800 - 2026-11-30T1700"
    assert os.path.basename(json_path) == stem + ".json" and os.path.basename(csv_path) == stem + ".csv"

    readings = [a for a in water_data.asked if "/continuous/" in a[0]]
    assert readings[0][1]["time"] == "2026-11-30T06:00:00Z/2026-12-01T05:59:59Z"     # the local day, CST

    df = pd.read_csv(csv_path, dtype=str)
    assert df.columns[:6].tolist() == ["agency_cd", "site_no", "datetime", "tz_cd",
                                       "Temperature, water, degrees Celsius [00010]",
                                       "Temperature, water, degrees Celsius [00010]_cd"]
    assert len(df) == 97 and df["site_no"].iloc[0] == "06934500" and set(df["tz_cd"]) == {"UTC"}
    noon = df[df["datetime"] == "2026-11-30 12:00:00"].iloc[0]
    assert noon["Discharge, cubic feet per second [00060]"] == "41500"
    assert noon["Discharge, cubic feet per second [00060]_cd"] == "P"
    codes = df[[c for c in df.columns if c.endswith("]_cd")]].stack().dropna()
    assert codes.isin(["P", "P:e"]).all()
    assert (codes == "P:e").sum() == 94                                      # the 94 estimated readings
    assert df["Discharge, cubic feet per second [00060]"].notna().sum() == 69   # sparse readings stay blank

    saved = json.load(open(json_path))
    assert len(saved["readings"]) == 999 and len(saved["time_series"]) == 13


def test_sensor_csv_reads_in_sensor_image_correlator(water_data, tmp_path):
    from GRIME_AI.SensorImageCorrelator import SensorImageCorrelator
    water_data.initialize()
    _, csv_path = water_data.fetch_stage_and_discharge(
        "06934500", HERMANN, date(2026, 11, 30), date(2026, 11, 30), time(8), time(17), str(tmp_path))
    out = SensorImageCorrelator().sensor_values_for_images([f"{HERMANN}___2026-11-30T18-00-03Z.jpg"], csv_path)
    row = out.iloc[0]
    assert row["Sensor Time (UTC)"] == "2026-11-30 18:00:00" and row["Sensor Match"] == "Matched"
    assert row["Discharge, cubic feet per second [00060]"] == "40800"


def test_sensor_table_names_series_of_one_parameter(svc):
    series = [{"id": "a", "parameter_code": "00010", "parameter_description": "Temperature", "sublocation_identifier": None},
              {"id": "b", "parameter_code": "00010", "parameter_description": "Temperature", "sublocation_identifier": "Bottom"},
              {"id": "c", "parameter_code": "00010", "parameter_description": "Temperature", "sublocation_identifier": None}]
    readings = [{"time_series_id": i, "time": "2026-11-30T12:00:00+00:00", "value": v,
                 "approval_status": "Approved", "qualifier": ["ICE", "ESTIMATED"] if i == "c" else None}
                for i, v in (("a", "1"), ("b", "2"), ("c", "3"))]
    df = svc._sensor_table("06934500", series, readings)
    assert df.columns[4:].tolist() == ["Temperature [00010]", "Temperature [00010]_cd",
                                       "Temperature, Bottom [00010]", "Temperature, Bottom [00010]_cd",
                                       "Temperature [00010, c]", "Temperature [00010, c]_cd"]
    assert df.iloc[0, 4:].tolist() == ["1", "A", "2", "A", "3", "A:ICE:e"]


def test_download_file_failure_leaves_no_partial_image(svc, monkeypatch, tmp_path):
    tmp_path = tmp_path / "images"
    tmp_path.mkdir()
    dst = tmp_path / "a.jpg"
    monkeypatch.setattr(us.requests, "get", lambda url, **k: Resp(b"jpg"))
    svc._download_file("u", str(dst))
    assert dst.read_bytes() == b"jpg" and not (tmp_path / "a.jpg.part").exists()
    monkeypatch.setattr(us.requests, "get", lambda url, **k: Resp("", 503))
    with pytest.raises(requests.exceptions.HTTPError):
        svc._download_file("u", str(tmp_path / "b.jpg"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.jpg"]


def test_write_gap_report_never_raises(svc, monkeypatch, tmp_path):
    def boom(*a, **k):
        raise RuntimeError("report failed")
    monkeypatch.setattr(us, "generate_gap_report", boom)
    svc._write_gap_report(HERMANN, str(tmp_path))

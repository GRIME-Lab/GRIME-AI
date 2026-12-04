#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""usgs/usgs_client.py and usgs/usgs_hivis.py: the GUI-facing USGS wrappers. Camera info lines, hidden cameras,
pixmaps, the time-zone-aware image count and its cache, downloads and error messages.

Server responses are real ones saved in data/sources (USGS NIMS camera list and a listFiles response for Missouri
River at Hermann on 2026-11-30, hourly images at about HH:00:05 UTC). Message boxes are replaced with a recorder,
and no test uses the network.
"""
import io
import json
import socket
import time as time_module
from datetime import date, time
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest
import requests

import GRIME_AI.usgs.usgs_hivis as uh
import GRIME_AI.usgs.usgs_service as us
from GRIME_AI.usgs.usgs_client import USGSClient

SRC = Path(__file__).parent / "data" / "sources"
HERMANN = "MO_Missouri_River_at_Hermann"
DAY = date(2026, 11, 30)


def text(name):
    return (SRC / name).read_text(encoding="utf-8")


class Resp:
    def __init__(self, body):
        self.text = body

    def raise_for_status(self):
        pass

    def json(self):
        return json.loads(self.text)


@pytest.fixture
def cameras(user_root, monkeypatch):
    monkeypatch.setattr(us.requests, "get", lambda url, **k: Resp(text("usgs_cameras.json")))


@pytest.fixture
def messages(monkeypatch):
    shown = []

    class Recorder:
        def __init__(self, title, body, *args):
            shown.append((title, body))

        def displayMsgBox(self):
            pass
    monkeypatch.setattr(uh, "App_QMessageBox", Recorder)
    return shown


@pytest.fixture
def list_files(monkeypatch):
    """listFiles answers with the real Hermann list; the requested URLs are recorded."""
    urls = []

    def fake_urlopen(req, timeout=None):
        urls.append(req.full_url)
        return io.BytesIO(text("usgs_listfiles.json").encode())
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return urls


@pytest.fixture
def hivis(cameras, messages):
    return uh.USGS_HIVIS()


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def tiny_jpeg():
    import cv2
    import numpy as np
    return cv2.imencode(".jpg", np.zeros((4, 6, 3), np.uint8))[1].tobytes()


# ----------------------------------------------------------------------------------------------------------------------
# USGSClient
# ----------------------------------------------------------------------------------------------------------------------
def test_client_camera_info_lines(cameras):
    client = USGSClient()
    client.initialize()
    assert client.get_sites() == [HERMANN, "NE_Platte_River_near_Grand_Island"]
    assert client.get_camera_info_lines(HERMANN) == [
        "camName: Missouri River at Hermann", f"camId: {HERMANN}", "nwisId: 06934500", "lat: 38.70980556",
        "lng: -91.4385", "tz: US/Central", "camDesc: Missouri River at Hermann, MO"]
    assert client.get_camera_info_lines("nope") == ["camId: nope"]
    assert client.get_camera_tz(HERMANN) == "US/Central"


def test_client_hidden_cameras(cameras):
    client = USGSClient()
    client.set_cameras(client.fetch_cameras())
    assert client.is_hidden("HI_Kilauea_KWcam")
    assert client.toggle_show_hidden() is True and len(client.get_sites()) == 4
    client.set_show_hidden(False)
    assert len(client.get_sites()) == 2


def test_client_passes_key_and_endpoint(cameras):
    client = USGSClient()
    client.set_api_key("k")
    client.set_endpoint("https://example.org/nims/v0")
    assert client._svc.api_headers() == {"X-Api-Key": "k"}
    assert client._svc.list_files_url() == "https://example.org/nims/v0/listFiles"


def test_client_latest_pixmap(cameras, qapp, monkeypatch):
    client = USGSClient()
    monkeypatch.setattr(client._svc, "latest_image", lambda site: us.LatestImage(0, tiny_jpeg()))
    code, pix = client.get_latest_pixmap(HERMANN)
    assert code == 0 and (pix.width(), pix.height()) == (6, 4)
    monkeypatch.setattr(client._svc, "latest_image", lambda site: us.LatestImage(404, None))
    assert client.get_latest_pixmap(HERMANN) == (404, None)


def test_client_midday_image_and_pixmap(cameras, qapp, monkeypatch):
    client = USGSClient()
    client.initialize()
    seen = []
    monkeypatch.setattr(client._svc, "midday_image",
                        lambda site, tz, *a: seen.append(tz) or (us.LatestImage(0, tiny_jpeg()), True))
    code, img, midday = client.get_midday_image(HERMANN, 2, 3, 50, 10)
    assert (code, img.width(), midday) == (0, 6, True) and seen == ["US/Central"]
    code, pix, midday = client.get_midday_pixmap(HERMANN, 2, 3, 50, 10)
    assert (code, pix.width(), midday) == (0, 6, True)
    monkeypatch.setattr(client._svc, "midday_image", lambda *a: (us.LatestImage(0, b"not an image"), False))
    assert client.get_midday_image(HERMANN, 2, 3, 50, 10) == (404, None, False)


def test_client_parameters_use_camera_nwis_id(cameras, monkeypatch):
    client = USGSClient()
    client.initialize()
    monkeypatch.setattr(client._svc, "get_available_parameters", lambda nwis: [nwis])
    assert client.get_available_parameters(HERMANN) == ["06934500"]


# ----------------------------------------------------------------------------------------------------------------------
# USGS_HIVIS setup and camera info
# ----------------------------------------------------------------------------------------------------------------------
def test_hivis_loads_cameras(hivis):
    assert hivis.get_camera_list() == [HERMANN, "NE_Platte_River_near_Grand_Island"]
    assert set(hivis.get_camera_dictionary()) == set(hivis.init_camera_dictionary())
    hivis.set_show_hidden(True)
    assert len(hivis.get_camera_list()) == 4 and hivis.is_hidden("HI_Kilauea_KWcam")
    assert hivis.toggle_show_hidden() is False


def test_hivis_unreachable_shows_message(user_root, messages, monkeypatch):
    monkeypatch.setattr(uh.USGSClient, "initialize", lambda self: (_ for _ in ()).throw(OSError("offline")))
    uh.USGS_HIVIS()
    assert messages == [("USGS NIMS Error", "Unable to access USGS NIMS Database!")]


def test_hivis_camera_info_tracks_ids(hivis):
    lines = hivis.get_camera_info(HERMANN)
    assert "tz: US/Central" in lines
    assert (hivis.get_camId(), hivis.get_nwisID(), hivis.get_camName()) == (
        HERMANN, "06934500", "Missouri River at Hermann")


# ----------------------------------------------------------------------------------------------------------------------
# Image count (local time window) and cache
# ----------------------------------------------------------------------------------------------------------------------
def test_image_count_converts_local_window_to_utc(hivis, list_files):
    n = hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12))      # CST = UTC-6, padded 30 s
    assert list_files[-1] == (f"{us.ENDPOINT_NEW}/listFiles?camId={HERMANN}&after=2026-11-30T13%3A59%3A30Z"
                              "&before=2026-11-30T18%3A00%3A30Z&limit=50000")
    assert n == 5 and [f[-24:-4] for f in hivis._cached_filenames] == [
        "2026-11-30T18-00-03Z", "2026-11-30T17-00-07Z", "2026-11-30T16-00-04Z", "2026-11-30T15-00-04Z",
        "2026-11-30T14-00-03Z"]


def test_image_count_whole_day(hivis, list_files):
    assert hivis.get_image_count(HERMANN, None, DAY, DAY, time(0), time(0)) == 11      # 00:00-00:00 = whole day
    assert list_files[-1] == (f"{us.ENDPOINT_NEW}/listFiles?camId={HERMANN}&after=2026-11-30T05%3A59%3A30Z"
                              "&before=2026-12-01T06%3A00%3A29Z&limit=50000")


def test_image_count_includes_image_on_the_end_hour(hivis, list_files):
    assert hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12)) == 5


def test_image_count_cache(hivis, list_files):
    hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12))
    assert hivis.get_cached_filenames(HERMANN, DAY, DAY, time(8), time(12)) == hivis._cached_filenames
    assert hivis.get_cached_filenames(HERMANN, DAY, DAY, time(9), time(12)) is None
    hivis._clear_cache()
    assert hivis.get_cached_filenames(HERMANN, DAY, DAY, time(8), time(12)) is None


def test_image_count_sends_api_key(hivis, list_files, monkeypatch):
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append(req.get_header("X-api-key"))
        return io.BytesIO(b"[]")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    hivis._client.set_api_key("secret")
    hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12))
    assert sent == ["secret"]


def test_image_count_empty_list_shows_message(hivis, messages, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: io.BytesIO(b"[]"))
    assert hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12)) == 0
    assert messages[-1][0] == "Images unavailable" and hivis._cache_params is None


def test_image_count_bad_json_shows_message(hivis, messages, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: io.BytesIO(b"<html>oops</html>"))
    assert hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12)) == 0
    assert messages[-1] == ("API Error", "Received invalid response from USGS HIVIS API")


def test_image_count_http_error_not_retried(hivis, messages, monkeypatch):
    monkeypatch.setattr(time_module, "sleep", lambda s: None)
    attempts = []

    def fail(req, timeout=None):
        attempts.append(1)
        raise HTTPError("u", 500, "Server Error", {}, None)
    monkeypatch.setattr("urllib.request.urlopen", fail)
    assert hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12)) == 0
    assert len(attempts) == 1 and messages[-1][0] == "API Error"


@pytest.mark.parametrize("error", [URLError("refused"), socket.gaierror("no DNS")])
def test_image_count_retries_network_errors(hivis, messages, monkeypatch, error):
    monkeypatch.setattr(time_module, "sleep", lambda s: None)
    attempts = []

    def fail(req, timeout=None):
        attempts.append(1)
        raise error
    monkeypatch.setattr("urllib.request.urlopen", fail)
    assert hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12)) == 0
    assert len(attempts) == 3 and messages[-1][0] == "Network Error"


def test_image_count_skips_unparseable_names(hivis, monkeypatch):
    names = json.loads(text("usgs_listfiles.json")) + ["notes.txt", f"{HERMANN}___bad.jpg"]
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: io.BytesIO(json.dumps(names).encode()))
    assert hivis.get_image_count(HERMANN, None, DAY, DAY, time(7), time(18)) == 11


# ----------------------------------------------------------------------------------------------------------------------
# Downloads and NWIS
# ----------------------------------------------------------------------------------------------------------------------
def test_download_images_uses_cache(hivis, list_files, monkeypatch, tmp_path):
    hivis.get_image_count(HERMANN, None, DAY, DAY, time(8), time(12))
    calls = len(list_files)
    got = []
    monkeypatch.setattr(hivis._client, "download_images_from_list",
                        lambda site, names, folder, progress: got.append(list(names)) or (len(names), 0))
    assert hivis.download_images(HERMANN, DAY, DAY, time(8), time(12), str(tmp_path)) == (5, 0)
    assert len(list_files) == calls and len(got[0]) == 5      # no new listFiles request


def test_download_images_cache_miss_recounts(hivis, list_files, monkeypatch, tmp_path):
    monkeypatch.setattr(hivis._client, "download_images_from_list", lambda site, names, folder, p: (len(names), 0))
    assert hivis.download_images(HERMANN, DAY, DAY, time(8), time(12), str(tmp_path)) == (5, 0)
    assert len(list_files) == 1


def test_download_images_failure_shows_message(hivis, list_files, messages, monkeypatch, tmp_path):
    def fail(*a):
        raise OSError("disk full")
    monkeypatch.setattr(hivis._client, "download_images_from_list", fail)
    assert hivis.download_images(HERMANN, DAY, DAY, time(8), time(12), str(tmp_path)) == (0, 0)
    assert messages[-1][0] == "Images unavailable"


def test_fetch_stage_and_discharge(hivis, messages, monkeypatch):
    monkeypatch.setattr(hivis._client, "fetch_stage_and_discharge", lambda *a: ("a.txt", "a.csv"))
    assert hivis.fetchStageAndDischarge("06934500", HERMANN, DAY, DAY, time(8), time(12), "f") == ("a.txt", "a.csv")

    def fail(*a):
        raise requests.exceptions.ConnectionError("offline")
    monkeypatch.setattr(hivis._client, "fetch_stage_and_discharge", fail)
    assert hivis.fetchStageAndDischarge("06934500", HERMANN, DAY, DAY, time(8), time(12), "f") == (None, None)
    assert messages[-1][0] == "USGS - Retrieval Error"


def test_build_image_datetime_filter(hivis):
    assert hivis.buildImageDateTimeFilter(1, DAY, DAY, time(8), time(12)) == (
        "&after=2026-12-01:07:59:30", "&before=2026-12-01:12:00:30")


def test_legacy_wrappers(hivis, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(hivis._client._svc, "_fetch_list_of_images",
                        lambda site, after, before: asked.append((site, after, before)) or "[]")
    assert hivis.fetchListOfImages(HERMANN, "&after=x", "&before=y") == "[]"
    assert asked == [(HERMANN, "&after=x", "&before=y")]
    out = tmp_path / "o.csv"
    hivis.reformat_file(str(SRC / "usgs_nwis_iv.rdb"), str(out))
    assert out.read_text().startswith("agency_cd,site_no,datetime")

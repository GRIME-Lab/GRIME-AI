#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""phenocam/Phenocam_API.py and phenocam/PhenoCam.py: the PhenoCam API client (pages, all records, counts, Excel
export) and the daily browse-page scraper with its time filter and image count.

Server responses are real ones saved in data/sources (first page of the cameras and roilists API, and the browse
page for NEON.D10.ARIK.DP1.20002 on 2025-04-15, which lists 30 images from 04:30 to 19:00). No test uses the
network.
"""
import datetime
import json
from pathlib import Path

import pandas as pd
import pytest

import GRIME_AI.phenocam.PhenoCam as pc
from GRIME_AI.phenocam.Phenocam_API import Phenocam_API

SRC = Path(__file__).parent / "data" / "sources"
DAY_URL = "https://phenocam.nau.edu/webcam/browse/NEON.D10.ARIK.DP1.20002/2025/04/15"


def text(name):
    return (SRC / name).read_text(encoding="utf-8")


class Resp:
    def __init__(self, body="", status=200, url="", history=()):
        self.text = body
        self.status_code = status
        self.url = url
        self.history = list(history)

    def raise_for_status(self):
        pass

    def json(self):
        return json.loads(self.text)


@pytest.fixture
def api():
    """Phenocam_API whose session answers from the saved first pages; requested URLs are recorded."""
    client = Phenocam_API()
    client.urls = []

    def fake_get(url, **k):
        client.urls.append(url)
        page = "phenocam_roilists_p1.json" if "roilists" in url else "phenocam_cameras_p1.json"
        return Resp(text(page))
    client.session.get = fake_get
    return client


# ----------------------------------------------------------------------------------------------------------------------
# Phenocam_API
# ----------------------------------------------------------------------------------------------------------------------
def test_get_cameras_requests_all_records(api):
    df = api.get_cameras()
    assert api.urls == ["https://phenocam.nau.edu/api/cameras/",
                        "https://phenocam.nau.edu/api/cameras/?format=json&limit=1095"]
    assert df["Sitename"].tolist()[:2] == ["aafcottawacfiaf14e", "aafcottawacfiaf14n"]
    assert {"Lat", "Lon", "date_first", "date_last"} <= set(df.columns)


def test_get_cameras_first_page_only(api):
    api.get_cameras(all_records=False)
    assert api.urls == ["https://phenocam.nau.edu/api/cameras/"]


def test_get_roilists(api):
    df = api.get_roilists()
    assert api.urls[-1] == "https://phenocam.nau.edu/api/roilists/?format=json&limit=1658"
    assert {"roi_name", "site", "roitype"} <= set(df.columns) and len(df) == 5


def test_camera_count_and_endpoints(api):
    assert api.get_camera_count() == 1095
    assert api.list_endpoints() == ["cameras", "roilists", "dailycounts", "middayimages"]
    assert api.get_endpoint_url("roilists") == "https://phenocam.nau.edu/api/roilists/"
    with pytest.raises(KeyError):
        api.get_endpoint_url("nope")


def test_fetch_plain_list_response(api):
    api.session.get = lambda url, **k: Resp('[{"a": {"b": 1}}]')
    assert api._fetch("x/").columns.tolist() == ["a.b"]


def test_get_cameras_with_counts(api):
    assert "camera_count" in api.get_cameras_with_counts().columns


def test_export_dailycounts(api, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "get_dailycounts",
                        lambda: pd.DataFrame({"Count": [3], "Date": ["2025-04-15"], "Camera": ["c"], "SiteName": ["s"]}))
    out = tmp_path / "counts.xlsx"
    api.export_dailycounts(str(out))
    assert pd.read_excel(out).columns.tolist() == ["sitename", "camera", "date", "count"]
    monkeypatch.setattr(api, "get_dailycounts", lambda: pd.DataFrame())
    api.export_dailycounts(str(tmp_path / "none.xlsx"))
    assert not (tmp_path / "none.xlsx").exists()


def test_export_all_to_excel(api, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "get_all", lambda: {"cameras": pd.DataFrame({"a": [1]}), "roilists": pd.DataFrame()})
    api.export_all_to_excel(str(tmp_path / "out"))
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["cameras.xlsx", "roilists.xlsx"]


# ----------------------------------------------------------------------------------------------------------------------
# PhenoCam browse-page scraper
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def browse(monkeypatch):
    def fake(url, **k):
        return Resp(text("phenocam_browse_day.html"), url=url)
    monkeypatch.setattr(pc, "http_get", fake)


def visible(start, end):
    return pc.PhenoCam().getVisibleImages(DAY_URL, start, end).getVisibleList()


def test_visible_images_whole_day(browse):
    images = visible(datetime.time(0, 0), datetime.time(0, 0))
    assert len(images) == 30
    first = images[0]
    assert first.fullPathAndFilename == ("https://phenocam.nau.edu/data/archive/NEON.D10.ARIK.DP1.20002/2025/04/"
                                         "NEON.D10.ARIK.DP1.20002_2025_04_15_043004.jpg")
    assert (first.hours, first.minutes, first.seconds) == ("04", "30", "04")


def test_visible_images_time_window(browse):
    images = visible(datetime.time(12, 0), datetime.time(13, 0))
    assert [i.hours + i.minutes for i in images] == ["1200", "1230", "1300"]


def test_visible_images_strict_seconds(browse, monkeypatch):
    monkeypatch.setattr(pc, "strict_time_filter", True)
    assert [i.hours + i.minutes for i in visible(datetime.time(12, 0), datetime.time(13, 0))] == ["1200", "1230"]


def test_visible_images_redirect_means_no_images(monkeypatch):
    monkeypatch.setattr(pc, "http_get", lambda url, **k: Resp(text("phenocam_browse_day.html"),
                                                              url="https://phenocam.nau.edu/webcam/browse/x/2025/",
                                                              history=[Resp(status=302)]))
    assert visible(datetime.time(0, 0), datetime.time(0, 0)) == []


def test_visible_images_server_error(monkeypatch):
    monkeypatch.setattr(pc, "http_get", lambda url, **k: Resp("", status=500, url=url))
    assert visible(datetime.time(0, 0), datetime.time(0, 0)) == []


def test_image_count_over_days(browse, monkeypatch):
    class Wheel:
        def __init__(self, *a, **k):
            pass
        setRange = setWindowTitle = show = setValue = close = lambda self, *a: None
    monkeypatch.setattr(pc, "QProgressWheel", Wheel)
    urls = []
    real = pc.PhenoCam.getVisibleImages
    monkeypatch.setattr(pc.PhenoCam, "getVisibleImages", lambda self, url, s, e: urls.append(url) or real(self, url, s, e))
    n = pc.PhenoCam().getPhenoCamImageCount("ARIK", "D10", datetime.date(2025, 4, 15), datetime.date(2025, 4, 16),
                                           datetime.time(12, 0), datetime.time(13, 0))
    assert n == 6
    assert urls == [DAY_URL, DAY_URL[:-2] + "16"]


def test_close_chrome_driver_without_driver():
    pc.PhenoCam().closeChromeDriver()            # no browser was started: nothing to close, no error
    assert pc.driver is None and pc.bChromeDriverLoaded is False


def test_daily_list():
    d = pc.dailyList([], [])
    d.setVisibleList([1])
    d.setVisibleList([2])
    d.setIRList([3])
    assert (d.getVisibleList(), d.getIRList()) == ([1, 2], [3])
    d.clear()
    assert d.getVisibleList() == [] and d.getIRList() == []

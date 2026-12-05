#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""neon/NEON_API.py: field site metadata (page link, download, CSV check and parsing), NEON API requests and errors,
available months, product abstract, the PhenoCam site table, the latest PhenoCam image, product data downloads
(FetchData) and the nitrate CSV.

Server responses are real ones saved in data/sources (NEON explore-field-sites page, field site metadata CSV
trimmed to 6 sites, site ARIK, product DP1.20002.001, PhenoCam network table trimmed to 6 cameras). FetchData runs
with stand-ins for neonutilities (zips_by_product, stack_by_table) that write the files NEON would. No test uses
the network. Runs in a temporary GRIME-AI folder.
"""
import io
import json
import os
from pathlib import Path

import pytest
import requests

import GRIME_AI.neon.NEON_API as na

SRC = Path(__file__).parent / "data" / "sources"
METADATA_LINK = "/field-sites/exports/NEON_Field_Site_Metadata_20261203"


def text(name):
    return (SRC / name).read_text(encoding="utf-8-sig")


class Resp:
    def __init__(self, body="", status=200, reason="OK", content=b""):
        self.text = body
        self.status_code = status
        self.reason = reason
        self.content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(str(self.status_code))

    def json(self):
        return json.loads(self.text)


@pytest.fixture
def api(user_root):
    return na.NEON_API()


@pytest.fixture
def get(monkeypatch):
    """Replace NEON_API's http_get with answers by URL substring; requests are recorded."""
    routes, seen = {}, []

    def fake(url, **kwargs):
        seen.append((url, kwargs))
        for key, resp in routes.items():
            if key in url:
                if isinstance(resp, Exception):
                    raise resp
                return resp
        return Resp("", 404, "Not Found")
    monkeypatch.setattr(na, "http_get", fake)
    fake.routes, fake.seen = routes, seen
    return fake


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
# CSV check and parsing
# ----------------------------------------------------------------------------------------------------------------------
def test_is_valid_csv_real_metadata():
    assert na.is_valid_csv(str(SRC / "neon_field_site_metadata.csv"))


@pytest.mark.parametrize("content", ["<!DOCTYPE html><html><body>Not found</body></html>", "only,a,header\n",
                                     "a,b,c\n1,2\n3,4,5\n"])
def test_is_valid_csv_rejects(content):
    assert not na.is_valid_csv(content)


def test_find_field_index():
    assert na.find_field_index(["field_site_id", "x"], "site_id") == 0
    assert na.find_field_index(["x", "site_id"], "site_id") == 1
    with pytest.raises(ValueError):
        na.find_field_index(["x"], "site_id")


def test_parse_real_metadata():
    sites = na.parse_NEON_field_site_metadata(str(SRC / "neon_field_site_metadata.csv"))
    assert [s.siteID for s in sites] == ["ABBY", "ARIK", "BARC", "BARR", "BART", "BIGC"]
    arik = sites[1]
    assert arik.siteName == "Arikaree River NEON"
    assert "NEON.D10.ARIK.DP1.20002" in arik.phenocamSite
    assert float(arik.latitude) == pytest.approx(39.758206, abs=1e-4)


def test_parse_metadata_with_field_prefix(tmp_path):
    lines = text("neon_field_site_metadata.csv").split("\n", 1)
    header = ",".join("field_" + h for h in lines[0].split(","))
    path = tmp_path / "m.csv"
    path.write_text(header + "\n" + lines[1], encoding="utf-8")
    assert [s.siteID for s in na.parse_NEON_field_site_metadata(str(path))][:2] == ["ABBY", "ARIK"]


def test_parse_metadata_invalid_or_missing_columns(tmp_path):
    html = tmp_path / "m.csv"
    html.write_text("<html><body>error</body></html>")
    with pytest.raises(ValueError):
        na.parse_NEON_field_site_metadata(str(html))
    other = tmp_path / "o.csv"
    other.write_text("a,b\n1,2\n")
    assert na.parse_NEON_field_site_metadata(str(other)) == []


# ----------------------------------------------------------------------------------------------------------------------
# Settings and API requests
# ----------------------------------------------------------------------------------------------------------------------
def test_defaults_and_setters(api):
    assert api._server == na.SERVER and api._auth_headers() == {}
    api.set_server("https://example.org/api/v0")
    assert api._server == "https://example.org/api/v0/"
    api.set_server(None)
    assert api._server == na.SERVER
    api.set_token("t")
    assert api._auth_headers() == {"X-API-Token": "t"}


def test_token_and_server_from_key_manager(user_root):
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    (settings / "api_keys.ini").write_text("[api_keys]\nneon_token = abc\nneon_endpoint = https://x.org/v0\n")
    api = na.NEON_API()
    assert api._token == "abc" and api._server == "https://x.org/v0/"


def test_get_json_success_sends_token(api, get):
    get.routes["sites/ARIK"] = Resp(text("neon_site_ARIK.json"))
    api.set_token("t")
    data = api.FetchSiteInfoFromNEON("ARIK")
    assert data["data"]["siteCode"] == "ARIK" and api.last_error == ""
    assert get.seen[-1] == (na.SERVER + "sites/ARIK", {"headers": {"X-API-Token": "t"}})


@pytest.mark.parametrize("resp, message", [
    (Resp("", 401, "Unauthorized"), "Check the NEON API token"),
    (Resp("", 503, "Service Unavailable"), "NEON returned HTTP 503 Service Unavailable"),
    (Resp("<html>"), "not JSON"),
    (requests.exceptions.ConnectionError("down"), "Could not reach NEON"),
])
def test_get_json_failures(api, get, resp, message):
    get.routes["sites"] = resp
    assert api.FetchAllSitesFromNEON() == {}
    assert message in api.last_error


def test_available_months_real(api, get):
    get.routes["sites/ARIK"] = Resp(text("neon_site_ARIK.json"))
    months = api.getAvailableMonths("ARIK", "DP1.20002.001")
    assert months[:3] == ["2016-12", "2017-01", "2017-02"] and len(months) > 100
    assert api.getAvailableMonths("ARIK", "DP1.99999.001") == []
    get.routes["sites/ARIK"] = Resp("", 500, "Error")
    assert api.getAvailableMonths("ARIK", "DP1.20002.001") == []


def test_product_abstract_real(api, get):
    get.routes["products/DP1.20002.001"] = Resp(text("neon_product_20002.json"))
    assert api.getProductAbstract("ARIK", "DP1.20002.001").startswith("Interactions between terrestrial vegetation")
    assert api.getProductAbstract("ARIK", "DP1.00000.001") == []


# ----------------------------------------------------------------------------------------------------------------------
# Field site table: page link, download, end to end
# ----------------------------------------------------------------------------------------------------------------------
def test_fetch_field_site_table_url_real_page(api, get):
    get.routes["explore-field-sites"] = Resp(text("neon_explore.html"))
    assert api.FetchFieldSiteTableURL("https://www.neonscience.org/field-sites/explore-field-sites") == METADATA_LINK


def test_fetch_field_site_table_url_no_link(api, get):
    get.routes["explore"] = Resp("<html><body><a href='/other'>x</a></body></html>")
    assert api.FetchFieldSiteTableURL("https://www.neonscience.org/explore") is None


class FakeSession:
    def __init__(self, timeout=None, body=b"", error=None):
        self.body, self.error, self.urls = body, error, []

    def get(self, url, stream=False):
        self.urls.append(url)
        if self.error:
            raise self.error
        session = self

        class Streamed:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield session.body
        return Streamed()

    def close(self):
        pass


def test_download_field_site_metadata(api, user_root, monkeypatch):
    session = FakeSession(body=(SRC / "neon_field_site_metadata.csv").read_bytes())
    monkeypatch.setattr(na, "TimeoutSession", lambda timeout=None: session)
    monkeypatch.setattr(na, "DOWNLOADS_DIR", user_root / "Downloads")
    path = api.Download_Field_Site_Metadata(METADATA_LINK)
    assert session.urls == ["https://www.neonscience.org" + METADATA_LINK + ".csv"]
    assert Path(path) == user_root / "Downloads" / "NEON" / "Metadata" / "NEON_Field_Site_Metadata_20261203.csv"
    assert Path(path).read_bytes() == (SRC / "neon_field_site_metadata.csv").read_bytes()


def test_download_field_site_metadata_failure_leaves_no_file(api, user_root, monkeypatch):
    monkeypatch.setattr(na, "TimeoutSession",
                        lambda timeout=None: FakeSession(error=requests.exceptions.ConnectionError("down")))
    monkeypatch.setattr(na, "DOWNLOADS_DIR", user_root / "Downloads")
    with pytest.raises(RuntimeError, match="Failed to download"):
        api.Download_Field_Site_Metadata(METADATA_LINK)
    assert list((user_root / "Downloads" / "NEON" / "Metadata").iterdir()) == []


def test_read_field_site_table_end_to_end(api, get, user_root, monkeypatch):
    get.routes["explore-field-sites"] = Resp(text("neon_explore.html"))
    monkeypatch.setattr(na.App_Utils, "check_url_validity", lambda self, url: 0)
    monkeypatch.setattr(na, "TimeoutSession",
                        lambda timeout=None: FakeSession(body=(SRC / "neon_field_site_metadata.csv").read_bytes()))
    monkeypatch.setattr(na, "DOWNLOADS_DIR", user_root / "Downloads")
    code, sites = api.readFieldSiteTable()
    assert code == 0 and len(sites) == 6


def test_read_field_site_table_unreachable_or_no_link(api, get, monkeypatch):
    monkeypatch.setattr(na.App_Utils, "check_url_validity", lambda self, url: -1)
    assert api.readFieldSiteTable() == (-1, [])
    monkeypatch.setattr(na.App_Utils, "check_url_validity", lambda self, url: 0)
    get.routes["explore-field-sites"] = Resp("<html></html>")
    assert api.readFieldSiteTable() == (-1, [])


# ----------------------------------------------------------------------------------------------------------------------
# PhenoCam table and latest image
# ----------------------------------------------------------------------------------------------------------------------
def test_scrape_phenocam_table_real(api, get):
    get.routes["network/table"] = Resp(text("phenocam_network_table.html"))
    table = api.scrape_phenocam_table()
    assert len(table) == 6
    assert table["aafcottawacfiaf14e"] == {
        "lat": 45.2921, "lon": -75.7664, "elev_m": 90.0,
        "site_description": "AAFC Site - Ottawa (On) - CFIA - Field F14 - East Flux Tower",
        "link": "/webcam/sites/aafcottawacfiaf14e/"}


def test_scrape_phenocam_table_without_table(api, get):
    get.routes["network/table"] = Resp("<html><body>maintenance</body></html>")
    with pytest.raises(ValueError):
        api.scrape_phenocam_table()


def test_download_latest_image(api, get, qapp):
    import cv2
    import numpy as np
    jpeg = cv2.imencode(".jpg", np.zeros((4, 6, 3), np.uint8))[1].tobytes()
    get.routes["NEON.D10.ARIK.DP1.20002.jpg"] = Resp(content=jpeg)
    status, pix, count = api.DownloadLatestImage("ARIK", "D10")
    assert (status, count, pix.width()) == (200, 1, 6)
    assert get.seen[-1][0] == "https://phenocam.nau.edu/data/latest/NEON.D10.ARIK.DP1.20002.jpg"
    assert api.DownloadLatestImage("XXXX", "D99")[::2] == (404, 0)


def test_download_latest_image_server_error_and_no_connection(api, get, qapp):
    get.routes["NEON.D10.ARIK"] = Resp("", 503, "Service Unavailable")
    assert api.DownloadLatestImage("ARIK", "D10") == (503, [], 0)
    get.routes["NEON.D10.ARIK"] = requests.exceptions.ConnectionError("down")
    assert api.DownloadLatestImage("ARIK", "D10") == (-1, [], 0)


# ----------------------------------------------------------------------------------------------------------------------
# Smaller branches
# ----------------------------------------------------------------------------------------------------------------------
def test_is_valid_csv_strips_bom_and_handles_unsniffable_text():
    assert na.is_valid_csv("\ufeffsite_id,site_name\nARIK,Arikaree River\n")
    assert na.is_valid_csv("x\n1\n")                      # one column: the sniffer gives up, commas assumed
    assert not na.is_valid_csv("\n\n\n")


def test_key_manager_failure_keeps_defaults(user_root, monkeypatch):
    def broken():
        raise OSError("settings locked")
    monkeypatch.setattr(na, "APIKeyManager", broken)
    api = na.NEON_API()
    assert api._token == "" and api._server == na.SERVER


def test_field_site_table_url_uses_last_of_several_links(api, get):
    get.routes["explore"] = Resp("<a href='/x/Metadata_2024'>a</a><a href='/x/Metadata_2026'>b</a>")
    assert api.FetchFieldSiteTableURL("https://www.neonscience.org/explore") == "/x/Metadata_2026"


def test_read_field_site_table_bad_csv(api, get, user_root, monkeypatch):
    get.routes["explore-field-sites"] = Resp(text("neon_explore.html"))
    monkeypatch.setattr(na.App_Utils, "check_url_validity", lambda self, url: 0)
    monkeypatch.setattr(na, "TimeoutSession", lambda timeout=None: FakeSession(body=b"<html>maintenance</html>"))
    monkeypatch.setattr(na, "DOWNLOADS_DIR", user_root / "Downloads")
    assert api.readFieldSiteTable() == (-2, [])


def test_scrape_phenocam_table_skips_short_and_bad_rows(api, get):
    get.routes["network/table"] = Resp(
        "<table><tr><th>Camera</th></tr>"
        "<tr><td>short</td><td>1</td></tr>"
        "<tr><td>badlat</td><td>n/a</td><td>2</td><td>3</td><td>x</td></tr>"
        "<tr><td>plain</td><td>41.1</td><td>-96.5</td><td>350</td><td>Platte</td></tr></table>")
    assert api.scrape_phenocam_table() == {
        "plain": {"lat": 41.1, "lon": -96.5, "elev_m": 350.0, "site_description": "Platte", "link": None}}


# ----------------------------------------------------------------------------------------------------------------------
# Product data download (FetchData) and the nitrate CSV
# ----------------------------------------------------------------------------------------------------------------------
PRODUCT = "DP1.20033.001: Nitrate in surface water"
FOLDER = "20033 - Nitrate in surface water"
NITRATE_HEADER = ("domainID,siteID,horizontalPosition,verticalPosition,startDateTime,endDateTime,surfWaterNitrateMean,"
                  "surfWaterNitrateMinimum,surfWaterNitrateMaximum,surfWaterNitrateVariance,surfWaterNitrateNumPts,"
                  "surfWaterNitrateExpUncert,surfWaterNitrateStdErMean,finalQF,publicationDate,release")
NITRATE_ROWS = [
    "D10,ARIK,102,100,2024-05-01T00:00:00Z,2024-05-01T00:15:00Z,1.23,1.1,1.4,0.01,15,0.2,0.02,0,20250101T000000Z,"
    "RELEASE-2025",
    "D10,ARIK,102,100,2024-05-01T00:15:00Z,2024-05-01T00:30:00Z,,,,,,,,1,20250101T000000Z,PROVISIONAL",
]


class FakeProgressWheel:
    made = []

    def __init__(self):
        self.values, self.closed = [], False
        FakeProgressWheel.made.append(self)

    def setRange(self, lo, hi):
        self.range = (lo, hi)

    def show(self):
        pass

    def setValue(self, value):
        self.values.append(value)

    def close(self):
        self.closed = True


@pytest.fixture
def neon_download(user_root, monkeypatch):
    """Stand-ins for neonutilities and the settings; log holds what each was asked to do."""
    scratch = user_root / "Scratchpad"
    log = {"scratch": str(scratch), "zips": [], "stack": [], "stacked": ["NSW_15_minute.csv", "variables_20033.csv"],
           "zips_error": None}

    class Settings:
        def getValue(self, key):
            log.setdefault("keys", []).append(key)
            return log["scratch"]

    def zips_by_product(**kw):
        log["zips"].append(kw)
        if log["zips_error"]:
            raise log["zips_error"]
        folder = os.path.join(kw["savepath"], "filesToStack20033")
        os.makedirs(folder, exist_ok=True)
        open(os.path.join(folder, "NEON.D10.ARIK.DP1.20033.001.2024-05.basic.zip"), "wb").close()

    def stack_by_table(filepath, savepath):
        log["stack"].append((filepath, savepath))
        if log["stacked"] is None:
            return
        out = os.path.join(savepath, "stackedFiles")
        os.makedirs(out, exist_ok=True)
        for name in log["stacked"]:
            with open(os.path.join(out, name), "w") as f:
                f.write(NITRATE_HEADER + "\n" + "\n".join(NITRATE_ROWS) + "\n")

    FakeProgressWheel.made = []
    monkeypatch.setattr(na, "JsonEditor", Settings)
    monkeypatch.setattr(na, "QProgressWheel", FakeProgressWheel)
    monkeypatch.setattr(na, "zips_by_product", zips_by_product)
    monkeypatch.setattr(na, "stack_by_table", stack_by_table)
    monkeypatch.setattr(na, "SCRATCHPAD_DIR", scratch)
    return log


def test_fetch_data(api, neon_download, user_root):
    downloads = user_root / "Downloads" / "NEON" / "data"
    stale = os.path.join(neon_download["scratch"], FOLDER, "old.csv")
    os.makedirs(os.path.dirname(stale))
    open(stale, "w").close()
    assert api.FetchData("ARIK", PRODUCT, "2024-05", "2024-06", str(downloads)) == 0
    dest = downloads / FOLDER
    assert api.dest == str(dest) and sorted(os.listdir(dest)) == ["NSW_15_minute.csv", "variables_20033.csv"]
    assert neon_download["zips"] == [dict(dpid="DP1.20033.001", site="ARIK", savepath=neon_download["scratch"],
                                          startdate="2024-05", enddate="2024-06", package="basic",
                                          include_provisional=True, check_size=False)]
    assert neon_download["stack"] == [(os.path.join(neon_download["scratch"], "filesToStack20033"),
                                       os.path.join(neon_download["scratch"], FOLDER))]
    assert os.listdir(neon_download["scratch"]) == []                 # zips, stale and stacked folders removed
    bar = FakeProgressWheel.made[0]
    assert bar.values == [20, 40, 60, 100] and bar.closed and api.last_error == ""


def test_fetch_data_sends_token(api, neon_download, user_root):
    api.set_token("my-neon-token")
    api.FetchData("ARIK", PRODUCT, "2024-05", "2024-05", str(user_root / "d"))
    assert neon_download["zips"][0]["token"] == "my-neon-token"


def test_fetch_data_without_scratchpad_setting(api, neon_download, user_root):
    neon_download["scratch"] = None
    assert api.FetchData("ARIK", PRODUCT, "2024-05", "2024-05", str(user_root / "d")) == 0
    assert neon_download["zips"][0]["savepath"] == os.path.normpath(str(user_root / "Scratchpad"))


def test_fetch_data_download_failure(api, neon_download, user_root):
    neon_download["zips_error"] = requests.exceptions.ConnectionError("NEON unreachable")
    assert api.FetchData("ARIK", PRODUCT, "2024-05", "2024-05", str(user_root / "d")) == -1
    assert api.last_error == "NEON download failed: NEON unreachable"
    assert FakeProgressWheel.made[0].closed and neon_download["stack"] == []


def test_fetch_data_nothing_stacked(api, neon_download, user_root):
    neon_download["stacked"] = None
    assert api.FetchData("ARIK", PRODUCT, "2024-05", "2024-05", str(user_root / "d")) == -1
    assert api.last_error == "NEON returned no stacked files for DP1.20033.001 at ARIK"
    assert os.listdir(user_root / "d" / FOLDER) == []


def test_parse_nitrate_csv(api, neon_download, user_root):
    api.FetchData("ARIK", PRODUCT, "2024-05", "2024-05", str(user_root / "d"))
    rows = api.parseNitrateCSV()
    assert len(rows) == 2
    first, blank = rows
    assert (first.siteID, first.startDateTime, first.getNitrateMean()) == ("ARIK", "2024-05-01T00:00:00Z", 1.23)
    assert (first.surfWaterNitrateNumPts, first.finalQF, first.release) == (15.0, 0.0, "RELEASE-2025")
    assert (blank.surfWaterNitrateMean, blank.surfWaterNitrateStdErMean, blank.finalQF) == (0.0, 0.0, 1.0)


def test_parse_nitrate_csv_header_only(api, tmp_path):
    api.dest = str(tmp_path)
    (tmp_path / "NSW_15_minute.csv").write_text(NITRATE_HEADER + "\n")
    assert api.parseNitrateCSV() == []

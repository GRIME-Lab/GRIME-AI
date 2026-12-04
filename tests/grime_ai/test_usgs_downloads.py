#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Oct 29, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""USGS image downloads: parallel downloads, cancellation, skipping existing files, failures, and use of the
cached image list.
No network: image requests are answered by a fake that returns a small file."""
import os
import threading
import time as clock
from datetime import date, time

import pytest

from GRIME_AI.usgs import usgs_service


class _NoKeys:
    """Stands in for APIKeyManager so the tests never read or write user settings."""
    def get_usgs_key(self):
        return ""

    def get_usgs_endpoint(self):
        return usgs_service.ENDPOINT_NEW


class _FakeHIVIS:
    """Stands in for USGS_HIVIS: returns a cached image list for one set of parameters."""
    def __init__(self, names, params):
        self.names, self.params, self.calls = names, params, 0

    def get_cached_filenames(self, *params):
        self.calls += 1
        return self.names if params == self.params else None


SITE = "NE_Test_Site"
NAMES = [f"{SITE}___2026-05-01T{h:02d}-00-00Z.jpg" for h in range(8, 18)]


@pytest.fixture
def downloads(monkeypatch):
    """A USGSService with no network access. Returns (service, list of URLs requested, gap-report folders)."""
    monkeypatch.setattr(usgs_service, "APIKeyManager", _NoKeys)
    requested, reports = [], []

    class Image:
        content = b"jpg"

        def raise_for_status(self):
            pass

    def fake_get(url, timeout=None, **kwargs):
        requested.append(url)
        if "FAIL" in url:
            raise OSError("simulated download failure")
        return Image()

    monkeypatch.setattr(usgs_service.requests, "get", fake_get)
    svc = usgs_service.USGSService()
    monkeypatch.setattr(svc, "_write_gap_report", lambda site, folder: reports.append(folder))
    monkeypatch.setattr(svc, "_collect_image_names",
                        lambda *a, **k: pytest.fail("image list was fetched instead of using the cache"))
    return svc, requested, reports


def test_downloads_every_image_without_cancel(downloads, tmp_path):
    svc, requested, reports = downloads
    downloaded, missing = svc.download_images_from_list(SITE, NAMES, str(tmp_path))
    assert (downloaded, missing) == (len(NAMES), 0)
    assert sorted(os.listdir(tmp_path)) == sorted(NAMES)
    assert reports == [str(tmp_path)]


def test_downloads_run_in_parallel(downloads, tmp_path, monkeypatch):
    svc, _, _ = downloads
    active, peak, lock = [0], [0], threading.Lock()

    class Image:
        content = b"jpg"

        def raise_for_status(self):
            pass

    def slow_get(url, timeout=None, **kwargs):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        clock.sleep(0.05)
        with lock:
            active[0] -= 1
        return Image()
    monkeypatch.setattr(usgs_service.requests, "get", slow_get)
    assert svc.download_images_from_list(SITE, NAMES, str(tmp_path), max_workers=4) == (len(NAMES), 0)
    assert peak[0] == 4
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".part")]


def test_cancel_mid_download_stops_at_next_image(downloads, tmp_path):
    svc, requested, _ = downloads
    stop_after = 4
    downloaded, missing = svc.download_images_from_list(
        SITE, NAMES, str(tmp_path), cancel_check=lambda: len(requested) >= stop_after, max_workers=1)
    assert downloaded == stop_after
    assert len(os.listdir(tmp_path)) == stop_after


def test_cancel_lets_running_downloads_finish(downloads, tmp_path):
    svc, requested, _ = downloads
    finished = []                                          # cancel once the first download has finished
    downloaded, _ = svc.download_images_from_list(
        SITE, NAMES, str(tmp_path), max_workers=3, cancel_check=lambda: bool(finished),
        progress=lambda i, n, label: finished.append(i) if i else None)
    assert downloaded == len(requested) == 3              # the 3 already started finish; no new ones
    assert len(os.listdir(tmp_path)) == 3


def test_cancel_before_first_image_downloads_nothing(downloads, tmp_path):
    svc, requested, _ = downloads
    assert svc.download_images_from_list(SITE, NAMES, str(tmp_path), cancel_check=lambda: True) == (0, 0)
    assert requested == []


def test_gap_report_written_after_cancel(downloads, tmp_path):
    svc, _, reports = downloads
    svc.download_images_from_list(SITE, NAMES, str(tmp_path), cancel_check=lambda: True)
    assert reports == [str(tmp_path)]


def test_existing_images_are_skipped_and_not_counted(downloads, tmp_path):
    svc, requested, _ = downloads
    (tmp_path / NAMES[0]).write_bytes(b"already here")
    (tmp_path / NAMES[1]).write_bytes(b"")                 # empty file: downloaded again
    downloaded, _ = svc.download_images_from_list(SITE, NAMES, str(tmp_path))
    assert downloaded == len(NAMES) - 1
    assert not any(url.endswith(NAMES[0]) for url in requested)
    assert (tmp_path / NAMES[0]).read_bytes() == b"already here"


def test_failed_image_counted_as_missing(downloads, tmp_path):
    svc, _, _ = downloads
    names = NAMES[:3] + [f"{SITE}___FAIL.jpg"]
    assert svc.download_images_from_list(SITE, names, str(tmp_path)) == (3, 1)


def test_progress_reported_for_each_image(downloads, tmp_path):
    svc, _, _ = downloads
    calls = []
    svc.download_images_from_list(SITE, NAMES, str(tmp_path),
                                  progress=lambda i, n, label: calls.append((i, n, label)))
    assert calls[0] == (0, len(NAMES), None)                              # before the first download
    assert [(i, n) for i, n, _ in calls[1:]] == [(i, len(NAMES)) for i in range(1, len(NAMES) + 1)]
    assert sorted(label for _, _, label in calls[1:]) == sorted(NAMES)


def test_progress_and_cancel_run_on_the_calling_thread(downloads, tmp_path):
    svc, _, _ = downloads
    threads = set()
    svc.download_images_from_list(SITE, NAMES, str(tmp_path), max_workers=4,
                                  progress=lambda *a: threads.add(threading.get_ident()),
                                  cancel_check=lambda: threads.add(threading.get_ident()) or False)
    assert threads == {threading.get_ident()}


def test_download_images_uses_cached_list_and_honors_cancel(downloads, tmp_path):
    svc, requested, _ = downloads
    params = (SITE, date(2026, 5, 1), date(2026, 5, 1), time(8, 0), time(17, 59))
    svc.hivis = _FakeHIVIS(NAMES, params)
    downloaded, _ = svc.download_images(*params, str(tmp_path), cancel_check=lambda: len(requested) >= 2,
                                        max_workers=1)
    assert svc.hivis.calls == 1
    assert downloaded == 2

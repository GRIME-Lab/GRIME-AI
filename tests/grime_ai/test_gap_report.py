#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Oct 29, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Download gap report: timestamp parsing, capture cadence, and missing-image detection."""
import csv
import os
from datetime import datetime

import pytest

from GRIME_AI.reporting import gap_report as gr


@pytest.mark.parametrize("name, expected, is_utc", [
    ("NE_Site___2026-01-01T17-00-31Z.jpg", datetime(2026, 1, 1, 17, 0, 31), True),
    ("x_2026-01-01T17:00:31Z.jpg", datetime(2026, 1, 1, 17, 0, 31), True),
    ("harvard_2026_01_01_170031.jpg", datetime(2026, 1, 1, 17, 0, 31), False),
    ("cam_20260101_170031.jpg", datetime(2026, 1, 1, 17, 0, 31), False),
])
def test_parse_timestamp_formats(name, expected, is_utc):
    assert gr.parse_timestamp(name) == (expected, is_utc)


def test_parse_timestamp_rejects_unrecognized_name():
    assert gr.parse_timestamp("IMG_0001.jpg") is None


@pytest.mark.parametrize("tz, iana", [("CST", "America/Chicago"), ("cdt", "America/Chicago"),
                                      ("America/Denver", "America/Denver"), ("", None)])
def test_resolve_usgs_tz(tz, iana):
    assert gr.resolve_usgs_tz(tz) == iana


def listing(tmp_path, names):
    path = tmp_path / "listing.txt"
    path.write_text("\n".join(names))
    return path


def test_analyze_finds_missing_slots(tmp_path):
    """Hourly captures 08:00-16:00 over three days, with 12:00 missing on day 2."""
    names = [f"site_2026_05_{d:02d}_{h:02d}0000.jpg" for d in (1, 2, 3) for h in range(8, 17)
             if not (d == 2 and h == 12)]
    a = gr.analyze(listing(tmp_path, names))
    assert a["cadence"] == 60
    assert a["window"] == (8 * 60, 16 * 60)
    assert a["n_expected"] == 27
    assert a["n_missing_slots"] == 1
    assert a["missing_days"] == []
    assert len(a["gap_events"]) == 1


def test_analyze_reports_missing_day(tmp_path):
    names = [f"site_2026_05_{d:02d}_{h:02d}0000.jpg" for d in (1, 3) for h in range(8, 17)]
    a = gr.analyze(listing(tmp_path, names))
    assert [d.day for d in a["missing_days"]] == [2]
    assert a["n_missing_slots"] == 9


def test_analyze_absorbs_clock_jitter(tmp_path):
    """Captures a few seconds off schedule still land in their slots."""
    names = [f"site_2026_05_01_{h:02d}{m:02d}{s:02d}.jpg"
             for h, m, s in [(8, 0, 4), (8, 59, 57), (10, 0, 11), (10, 59, 50), (12, 0, 2)]]
    a = gr.analyze(listing(tmp_path, names))
    assert a["n_missing_slots"] == 0


def test_analyze_rejects_folder_without_timestamps(tmp_path):
    with pytest.raises(ValueError):
        gr.analyze(listing(tmp_path, ["IMG_0001.jpg", "IMG_0002.jpg"]))


# ----------------------------------------------------------------------------------------------------------------------
# Around the clock, time zones, and the reports
# ----------------------------------------------------------------------------------------------------------------------
def hivis(day, h, m, s=0):
    return f"NE_Site___2026-07-{day:02d}T{h:02d}-{m:02d}-{s:02d}Z.jpg"


def test_continuous_capture_uses_the_whole_day(tmp_path):
    names = [hivis(d, h, m) for d in (1, 2) for h in range(24) for m in (0, 15, 30, 45)]
    a = gr.analyze(listing(tmp_path, names))
    assert a["window"] == (0, 24 * 60 - 15) and len(a["slots"]) == 96 and a["n_missing_slots"] == 0


def test_capture_seconds_before_midnight_counts_as_the_next_days_midnight(tmp_path):
    """A camera whose clock runs 10 s early stamps its 00:00 capture 23:59:50 the day before."""
    names = []
    for d in (1, 2, 3):
        for h in range(24):
            for m in (0, 15, 30, 45):
                if (h, m) == (0, 0):
                    names.append(hivis(d - 1, 23, 59, 50) if d > 1 else hivis(1, 0, 0))
                else:
                    names.append(hivis(d, h, m))
    names.append(hivis(3, 23, 59, 50))            # the final capture rolls past the last day
    a = gr.analyze(listing(tmp_path, names))
    assert a["n_missing_slots"] == 0 and a["last"].day == 3


def test_utc_captures_are_shown_in_the_site_time_zone(tmp_path):
    names = [hivis(1, h, 0) for h in range(17, 20)]            # 17:00-19:00 UTC = 12:00-14:00 CDT
    a = gr.analyze(listing(tmp_path, names), tz_name="America/Chicago")
    assert a["window"] == (12 * 60, 14 * 60) and a["tz"] == "America/Chicago"


def test_given_cadence_overrides_the_inferred_one(tmp_path):
    names = [f"site_2026_05_01_{h:02d}0000.jpg" for h in range(8, 13)]
    a = gr.analyze(listing(tmp_path, names), cadence_minutes=30)
    assert a["cadence"] == 30 and a["n_missing_slots"] == 4


def test_cadence_falls_back_to_15_minutes_for_one_image(tmp_path):
    a = gr.analyze(listing(tmp_path, ["site_2026_05_01_120000.jpg"]))
    assert a["cadence"] == 15 and a["n_expected"] == 1


def test_folder_listing_only_counts_images(tmp_path):
    for h in (8, 9, 10):
        (tmp_path / f"site_2026_05_01_{h:02d}0000.jpg").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("site_2026_05_01_110000")
    a = gr.analyze(tmp_path)
    assert a["n_files"] == 3 and a["n_missing_slots"] == 0


def test_missing_source():
    with pytest.raises(FileNotFoundError):
        gr.analyze("no/such/folder")


@pytest.mark.parametrize("folder, expected", [
    ("site/Images", "site/reports"), ("site/images", "site/reports"), ("downloads", "downloads/reports")])
def test_reports_folder(folder, expected):
    assert gr.reports_folder_for(folder).replace("\\", "/") == expected


@pytest.fixture
def report_folder(tmp_path):
    images = tmp_path / "site" / "Images"
    images.mkdir(parents=True)
    for d in (1, 2, 3):
        for h in range(8, 17):
            if (d, h) in ((2, 12), (2, 13)):
                continue
            (images / f"site_2026_05_{d:02d}_{h:02d}0000.jpg").write_bytes(b"")
    return images


def test_generate_gap_report_writes_html_csv_and_pdf(report_folder):
    html_path, csv_path = gr.generate_gap_report(str(report_folder))
    reports = report_folder.parent / "reports"
    assert html_path == str(reports / "image_download_report.html") and csv_path == str(reports / "image_gaps.csv")
    assert (reports / "image_download_report.pdf").read_bytes().startswith(b"%PDF")
    with open(csv_path, newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows == [["gap_start_date", "gap_start_time", "gap_end_date", "gap_end_time", "n_missing_slots"],
                    ["2026-05-02", "12:00", "2026-05-02", "13:00", "2"]]
    text = open(html_path, encoding="utf-8").read()
    assert "92.6%" in text and "60-min cadence" in text and "<svg" in text and "2026-05-02 12:00" in text


def test_report_marks_whole_missing_days(tmp_path):
    names = [f"site_2026_05_{d:02d}_{h:02d}0000.jpg" for d in (1, 3) for h in range(8, 10)]
    a = gr.analyze(listing(tmp_path, names))
    html_path, _ = gr.write_report(a, tmp_path / "out")
    text = open(html_path, encoding="utf-8").read()
    assert "MISSING" in text and 'Days fully absent</div><div class="v">1<' in text


def test_html_escapes_the_source_name(tmp_path):
    source = tmp_path / "Smith & Jones.txt"          # '&' is legal in Windows file names; '<' and '>' are not
    source.write_text("site_2026_05_01_120000.jpg")
    html_path, _ = gr.write_report(gr.analyze(source), tmp_path / "out")
    text = open(html_path, encoding="utf-8").read()
    assert "Smith &amp; Jones.txt" in text and "Smith & Jones" not in text


def test_pdf_report_pages_the_gap_table(tmp_path):
    """More than 38 gap events continue on a second table page."""
    names = [f"site_2026_05_{d:02d}_{h:02d}0000.jpg" for d in range(1, 31) for h in (8, 10, 12)]
    names += [f"site_2026_06_01_{h:02d}0000.jpg" for h in range(8, 13)]
    a = gr.analyze(listing(tmp_path, names), cadence_minutes=60)      # 09:00 and 11:00 missing every day
    assert len(a["gap_events"]) > 38
    path = gr.write_pdf_report(a, tmp_path)
    import re
    assert len(re.findall(rb"/Type\s*/Page\b", open(path, "rb").read())) == 3   # summary + 2 table pages


def test_pdf_failure_does_not_stop_the_report(report_folder, monkeypatch):
    monkeypatch.setattr(gr, "write_pdf_report", lambda a, d: 1 / 0)
    html_path, _ = gr.generate_gap_report(str(report_folder), out_dir=str(report_folder / "r"))
    assert os.path.isfile(html_path)


def test_command_line(report_folder, monkeypatch, capsys):
    import runpy
    import sys
    monkeypatch.setattr(sys, "argv", ["gap_report.py", str(report_folder), "--tz", "CST"])
    runpy.run_path(gr.__file__, run_name="__main__")
    assert "wrote" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["gap_report.py"])
    with pytest.raises(SystemExit):
        runpy.run_path(gr.__file__, run_name="__main__")

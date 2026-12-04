#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Matching USGS HIVIS image times to NWIS sensor readings: time zones, tolerance, match status,
gaps and the CSV/XLSX report."""
import csv
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from openpyxl import load_workbook

from GRIME_AI.SensorImageCorrelator import SensorImageCorrelator

SITE = "NE_Platte_River_near_Grand_Island"
HEADER = "agency_cd,site_no,datetime,tz_cd,94479_00065,94479_00065_cd,94480_00060,94480_00060_cd\n"

RDB = (
    "# //UNITED STATES GEOLOGICAL SURVEY\n"
    "# Data provided for site 06770500\n"
    "#            TS   parameter     Description\n"
    "#         94479       00065     Gage height, feet\n"
    "#         94480       00060     Discharge, cubic feet per second\n"
    "#\n"
    "agency_cd\tsite_no\tdatetime\ttz_cd\t94479_00065\t94479_00065_cd\t94480_00060\t94480_00060_cd\n"
    "5s\t15s\t20d\t6s\t14n\t10s\t14n\t10s\n"
    "USGS\t06770500\t2026-07-01 07:00\tCDT\t3.10\tP\t1200\tP\n"
    "USGS\t06770500\t2026-07-01 07:15\tCDT\t3.12\tP\t1210\tP\n"
)


def image_name(utc):
    return f"{SITE}___{utc:%Y-%m-%dT%H-%M-%S}Z.jpg"


def make_images(folder, times):
    folder.mkdir(parents=True, exist_ok=True)
    for t in times:
        (folder / image_name(t)).write_bytes(b"")


def write_csv(path, rows, header=HEADER):
    path.write_text(header + "".join(",".join(map(str, r)) + "\n" for r in rows))
    return str(path)


def utc(h, m=0, s=0):
    return datetime(2026, 7, 1, h, m, s, tzinfo=timezone.utc)


@pytest.fixture
def sic():
    return SensorImageCorrelator()


# ----------------------------------------------------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------------------------------------------------
def test_scan_images_parses_utc_and_skips_others(sic, tmp_path):
    make_images(tmp_path, [utc(12, 15), utc(12, 0)])
    (tmp_path / f"{SITE}___2026-07-01T12-30-00Z.PNG").write_bytes(b"")
    (tmp_path / "no_timestamp.jpg").write_bytes(b"")
    (tmp_path / f"{SITE}___2026-02-30T12-00-00Z.jpg").write_bytes(b"")   # not a real date
    (tmp_path / "notes.txt").write_bytes(b"")
    df = sic._scan_images(str(tmp_path), recursive=False)
    assert list(df["utc"]) == [utc(12), utc(12, 15), utc(12, 30)]
    assert sorted(sic._unparseable_images) == sorted(["no_timestamp.jpg", f"{SITE}___2026-02-30T12-00-00Z.jpg"])


def test_scan_images_recursive(sic, tmp_path):
    make_images(tmp_path / "a", [utc(12)])
    make_images(tmp_path / "b" / "c", [utc(13)])
    assert len(sic._scan_images(str(tmp_path), recursive=False)) == 0
    assert len(sic._scan_images(str(tmp_path), recursive=True)) == 2


def test_scan_images_missing_folder(sic, tmp_path):
    assert sic._scan_images(str(tmp_path / "gone"), recursive=False).empty


# ----------------------------------------------------------------------------------------------------------------------
# Sensor files
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tz, local, expected", [
    ("UTC", "2026-07-01 12:00", utc(12)),
    ("CDT", "2026-07-01 07:00", utc(12)),
    ("CST", "2026-01-01 06:00", datetime(2026, 1, 1, 12, tzinfo=timezone.utc)),
    ("EDT", "2026-07-01 08:00:30", utc(12, 0, 30)),
    ("akst", "2026-01-01 03:00", datetime(2026, 1, 1, 12, tzinfo=timezone.utc)),
])
def test_sensor_times_converted_to_utc(sic, tmp_path, tz, local, expected):
    df = sic._read_sensor_file(write_csv(tmp_path / "s.csv", [["USGS", 1, local, tz, 3.1, "P", 1200, "P"]]))
    assert df["utc"].iloc[0] == expected


def test_unknown_time_zone_treated_as_utc_and_reported(sic, tmp_path):
    df = sic._read_sensor_file(write_csv(tmp_path / "s.csv", [["USGS", 1, "2026-07-01 12:00", "XYZ", 1, "P", 2, "P"]]))
    assert df["utc"].iloc[0] == utc(12)
    assert sic._unknown_tz == ["XYZ"]


def test_unparseable_sensor_rows_dropped_and_counted(sic, tmp_path):
    df = sic._read_sensor_file(write_csv(tmp_path / "s.csv", [
        ["USGS", 1, "2026-07-01 12:00", "UTC", 1, "P", 2, "P"],
        ["USGS", 1, "yesterday", "UTC", 1, "P", 2, "P"]]))
    assert len(df) == 1 and sic._sensor_bad_rows == 1


def test_sensor_rows_sorted_and_parameter_columns_found(sic, tmp_path):
    df = sic._read_sensor_file(write_csv(tmp_path / "s.csv", [
        ["USGS", 1, "2026-07-01 12:15", "UTC", 1, "P", 2, "P"],
        ["USGS", 1, "2026-07-01 12:00", "UTC", 1, "P", 2, "P"]]))
    assert list(df["utc"]) == [utc(12), utc(12, 15)]
    assert sic._param_columns == ["94479_00065", "94480_00060"]


def test_sensor_file_without_datetime_column(sic, tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="no 'datetime' column"):
        sic._read_sensor_file(str(path))


def test_raw_rdb_file_drops_format_row_and_names_parameters(sic, tmp_path):
    path = tmp_path / "s.txt"
    path.write_text(RDB)
    df = sic._read_sensor_file(str(path))
    assert list(df["utc"]) == [utc(12), utc(12, 15)]
    assert sic._param_columns == ["Gage height, feet [94479_00065]",
                                  "Discharge, cubic feet per second [94480_00060]"]


def test_reformatted_csv_takes_names_from_sibling_rdb(sic, tmp_path):
    (tmp_path / "s.txt").write_text(RDB)
    write_csv(tmp_path / "s.csv", [["USGS", 1, "2026-07-01 12:00", "UTC", 1, "P", 2, "P"]])
    sic._read_sensor_file(str(tmp_path / "s.csv"))
    assert sic._param_columns[0] == "Gage height, feet [94479_00065]"


def test_water_data_api_csv_columns(sic, tmp_path):
    """The CSV GRIME AI writes from the USGS Water Data API: named columns and '_cd' qualifiers, UTC."""
    header = "agency_cd,site_no,datetime,tz_cd,Gage height [00065],Gage height [00065]_cd\n"
    df = sic._read_sensor_file(write_csv(tmp_path / "s.csv", [["USGS", 1, "2026-07-01 12:00:00", "UTC", 3.1, "P"]],
                                         header))
    assert sic._param_columns == ["Gage height [00065]"]
    assert df["utc"].iloc[0] == utc(12)


def test_parse_rdb_descriptions_skips_header_line(tmp_path):
    path = tmp_path / "s.txt"
    path.write_text("#   TS_ID   Parameter  Description\n#   12345  00010  Temperature, water\nagency_cd\n")
    assert SensorImageCorrelator._parse_rdb_parameter_descriptions(str(path)) == {"12345_00010": "Temperature, water"}
    assert SensorImageCorrelator._parse_rdb_parameter_descriptions(str(tmp_path / "gone.txt")) == {}


# ----------------------------------------------------------------------------------------------------------------------
# Interval, nearest time, gaps
# ----------------------------------------------------------------------------------------------------------------------
def test_detect_interval_is_median_spacing():
    times = pd.Series(pd.to_datetime([utc(12), utc(12, 15), utc(12, 30), utc(13, 30)]))
    assert SensorImageCorrelator._detect_interval(times) == timedelta(minutes=15)


def test_detect_interval_ignores_repeated_times():
    times = pd.Series(pd.to_datetime([utc(12), utc(12), utc(12, 15), utc(12, 15), utc(12, 30), utc(12, 30)]))
    assert SensorImageCorrelator._detect_interval(times) == timedelta(minutes=15)


@pytest.mark.parametrize("times", [[], [utc(12)], [utc(12), utc(12)]])
def test_detect_interval_needs_two_distinct_times(times):
    assert SensorImageCorrelator._detect_interval(pd.Series(pd.to_datetime(times, utc=True))) is None


def test_nearest_returns_signed_offset():
    times = pd.Series(pd.to_datetime([utc(12), utc(12, 15)]))
    idx, offset = SensorImageCorrelator._nearest(utc(12, 10), times)
    assert idx == 1 and offset == timedelta(minutes=5)
    assert SensorImageCorrelator._nearest(utc(12), pd.Series(dtype="object")) == (None, None)


def test_find_gaps_reports_missing_samples(sic):
    sensors = pd.DataFrame({"utc": pd.to_datetime([utc(12), utc(12, 15), utc(13, 15), utc(13, 30)])})
    gaps = sic._find_gaps(pd.DataFrame(columns=["utc"]), sensors, None, timedelta(minutes=15))
    assert gaps.to_dict("records") == [{"Stream": "Sensor data", "Gap Start (UTC)": "2026-07-01 12:15:00",
                                        "Gap End (UTC)": "2026-07-01 13:15:00", "Duration (min)": 60.0,
                                        "Est. Missing Samples": 3}]


# ----------------------------------------------------------------------------------------------------------------------
# Matching and the report
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(tmp_path):
    """Images every 15 minutes from 12:00 to 13:00 UTC, except 12:45. Sensors (CDT) every 15 minutes
    from 12:00 to 12:30 UTC: 12:00 has both values, 12:15 only gage height, 12:30 neither."""
    images = tmp_path / "images"
    make_images(images, [utc(12), utc(12, 15), utc(12, 30), utc(13)])
    sensor = write_csv(tmp_path / "s.csv", [
        ["USGS", 1, "2026-07-01 07:00", "CDT", 3.1, "P", 1200, "P"],
        ["USGS", 1, "2026-07-01 07:15", "CDT", 3.2, "P", "", ""],
        ["USGS", 1, "2026-07-01 07:30", "CDT", "", "", "", ""],
    ])
    return images, sensor


def test_correlate_report(sic, scene, tmp_path):
    images, sensor = scene
    calls = []
    csv_path, xlsx_path = sic.correlate(str(images), sensor, output_folder=str(tmp_path / "out"),
                                        progress=lambda d, t, label: calls.append(label))
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["Status"] for r in rows] == ["Matched", "Matched (partial)", "Matched (no values)", "No sensor data"]
    assert rows[0]["94479_00065"] == "3.1" and rows[0]["Offset (s)"] == "0.0"
    assert rows[3]["Nearest Sensor (UTC)"] == "2026-07-01 12:30:00" and rows[3]["Offset (s)"] == "-1800.0"
    assert calls[0] == "Scanning images..." and calls[-1] == "Done"

    wb = load_workbook(xlsx_path)
    assert wb.sheetnames == ["Image Correlation", "Sensor Coverage", "Gaps", "Summary"]
    summary = {r[0].value: r[1].value for r in wb["Summary"].iter_rows(min_row=2)}
    assert summary["images_found"] == 4
    assert summary["images_matched"] == 3
    assert summary["images_matched_all_params"] == 1
    assert summary["images_without_sensor_data"] == 1
    assert summary["sensor_readings_matched"] == 3
    assert summary["match_tolerance_min"] == 7.5
    assert summary["values_present [94480_00060]"] == 1
    gaps = [[c.value for c in r] for r in wb["Gaps"].iter_rows(min_row=2)]
    assert gaps == [["Images", "2026-07-01 12:30:00", "2026-07-01 13:00:00", 30.0, 1]]


def test_correlate_highlights_rows_by_status(sic, scene, tmp_path):
    images, sensor = scene
    _, xlsx_path = sic.correlate(str(images), sensor)
    ws = load_workbook(xlsx_path)["Image Correlation"]
    fills = [ws.cell(r, 1).fill.start_color.rgb[-6:] for r in range(2, 6)]
    assert fills == ["000000", "FFF2CC", "FFF2CC", "F8CBAD"]


def test_correlate_explicit_tolerance(sic, scene):
    images, sensor = scene
    csv_path, _ = sic.correlate(str(images), sensor, tolerance_minutes=31)
    assert pd.read_csv(csv_path)["Status"].iloc[3] == "Matched (no values)"


def test_correlate_progress_errors_are_ignored(sic, scene):
    images, sensor = scene

    def broken(*_):
        raise RuntimeError("GUI closed")

    assert sic.correlate(str(images), sensor, progress=broken)


def test_correlate_with_nothing_raises(sic, tmp_path):
    (tmp_path / "images").mkdir()
    with pytest.raises(ValueError, match="nothing to correlate"):
        sic.correlate(str(tmp_path / "images"), write_csv(tmp_path / "s.csv", []))


def test_correlate_with_sensor_header_only(sic, tmp_path):
    make_images(tmp_path, [utc(12), utc(12, 15)])
    csv_path, _ = sic.correlate(str(tmp_path), write_csv(tmp_path / "s.csv", []))
    assert list(pd.read_csv(csv_path)["Status"]) == ["No sensor data"] * 2


def test_correlate_with_duplicate_images_in_subfolders(sic, tmp_path):
    """The same images copied into two subfolders give repeated timestamps."""
    for sub in ("a", "b"):
        make_images(tmp_path / sub, [utc(12, m) for m in (0, 15, 30, 45)])
    sensor = write_csv(tmp_path / "s.csv", [["USGS", 1, f"2026-07-01 12:{m:02d}", "UTC", 1, "P", 2, "P"]
                                            for m in (0, 15, 30, 45)])
    csv_path, xlsx_path = sic.correlate(str(tmp_path), sensor, recursive=True)
    assert list(pd.read_csv(csv_path)["Status"]) == ["Matched"] * 8
    assert load_workbook(xlsx_path)["Gaps"].max_row == 1


# ----------------------------------------------------------------------------------------------------------------------
# Sensor values for a list of images (feature export)
# ----------------------------------------------------------------------------------------------------------------------
def test_sensor_values_for_images_keeps_order(sic, scene, tmp_path):
    images, sensor = scene
    paths = [str(images / image_name(utc(13))), "no_time.jpg", str(images / image_name(utc(12)))]
    df = sic.sensor_values_for_images(paths, sensor)
    assert list(df["Sensor Match"]) == ["No sensor data", "No timestamp", "Matched"]
    assert list(df.columns) == ["Sensor Time (UTC)", "Sensor Offset (s)", "Sensor Match",
                                "94479_00065", "94480_00060"]
    assert df.loc[2, "94480_00060"] == "1200" and df.loc[2, "Sensor Offset (s)"] == 0.0


def test_sensor_values_for_images_partial_and_empty(sic, scene):
    images, sensor = scene
    df = sic.sensor_values_for_images([image_name(utc(12, 15)), image_name(utc(12, 30))], sensor)
    assert list(df["Sensor Match"]) == ["Matched (partial)", "Matched (no values)"]

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""EXIF date and time reading (exifData.EXIFData) on small generated JPEG and PNG files."""
import datetime as dt

import piexif
import pytest
from PIL import Image

from GRIME_AI.exifData import EXIFData


def make_jpeg(path, date_time_original=None):
    exif = {"0th": {piexif.ImageIFD.Make: b"TestCam"}, "Exif": {}}
    if date_time_original:
        exif["Exif"][piexif.ExifIFD.DateTimeOriginal] = date_time_original.encode()
    Image.new("RGB", (16, 16), "gray").save(path, exif=piexif.dump(exif))
    return path


def test_extract_datetime_from_exif(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    assert EXIFData().extractEXIFDataDateTime(str(path)) == (dt.date(2024, 5, 10), dt.time(15, 15, 42))


def test_extract_datetime_jpeg_without_date_defaults_to_epoch(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg")
    assert EXIFData().extractEXIFDataDateTime(str(path)) == (dt.date(1970, 1, 1), dt.time(0, 0, 0))


def test_extract_datetime_png_defaults_to_epoch(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (16, 16)).save(path)
    assert EXIFData().extractEXIFDataDateTime(str(path)) == (dt.date(1970, 1, 1), dt.time(0, 0, 0))


def test_get_original_datetime(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg", "2023:04:06 00:02:51")
    assert EXIFData().get_original_datetime(str(path)) == "2023:04:06 00:02:51"


def test_get_original_datetime_missing_raises(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg")
    with pytest.raises(KeyError):
        EXIFData().get_original_datetime(str(path))


def test_extract_exif_data_collects_tags(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    exif = EXIFData(str(path))
    tags = exif.extractEXIFData()
    assert "Image Make" in tags
    assert exif.getHeader()[0] == "Filename"
    assert exif.getEXIF()[0] == "a.jpg"
    assert "EXIF DateTimeOriginal" in exif.getHeader()


def test_pil_get_exif_decodes_tag_names(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    with open(path, "rb") as f:
        tags = EXIFData().PIL_get_exif(f)
    assert tags["Make"] == "TestCam"

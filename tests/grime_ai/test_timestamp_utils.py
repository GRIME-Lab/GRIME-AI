"""Date and time extraction from image filenames (TimeStamp_Utils).

Filenames are the examples documented in TimeStamp_Utils.py. Tests marked xfail(strict=True)
document known bugs; each one starts passing, and is reported as XPASS, when its bug is fixed.
"""
import datetime as dt
import warnings
from pathlib import Path

import pytest

import GRIME_AI.TimeStamp_Utils as tsu
from GRIME_AI.TimeStamp_Utils import (
    FROM_CAMERA_PATTERN, FROM_EXIF, FROM_FILENAME, TimeStamp_Utils, match_camera_pattern,
)

PBT = "MicksSlide_20220610_Forsberg_814.jpg"
NEON = "NEON.D03.BARC.DP1.20002_2022_06_01_073006.jpg"
USGS_T = "NE_Platte_River_near_Grand_Island___2023-04-06T00-02-51Z.jpg"
USGS_1 = "VA_Pinewood_Virginia_Beach___2022-06-04_11-00-01-8586-05-00_overlay.jpg"
USGS_2 = "NE_Platte_River_near_Grand_Island___2023-04-0600-02-51Z.jpg"
# Real USGS HIVIS filenames (Missouri River at Hermann, EDI Portal training set).
USGS_REAL = [
    ("MO_Missouri_River_at_Hermann___2022-11-14T20-00-30Z.jpg", dt.date(2022, 11, 14), dt.time(20, 0, 30)),
    ("MO_Missouri_River_at_Hermann___2022-11-22T20-02-56Z.jpg", dt.date(2022, 11, 22), dt.time(20, 2, 56)),
    ("MO_Missouri_River_at_Hermann___2022-12-27T17-06-05Z.jpg", dt.date(2022, 12, 27), dt.time(17, 6, 5)),
    ("MO_Missouri_River_at_Hermann___2023-01-01T19-00-25Z.jpg", dt.date(2023, 1, 1), dt.time(19, 0, 25)),
    ("MO_Missouri_River_at_Hermann___2023-07-03T00-01-48Z.jpg", dt.date(2023, 7, 3), dt.time(0, 1, 48)),
]
# Real PhenoCam filenames (sevmveblack plots, 2025-04-15 noon set).
PHENOCAM_REAL = [
    ("sevmveblack29ambinc_2025_04_15_125153.jpg", dt.date(2025, 4, 15), dt.time(12, 51, 53)),
    ("sevmveblack14redinc_2025_04_15_121113.jpg", dt.date(2025, 4, 15), dt.time(12, 11, 13)),
    ("sevmveblack19ambamb_2025_04_15_123033.jpg", dt.date(2025, 4, 15), dt.time(12, 30, 33)),
]
RASPI = "20210615-123456.jpg"
RECONYX = "20210615_123456.jpg"
GAUGECAM = "20240510_1515_GC_KOLA.jpg"


# ----------------------------------------------------------------------------------------------------------------------
# match_camera_pattern
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, expected", [
    (RASPI, dt.datetime(2021, 6, 15, 12, 34, 56)),
    (RECONYX, dt.datetime(2021, 6, 15, 12, 34, 56)),
    (GAUGECAM, dt.datetime(2024, 5, 10, 15, 15, 0)),
])
def test_camera_pattern_matches(name, expected):
    assert match_camera_pattern(name) == expected


def test_camera_pattern_uses_basename_only():
    # The folder name looks like a Reconyx stamp; the file name does not.
    assert match_camera_pattern(str(Path("20210615_123456") / "plain.jpg")) is None


def test_camera_pattern_invalid_date_returns_none():
    assert match_camera_pattern("20211345_123456.jpg") is None


@pytest.mark.parametrize("name", [PBT, NEON, USGS_T, "no_date_here.jpg"])
def test_camera_pattern_no_match(name):
    assert match_camera_pattern(name) is None


# ----------------------------------------------------------------------------------------------------------------------
# extractDateFromFilename
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, date, time", [
    (PBT, dt.date(2022, 6, 10), dt.time(0, 0, 0)),
    (USGS_T, dt.date(2023, 4, 6), dt.time(0, 2, 51)),
    (RASPI, dt.date(2021, 6, 15), dt.time(12, 34, 56)),
    (RECONYX, dt.date(2021, 6, 15), dt.time(12, 34, 56)),
    (GAUGECAM, dt.date(2024, 5, 10), dt.time(15, 15, 0)),
])
def test_extract_date_from_filename(name, date, time):
    assert TimeStamp_Utils().extractDateFromFilename(name) == (date, time)


@pytest.mark.parametrize("name, date, time", USGS_REAL)
def test_extract_date_from_real_usgs_filenames(name, date, time):
    assert TimeStamp_Utils().extractDateFromFilename(name) == (date, time)


def test_extract_date_real_usgs_with_folder():
    path = str(Path("E:/00000 - Hydrology Images/Train_MissHermann_CT") / USGS_REAL[0][0])
    assert TimeStamp_Utils().extractDateFromFilename(path) == USGS_REAL[0][1:]


@pytest.mark.parametrize("name, date, time", USGS_REAL)
def test_extract_date_time_real_usgs_filenames(name, date, time):
    t = TimeStamp_Utils()
    t.detectDateTime(name)
    assert t.dateTimeSource == FROM_FILENAME
    assert t.extractDateTime(name) == (date.isoformat(), time.strftime("%H:%M:%S"))


def test_real_usgs_filenames_do_not_match_camera_patterns():
    assert all(match_camera_pattern(name) is None for name, _, _ in USGS_REAL)


@pytest.mark.parametrize("name, date, time", PHENOCAM_REAL)
def test_extract_date_real_phenocam_date(name, date, time):
    assert TimeStamp_Utils().extractDateFromFilename(name)[0] == date


@pytest.mark.xfail(strict=True, reason="Bug: same as NEON. The time token is split on '_', "
                                       "so PhenoCam times fall back to 00:00:00.")
@pytest.mark.parametrize("name, date, time", PHENOCAM_REAL)
def test_extract_date_real_phenocam_keeps_time(name, date, time):
    assert TimeStamp_Utils().extractDateFromFilename(name) == (date, time)


@pytest.mark.parametrize("name, date, time", PHENOCAM_REAL)
def test_extract_date_time_real_phenocam_time(name, date, time):
    t = TimeStamp_Utils()
    t.detectDateTime(name)
    assert t.dateTimeSource == FROM_FILENAME
    assert t.extractDateTime(name)[1] == time.strftime("%H:%M:%S")


@pytest.mark.xfail(strict=True, reason="Bug: same as NEON. The date is returned as '2025_04_15' "
                                       "instead of ISO '2025-04-15'.")
@pytest.mark.parametrize("name, date, time", PHENOCAM_REAL)
def test_extract_date_time_real_phenocam_iso_date(name, date, time):
    t = TimeStamp_Utils()
    t.detectDateTime(name)
    assert t.extractDateTime(name)[0] == date.isoformat()


def test_extract_date_no_date_defaults_to_epoch():
    assert TimeStamp_Utils().extractDateFromFilename("no_date_here.jpg") == (dt.date(1970, 1, 1), dt.time(0, 0, 0))


def test_extract_date_out_of_range_month_defaults_to_epoch():
    assert TimeStamp_Utils().extractDateFromFilename("site_20221399_x.jpg")[0] == dt.date(1970, 1, 1)


@pytest.mark.xfail(strict=True, reason="Bug: NEON time is lost. arrTime is '073006' and is split on '_', "
                                       "so the time falls back to 00:00:00.")
def test_extract_date_neon_keeps_time():
    assert TimeStamp_Utils().extractDateFromFilename(NEON) == (dt.date(2022, 6, 1), dt.time(7, 30, 6))


@pytest.mark.xfail(strict=True, reason="Bug: USGS format #1 (documented in the code) has no 'T' before the time, "
                                       "so parsing fails and returns 1970-01-01.")
def test_extract_date_usgs_format_1():
    assert TimeStamp_Utils().extractDateFromFilename(USGS_1) == (dt.date(2022, 6, 4), dt.time(11, 0, 1))


@pytest.mark.xfail(strict=True, reason="Bug: USGS format #2 (documented in the code) has no 'T' before the time, "
                                       "so parsing fails and returns 1970-01-01.")
def test_extract_date_usgs_format_2():
    assert TimeStamp_Utils().extractDateFromFilename(USGS_2) == (dt.date(2023, 4, 6), dt.time(0, 2, 51))


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="Bug: the range check allows day 30 in February, so dt.date() raises ValueError.")
def test_extract_date_impossible_day_defaults_to_epoch():
    assert TimeStamp_Utils().extractDateFromFilename("site_20230230_x.jpg")[0] == dt.date(1970, 1, 1)


# ----------------------------------------------------------------------------------------------------------------------
# detectDateTime / extractDateTime
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, source", [
    (USGS_T, FROM_FILENAME),
    (NEON, FROM_FILENAME),
    (RECONYX, FROM_CAMERA_PATTERN),
    (GAUGECAM, FROM_CAMERA_PATTERN),
    ("no_date_here.jpg", FROM_EXIF),
])
def test_detect_date_time_source(name, source):
    t = TimeStamp_Utils()
    t.detectDateTime(name)
    assert t.dateTimeSource == source


@pytest.mark.parametrize("name, expected", [
    (USGS_T, ("2023-04-06", "00:02:51")),
    (RECONYX, ("2021-06-15", "12:34:56")),
    (GAUGECAM, ("2024-05-10", "15:15:00")),
])
def test_extract_date_time(name, expected):
    t = TimeStamp_Utils()
    t.detectDateTime(name)
    assert t.extractDateTime(name) == expected


@pytest.mark.xfail(strict=True, reason="Bug: for NEON filenames the date is returned as '2022_06_01' "
                                       "instead of ISO '2022-06-01' like the other sources.")
def test_extract_date_time_neon_iso_date():
    t = TimeStamp_Utils()
    t.detectDateTime(NEON)
    assert t.extractDateTime(NEON) == ("2022-06-01", "07:30:06")


def test_extract_date_time_falls_back_to_exif(monkeypatch):
    calls = []

    class FakeEXIF:
        def extractEXIFDataDateTime(self, filename):
            calls.append(filename)
            return dt.date(2020, 1, 2), dt.time(3, 4, 5)

    monkeypatch.setattr(tsu, "EXIFData", FakeEXIF)
    t = TimeStamp_Utils()
    t.detectDateTime("no_date_here.jpg")
    assert t.extractDateTime("no_date_here.jpg") == (dt.date(2020, 1, 2), dt.time(3, 4, 5))
    assert calls == ["no_date_here.jpg"]


# ----------------------------------------------------------------------------------------------------------------------
# convert_to_iso_time
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    ("073006", "07:30:06"),
    ("07_30_06", "07:30:06"),
    ("07-30-06", "07:30:06"),
])
def test_convert_to_iso_time(raw, expected):
    assert TimeStamp_Utils().convert_to_iso_time(raw) == expected


def test_convert_to_iso_time_invalid_returns_message():
    assert TimeStamp_Utils().convert_to_iso_time("996060").startswith("Invalid time format")


# ----------------------------------------------------------------------------------------------------------------------
# Source hygiene
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="Regex strings on lines 185-212 lack the r prefix (invalid escape '\\d').")
def test_source_has_no_invalid_escapes():
    source = Path(tsu.__file__).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compile(source, tsu.__file__, "exec")

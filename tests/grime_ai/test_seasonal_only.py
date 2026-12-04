#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/seasonal_only.py: keeping only images from selected seasons, using real USGS filenames
(Missouri River at Hermann)."""
import os

import pytest

from GRIME_AI.ml_core.seasonal_only import filter_season_only, filter_seasons_only, is_selected_season

SITE = "MO_Missouri_River_at_Hermann___"
NOV = SITE + "2022-11-14T20-00-30Z.jpg"      # Fall either way
DEC_01 = SITE + "2022-12-01T17-00-12Z.jpg"   # Winter (meteorological), Fall (astronomical)
JAN = SITE + "2023-01-01T19-00-25Z.jpg"      # Winter
APR = SITE + "2023-04-03T13-01-34Z.jpg"      # Spring
JUL = SITE + "2023-07-02T14-00-32Z.jpg"      # Summer
BAD = "sevmveblack29ambinc_2025_04_15_125153.jpg"  # not a USGS name


@pytest.mark.parametrize("name, season, season_type, expected", [
    (NOV, "Fall", "Meteorological", True),
    (DEC_01, "Winter", "Meteorological", True),
    (DEC_01, "Fall", "Astronomical", True),
    (DEC_01, "Winter", "Astronomical", False),
    (JUL, "Summer", "Meteorological", True),
    (JUL, "Winter", "Meteorological", False),
    (BAD, "Spring", "Meteorological", False),
])
def test_is_selected_season(name, season, season_type, expected):
    assert is_selected_season(name, season, season_type) is expected


def test_full_paths_are_accepted():
    assert is_selected_season(os.path.join("E:", "images", JAN), "Winter", "Meteorological")


def test_filter_seasons_only_partitions():
    paths = [NOV, DEC_01, JAN, APR, JUL, BAD]
    kept, excluded = filter_seasons_only(paths, ["Winter", "Spring"], "Meteorological")
    assert kept == [DEC_01, JAN, APR]
    assert excluded == [NOV, JUL, BAD]


def test_filter_season_only_single_season():
    kept, excluded = filter_season_only([NOV, JAN, JUL], "Summer", "Meteorological")
    assert (kept, excluded) == ([JUL], [NOV, JAN])


def test_unparseable_names_are_excluded():
    assert filter_seasons_only([BAD], ["Winter", "Spring", "Summer", "Fall"], "Meteorological") == ([], [BAD])

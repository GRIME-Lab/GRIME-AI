#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugin_lib/export.py
#
# Names and values for the files plugins write.

import re

EXCEL_SHEET_NAME_CHARS = 31           # Excel's own limit on sheet-name length


def slug(text):
    """Lower-case file-name part: runs of anything but a-z and 0-9 become one underscore."""
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def snake(name):
    """camelCase -> snake_case (tenMeterTemperature -> ten_meter_temperature)."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def sheet_name(text):
    """Excel sheet names: max 31 characters, none of []:*?/\\"""
    return re.sub(r"[\[\]:*?/\\]", "-", str(text))[:EXCEL_SHEET_NAME_CHARS]


def wall_clock(series):
    """Time-zone-aware timestamps (one zone or several) -> naive wall-clock datetimes (Excel cannot store zones)."""
    import pandas as pd
    return pd.to_datetime(series.apply(lambda x: x.tz_localize(None) if getattr(x, "tzinfo", None) else x))

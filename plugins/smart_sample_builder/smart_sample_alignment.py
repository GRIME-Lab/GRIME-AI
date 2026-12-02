#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_alignment.py
#
# Smart Sample Builder: match each image to each sensor series.
#
# Instantaneous series, three methods (user selectable):
#   Nearest reading   the reading closest in time to the image, if within the tolerance
#   Interpolation     linear between the readings either side of the image, if both are
#                     within the tolerance
#   Window average    mean of the readings in a window centred on the image
# Daily series: the value for the image's local date.
# Outside the tolerance the value is left missing and flagged, never filled.
#
# Ground truth (architecture document, "Ground truth policy"): only actual sensor
# measurements that are approved. So an aligned value is ground truth only when it is one
# reading, taken as it was measured (Nearest reading), from an instantaneous series of a
# measured parameter, with an approved status. Interpolated and averaged values, daily means
# and parameters USGS computes from other measurements (discharge from stage) are derived.

import numpy as np
import pandas as pd

from smart_sample_common import DERIVED, GROUND_TRUTH

METHOD_NEAREST = "Nearest reading"
METHOD_INTERPOLATE = "Interpolation"
METHOD_WINDOW = "Window average"
METHODS = [METHOD_NEAREST, METHOD_INTERPOLATE, METHOD_WINDOW]

FLAG_NONE = ""
FLAG_OUTSIDE = "No reading within tolerance"
FLAG_NO_DAY = "No daily value for this date"
FLAG_PROVISIONAL = "Provisional"


def label_ground_truth(series_details, approval, method, settings, is_daily):
    """(label, reason) for one aligned value."""
    approved = set(settings["ground_truth_approval_values"])
    code = series_details.get("parameter_code", "")
    if is_daily:
        return DERIVED, "Daily value computed by the agency"
    if code in set(settings["computed_parameter_codes"]):
        return DERIVED, "Parameter computed by the agency from other measurements"
    if method != METHOD_NEAREST:
        return DERIVED, f"{method} computes a value"
    if approval not in approved:
        return DERIVED, f"Reading not approved ({approval or 'no status'})"
    return GROUND_TRUTH, "Approved sensor measurement"


def _epoch_seconds(times):
    """Seconds since 1970 for a series of UTC times, whatever the time resolution pandas stores."""
    t = pd.to_datetime(pd.Series(times).reset_index(drop=True), utc=True)
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).to_numpy(dtype=float)


def align_instantaneous(image_times, readings, method, tolerance_s, window_s):
    """
    For each image time (UTC, pandas Timestamps), returns a DataFrame with:
        value, reading_time_utc, offset_s, approval_status, readings_used, flag
    readings: DataFrame with time_utc, value, approval_status, qualifier.
    """
    n = len(image_times)
    out = pd.DataFrame({"value": np.full(n, np.nan), "reading_time_utc": pd.NaT,
                        "offset_s": np.full(n, np.nan), "approval_status": "", "qualifier": "",
                        "readings_used": 0, "flag": FLAG_OUTSIDE})
    out["reading_time_utc"] = pd.Series([pd.NaT] * n, dtype="datetime64[ns, UTC]")
    r = readings.dropna(subset=["value"])
    if r.empty or n == 0 or tolerance_s is None:
        return out
    rt = _epoch_seconds(r["time_utc"])
    rv = r["value"].to_numpy(dtype=float)
    ra = r["approval_status"].astype(str).to_numpy()
    rq = r["qualifier"].astype(str).to_numpy() if "qualifier" in r.columns else np.array([""] * len(r))
    it = _epoch_seconds(pd.Series(list(image_times)))

    if method == METHOD_WINDOW:
        half = float(window_s) / 2.0
        lo = np.searchsorted(rt, it - half, side="left")
        hi = np.searchsorted(rt, it + half, side="right")
        for i in range(n):
            if hi[i] > lo[i]:
                sel = slice(lo[i], hi[i])
                out.at[i, "value"] = float(np.mean(rv[sel]))
                statuses = sorted(set(ra[sel]))
                out.at[i, "approval_status"] = statuses[0] if len(statuses) == 1 else "; ".join(statuses)
                out.at[i, "qualifier"] = "; ".join(sorted({q for q in rq[sel] if q}))
                out.at[i, "readings_used"] = int(hi[i] - lo[i])
                out.at[i, "flag"] = FLAG_NONE
        return out

    right = np.searchsorted(rt, it, side="left")          # first reading at or after the image
    for i in range(n):
        j_after = right[i] if right[i] < len(rt) else None
        j_before = right[i] - 1 if right[i] > 0 else None
        if method == METHOD_NEAREST:
            options = [j for j in (j_before, j_after) if j is not None]
            if not options:
                continue
            j = min(options, key=lambda k: abs(rt[k] - it[i]))
            dt = rt[j] - it[i]
            if abs(dt) <= tolerance_s:
                out.at[i, "value"] = rv[j]
                out.at[i, "reading_time_utc"] = pd.Timestamp(rt[j], unit="s", tz="UTC")
                out.at[i, "offset_s"] = float(dt)
                out.at[i, "approval_status"] = ra[j]
                out.at[i, "qualifier"] = rq[j]
                out.at[i, "readings_used"] = 1
                out.at[i, "flag"] = FLAG_NONE
        else:   # interpolation
            if j_after is not None and rt[j_after] == it[i]:
                j_before = j_after
            if j_before is None or j_after is None:
                continue
            if it[i] - rt[j_before] > tolerance_s or rt[j_after] - it[i] > tolerance_s:
                continue
            if j_before == j_after:
                value = rv[j_after]
            else:
                w = (it[i] - rt[j_before]) / (rt[j_after] - rt[j_before])
                value = rv[j_before] + w * (rv[j_after] - rv[j_before])
            statuses = sorted({ra[j_before], ra[j_after]})
            out.at[i, "value"] = float(value)
            out.at[i, "offset_s"] = float(max(it[i] - rt[j_before], rt[j_after] - it[i]))
            out.at[i, "approval_status"] = statuses[0] if len(statuses) == 1 else "; ".join(statuses)
            out.at[i, "qualifier"] = "; ".join(sorted({q for q in (rq[j_before], rq[j_after]) if q}))
            out.at[i, "readings_used"] = 1 if j_before == j_after else 2
            out.at[i, "flag"] = FLAG_NONE
    return out


def align_daily(image_local_dates, readings):
    """For each image's local date, the daily value. readings: DataFrame with date, value, approval_status."""
    by_date = {d: row for d, row in zip(readings["date"], readings.itertuples(index=False))}
    rows = []
    for d in image_local_dates:
        row = by_date.get(d)
        if row is None or pd.isna(row.value):
            rows.append({"value": np.nan, "reading_date": None, "approval_status": "", "qualifier": "",
                         "readings_used": 0, "flag": FLAG_NO_DAY})
        else:
            rows.append({"value": float(row.value), "reading_date": d, "approval_status": row.approval_status,
                         "qualifier": getattr(row, "qualifier", ""), "readings_used": 1, "flag": FLAG_NONE})
    return pd.DataFrame(rows)

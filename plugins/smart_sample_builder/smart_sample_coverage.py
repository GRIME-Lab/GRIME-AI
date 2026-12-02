#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_coverage.py
#
# Smart Sample Builder: coverage, gaps and suggestions.
#
# Coverage rules (architecture document, "Coverage, gap analysis and alignment"):
#   1. Coverage per stream, per day: images in the day / images expected in the day, and
#      sensor readings in the day / readings expected at the series' reporting interval.
#      A daily series covers a day when it has that day's value.
#   2. Suggested window: the longest run of days in which every selected stream meets the
#      coverage threshold (a user setting). The most recent run wins a tie.
#   3. Suggested tolerance: a fraction (a user setting) of each instantaneous series'
#      reporting interval. A daily series is matched by the image's local date.
#   4. Report: gaps and suggestions, each with its reason.
#   5-6. The user accepts or overrides each suggestion; the choice and the suggestion are both
#      recorded (smart_sample_core.py).
#
# Days are local days at the site (the first camera's time zone), so a day's images are the
# images taken that local day.
# A stream's reporting interval is the median spacing of its own times.
# A gap is a break between consecutive readings longer than USGS's data_gap_interval for the
# series, or, when USGS gives none, longer than gap_factor x the reporting interval.

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone

import numpy as np

from smart_sample_common import SECONDS_PER_DAY, days_between, local_day, seconds_text, utc_text

STREAM_IMAGES = "images"
STREAM_INSTANTANEOUS = "instantaneous"
STREAM_DAILY = "daily"


@dataclass
class Stream:
    """One data stream to check: a camera's images or a sensor series' readings."""
    key: str                      # Candidate.key
    label: str
    kind: str                     # STREAM_IMAGES, STREAM_INSTANTANEOUS or STREAM_DAILY
    times: list = field(default_factory=list)       # UTC datetimes (images, instantaneous)
    dates: set = field(default_factory=set)          # local dates (daily)
    usgs_gap_s: float = None      # USGS data_gap_interval, seconds


@dataclass
class StreamCoverage:
    stream: Stream
    interval_s: float = None      # median spacing of its times
    expected_per_day: float = None
    fraction: dict = field(default_factory=dict)    # date -> 0..1
    gaps: list = field(default_factory=list)         # [(start UTC, end UTC, seconds)]
    gap_rule_s: float = None
    gap_rule_reason: str = ""
    first: object = None
    last: object = None

    def met(self, day, threshold):
        return self.fraction.get(day, 0.0) >= threshold

    def days_met(self, days, threshold):
        return sum(1 for d in days if self.met(d, threshold))


@dataclass
class CoverageResult:
    days: list
    streams: list                 # [StreamCoverage]
    threshold: float
    zone_name: str
    window: tuple = None          # (first date, last date) suggested, or None
    empty: list = field(default_factory=list)       # streams with no readings in the analysis period
    window_reason: str = ""
    suggestions: list = field(default_factory=list)


# ======================================================================================================================
def median_interval_s(times):
    if len(times) < 2:
        return None
    ts = np.array(sorted(t.timestamp() for t in times))
    diffs = np.diff(ts)
    diffs = diffs[diffs > 0]
    return float(np.median(diffs)) if diffs.size else None


def daily_window_seconds(window):
    """Seconds per day inside the local daily image window (start, end), or a whole day."""
    if not window:
        return SECONDS_PER_DAY
    start, end = window
    s = start.hour * 3600 + start.minute * 60 + start.second
    e = end.hour * 3600 + end.minute * 60 + end.second
    return (e - s) if e > s else (SECONDS_PER_DAY - s + e)


def in_daily_window(t_local, window):
    if not window:
        return True
    start, end = window
    now = t_local.time()
    return start <= now <= end if start <= end else (now >= start or now <= end)


def analyze(streams, first_day, last_day, zone, zone_name, settings, image_window=None):
    """Coverage of every stream over first_day..last_day (local dates) and the suggestions."""
    threshold = float(settings["coverage_threshold_percent"]) / 100.0
    days = days_between(first_day, last_day)
    results = []
    for st in streams:
        cov = StreamCoverage(stream=st)
        if st.kind == STREAM_DAILY:
            cov.fraction = {d: 1.0 for d in st.dates if first_day <= d <= last_day}
            cov.first = min(st.dates) if st.dates else None
            cov.last = max(st.dates) if st.dates else None
            cov.gaps = _date_gaps(st.dates, first_day, last_day)
            cov.gap_rule_reason = "a missing daily value"
        else:
            times = st.times
            if st.kind == STREAM_IMAGES and image_window:
                times = [t for t in times if in_daily_window(t.astimezone(zone), image_window)]
            cov.interval_s = median_interval_s(times)
            cov.first = min(times) if times else None
            cov.last = max(times) if times else None
            span = daily_window_seconds(image_window) if st.kind == STREAM_IMAGES else SECONDS_PER_DAY
            if cov.interval_s:
                cov.expected_per_day = max(1.0, span / cov.interval_s)
                counts = {}
                for t in times:
                    d = local_day(t, zone)
                    counts[d] = counts.get(d, 0) + 1
                cov.fraction = {d: min(1.0, n / cov.expected_per_day) for d, n in counts.items()
                                if first_day <= d <= last_day}
            if st.kind == STREAM_INSTANTANEOUS:
                if st.usgs_gap_s:
                    cov.gap_rule_s = st.usgs_gap_s
                    cov.gap_rule_reason = f"USGS gap interval for this series ({seconds_text(st.usgs_gap_s)})"
                elif cov.interval_s:
                    cov.gap_rule_s = float(settings["gap_factor"]) * cov.interval_s
                    cov.gap_rule_reason = (f"{float(settings['gap_factor']):g} x the reporting interval "
                                           f"({seconds_text(cov.interval_s)})")
                if cov.gap_rule_s:
                    cov.gaps = _time_gaps(times, cov.gap_rule_s)
            else:
                cov.gap_rule_reason = f"days below {threshold * 100:g}% of the expected images"
                cov.gaps = _low_day_runs(cov, days, threshold, zone)
        results.append(cov)

    out = CoverageResult(days=days, streams=results, threshold=threshold, zone_name=zone_name)
    out.empty = [c for c in results if c.stream.kind != STREAM_IMAGES and not any(v > 0 for v in c.fraction.values())]
    _suggest_leave_out(out)
    _suggest_window(out)
    _suggest_tolerances(out, settings)
    return out


def _suggest_leave_out(out):
    """A stream with no readings in the analysis period can never meet the threshold; suggest leaving it out."""
    for c in out.empty:
        out.suggestions.append({
            "id": f"include|{c.stream.key}",
            "item": f"Include: {c.stream.label}",
            "suggested": False,
            "suggested_text": "Leave out",
            "reason": "No readings in the analysis period, so no day can meet the threshold. Left out of the "
                      "time window suggestion.",
        })


# ======================================================================================================================
def _time_gaps(times, rule_s):
    ts = sorted(times)
    gaps = []
    for a, b in zip(ts, ts[1:]):
        dt = (b - a).total_seconds()
        if dt > rule_s:
            gaps.append((a, b, dt))
    return gaps


def _date_gaps(dates, first_day, last_day):
    gaps, run = [], None
    for d in days_between(first_day, last_day):
        if d not in dates:
            run = (run[0], d) if run else (d, d)
        elif run:
            gaps.append(_day_run_gap(run))
            run = None
    if run:
        gaps.append(_day_run_gap(run))
    return gaps


def _day_run_gap(run):
    start = datetime.combine(run[0], time(0, 0), tzinfo=timezone.utc)
    end = datetime.combine(run[1] + timedelta(days=1), time(0, 0), tzinfo=timezone.utc)
    return start, end, (end - start).total_seconds()


def _low_day_runs(cov, days, threshold, zone):
    gaps, run = [], None
    for d in days:
        if not cov.met(d, threshold):
            run = (run[0], d) if run else (d, d)
        elif run:
            gaps.append(_day_run_gap(run))
            run = None
    if run:
        gaps.append(_day_run_gap(run))
    return gaps


def _suggest_window(out):
    best, run = None, None
    streams = [c for c in out.streams if c not in out.empty]
    for d in out.days:
        if all(c.met(d, out.threshold) for c in streams):
            run = (run[0], d) if run else (d, d)
            if best is None or (run[1] - run[0]) >= (best[1] - best[0]):
                best = run
        else:
            run = None
    pct = f"{out.threshold * 100:g}%"
    if best is None:
        out.window = None
        weakest = min(streams, key=lambda c: c.days_met(out.days, out.threshold), default=None)
        out.window_reason = (f"No day has every selected stream at {pct} coverage or more."
                             + (f" The stream that limits it most is {weakest.stream.label} "
                                f"({weakest.days_met(out.days, out.threshold)} of {len(out.days)} days)."
                                if weakest else ""))
    else:
        out.window = best
        n = (best[1] - best[0]).days + 1
        out.window_reason = (f"Longest run of days ({n}) in which every selected stream has {pct} "
                             f"coverage or more.")
    out.suggestions.append({
        "id": "window",
        "item": "Time window",
        "suggested": [best[0].isoformat(), best[1].isoformat()] if best else None,
        "suggested_text": f"{best[0]} to {best[1]}" if best else "None",
        "reason": out.window_reason,
    })


def _suggest_tolerances(out, settings):
    frac = float(settings["tolerance_fraction"])
    for c in out.streams:
        st = c.stream
        if st.kind == STREAM_INSTANTANEOUS and c not in out.empty:
            if c.interval_s:
                tol = frac * c.interval_s
                out.suggestions.append({
                    "id": f"tolerance|{st.key}",
                    "item": f"Tolerance: {st.label}",
                    "suggested": tol,
                    "suggested_text": seconds_text(tol),
                    "reason": f"{frac:g} x the series' reporting interval ({seconds_text(c.interval_s)}).",
                })
            else:
                out.suggestions.append({
                    "id": f"tolerance|{st.key}",
                    "item": f"Tolerance: {st.label}",
                    "suggested": None,
                    "suggested_text": "None",
                    "reason": "Too few readings in the analysis period to know the reporting interval.",
                })


def gap_rows(result):
    """Rows for the report: stream, gap start, gap end, length, rule."""
    rows = []
    for c in result.streams:
        for a, b, dt in c.gaps:
            rows.append({"Stream": c.stream.label, "Gap Start": utc_text(a) if c.stream.kind == STREAM_INSTANTANEOUS
                         else a.date().isoformat(),
                         "Gap End": utc_text(b) if c.stream.kind == STREAM_INSTANTANEOUS
                         else (b.date() - timedelta(days=1)).isoformat(),
                         "Length": seconds_text(dt), "Rule": c.gap_rule_reason})
    return rows

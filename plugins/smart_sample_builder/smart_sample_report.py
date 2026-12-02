#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_report.py
#
# Smart Sample Builder: the two documents a person reads.
#   Fitness_Report.html   coverage, gaps, suggestions and choices, ground truth, limits
#   README.txt            what the sample is and how to use it, in plain language
# Text is black throughout, for readability at small sizes.

import html
from datetime import timedelta

from smart_sample_coverage import STREAM_IMAGES


def _e(v):
    return html.escape("" if v is None else str(v))


def _table(rows, columns):
    if not rows:
        return "<p>None.</p>"
    head = "".join(f"<th>{_e(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{_e(r.get(c, ''))}</td>" for c in columns) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def coverage_svg(result, window, after_qc=None, threshold=None):
    """A row of day cells per stream: filled when the stream meets the threshold that day; the window outlined."""
    days = result.days
    if not days:
        return ""
    threshold = result.threshold if threshold is None else threshold
    rows = list(result.streams)
    labels = [c.stream.label for c in rows]
    if after_qc:
        for cam_key, cov in after_qc.items():
            rows.append(cov)
            labels.append(f"{cov.stream.label} (after quality check)")
    label_w, cell_h, gap, top = 330, 16, 6, 30
    plot_w = 560
    cell_w = plot_w / len(days)
    height = top + len(rows) * (cell_h + gap) + 30
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {label_w + plot_w + 20} {height}" '
             f'width="100%" role="img" aria-label="Coverage by day">']
    parts.append(f'<text x="{label_w}" y="18" font-size="12" fill="#000">{_e(days[0])}</text>')
    parts.append(f'<text x="{label_w + plot_w}" y="18" font-size="12" fill="#000" text-anchor="end">'
                 f'{_e(days[-1])}</text>')
    for i, (cov, label) in enumerate(zip(rows, labels)):
        y = top + i * (cell_h + gap)
        short = label if len(label) <= 52 else label[:51] + "…"
        parts.append(f'<text x="0" y="{y + cell_h - 4}" font-size="11" fill="#000">{_e(short)}</text>')
        parts.append(f'<rect x="{label_w}" y="{y}" width="{plot_w}" height="{cell_h}" fill="#f0f0f0"/>')
        run_start = None
        for j, d in enumerate(days + [None]):
            ok = d is not None and cov.met(d, threshold)
            if ok and run_start is None:
                run_start = j
            if not ok and run_start is not None:
                parts.append(f'<rect x="{label_w + run_start * cell_w:.2f}" y="{y}" '
                             f'width="{(j - run_start) * cell_w:.2f}" height="{cell_h}" fill="#3b7dd8"/>')
                run_start = None
    if window:
        i0 = days.index(window[0]) if window[0] in days else 0
        i1 = days.index(window[1]) if window[1] in days else len(days) - 1
        x0, x1 = label_w + i0 * cell_w, label_w + (i1 + 1) * cell_w
        parts.append(f'<rect x="{x0:.2f}" y="{top - 4}" width="{x1 - x0:.2f}" '
                     f'height="{len(rows) * (cell_h + gap) + 2}" fill="none" stroke="#000" stroke-width="2"/>')
        parts.append(f'<text x="{x0:.2f}" y="{height - 8}" font-size="11" fill="#000">Chosen window: '
                     f'{_e(window[0])} to {_e(window[1])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def write_report(path, ctx):
    """ctx: everything the builder knows about the sample (see builder_core.SmartSampleBuilder.build)."""
    gt_total = sum(s["ground_truth_values"] for s in ctx["series_summary"])
    if gt_total == 0:
        gt_line = ("<p><b>This sample has no ground truth.</b> No aligned value is an approved sensor measurement, "
                   "and it holds no human-annotated images.</p>")
    else:
        gt_line = (f"<p>{gt_total:,} aligned values are ground truth (approved sensor measurements). "
                   f"The sample holds no human-annotated images yet.</p>")

    limits = "".join(f"<li>{_e(x)}</li>" for x in ctx["limits"]) or "<li>None found.</li>"
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Smart Sample Fitness Report</title>
<style>
body {{ font-family: Segoe UI, Helvetica, Arial, sans-serif; color: #000; background: #fff; margin: 24px;
       max-width: 1100px; }}
h1 {{ font-size: 22px; }} h2 {{ font-size: 17px; margin-top: 28px; }}
table {{ border-collapse: collapse; margin: 8px 0; font-size: 13px; }}
th, td {{ border: 1px solid #999; padding: 4px 8px; text-align: left; vertical-align: top; color: #000; }}
th {{ background: #cfe2f3; }}
p, li {{ font-size: 14px; }}
</style></head><body>
<h1>Smart Sample Fitness Report</h1>
<p>{_e(ctx['name'])}<br>Built {_e(ctx['created_utc'])} UTC by {_e(ctx['software'])}. Sample ID {_e(ctx['sample_id'])}.</p>

<h2>Summary</h2>
{_table(ctx['summary_rows'], ['Item', 'Value'])}
{gt_line}

<h2>Limits</h2>
<ul>{limits}</ul>

<h2>Suggestions and choices</h2>
{_table(ctx['decisions'], ['Item', 'Suggested', 'Reason', 'Decision', 'Used', 'Why'])}

<h2>Coverage by day</h2>
<p>A day is filled when the stream has at least {ctx['threshold_percent']:g}% of its expected images or readings
that day. Days are local days at the site ({_e(ctx['zone_name'])}).</p>
{ctx['coverage_svg']}
<p>First and Last are the stream's first and last image or reading in the whole analysis period (UTC; local dates
for daily series); rows after the quality check cover the chosen window only. Days Meeting Threshold counts days in
the chosen window.</p>
{_table(ctx['coverage_rows'], ['Stream', 'Interval', 'Days Meeting Threshold', 'First', 'Last'])}

<h2>Gaps in the chosen window</h2>
{_table(ctx['gap_rows'], ['Stream', 'Gap Start', 'Gap End', 'Length', 'Rule'])}

<h2>Sensor series</h2>
{_table(ctx['series_summary'], ['Series', 'Site', 'Distance (km)', 'Readings', 'Approved', 'Provisional or other',
                                'Aligned Values', 'Ground Truth Values', 'Tolerance', 'Method'])}

<h2>Quality check</h2>
{_table(ctx['qc_rows'], ['Camera', 'Images Checked', 'Images Passed', 'How FFT Blur Was Decided'])}

<h2>Where everything is</h2>
<p>Provenance.json lists every request, setting, suggestion and choice. The raw folder holds every response as
returned.</p>
</body></html>
"""
    path.write_text(doc, encoding="utf-8")


def write_readme(path, ctx):
    lines = [
        "SMART SAMPLE",
        "",
        ctx["name"],
        f"Sample ID: {ctx['sample_id']}",
        f"Built: {ctx['created_utc']} UTC by {ctx['software']}",
        "",
        "WHAT THIS IS",
        "Images from cameras near one location, the sensor readings near the same location, each image",
        "matched to the readings taken closest to it, and a report on how fit the sample is for use.",
        "",
        "WHERE THINGS ARE",
        "  Fitness_Report.html            Read this first: coverage, gaps, choices, ground truth, limits.",
        "  aligned/Image_Sensor_Table.csv One row per image, with the matched readings and their labels.",
        "  aligned/Series_Key.csv         What each sensor column in the aligned table is.",
        "  images/<camera>/               The images. Image_Checksums.csv beside them.",
        "  sensors/                       Every reading in the window, one file per series.",
        "  ground_truth/sensors/          Only the readings that are ground truth.",
        "  derived/quality_flags/         Image quality check results.",
        "  Provenance.json                Every request, setting, suggestion and choice.",
        "  raw/                           Every response as returned by its source.",
    ]
    if ctx["formats"]:
        lines.append("  " + "  ".join(ctx["formats"]))
        lines.append("                                 Machine-readable descriptions of this sample.")
    lines += [
        "",
        "GROUND TRUTH",
        "Only approved sensor measurements and human-annotated images are ground truth. Each aligned value",
        "is labelled 'Ground truth' or 'Derived' with its reason. Interpolated and averaged values, daily",
        "means, provisional readings and values an agency computes from other measurements (such as",
        "discharge computed from stage) are derived.",
        "",
        "TIMES",
        "All times are UTC unless a column says local. Image file names carry their UTC capture time.",
        f"Local times are {ctx['zone_name']}.",
        "",
        "LICENSE",
        ctx["license_text"],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

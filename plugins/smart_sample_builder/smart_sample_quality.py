#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_quality.py
#
# Smart Sample Builder: image quality check, through GRIME AI's own ImageQualityAnalyzer
# (ImageQualityCheck.py), so a sample's quality flags match what the rest of GRIME AI finds.
# FFT blur is judged per camera, so each camera's images are analysed together and then
# finalize_fft_blur() is called once for that camera.
# The analyzer's settings come from this plugin's "quality_check" settings; an empty dict uses
# the analyzer's own defaults.

import importlib
from pathlib import Path

import pandas as pd


def load_analyzer_class():
    """ImageQualityAnalyzer from the host application, wherever ImageQualityCheck.py sits in it."""
    import appcore
    root = Path(appcore.__file__).resolve().parent
    for path in root.rglob("ImageQualityCheck.py"):
        parts = path.relative_to(root).with_suffix("").parts
        module = importlib.import_module("appcore." + ".".join(parts))
        return module.ImageQualityAnalyzer
    raise ImportError("ImageQualityCheck.py was not found in the application package.")


def check_camera(image_paths, analyzer_settings, status=print, cancelled=lambda: False):
    """
    Quality-check one camera's images. Returns (DataFrame, summary):
        one row per image: Image File, QC Result ('Nominal' or the failing checks), QC Pass,
        and every metric and flag the analyzer reports
        summary: analyzer settings, FFT cutoff and threshold, how FFT blur was decided
    """
    import cv2
    Analyzer = load_analyzer_class()
    analyzer = Analyzer(**(analyzer_settings or {}))
    results, names = [], []
    for i, path in enumerate(image_paths, start=1):
        if cancelled():
            break
        if i % 50 == 1:
            status(f"Quality check: image {i} of {len(image_paths)}…")
        img = cv2.imread(str(path))
        if img is None:
            results.append({"is_bad": True, "reason": "Unreadable image"})
        else:
            results.append(analyzer.analyze(img))
        names.append(Path(path).name)
    readable = [r for r in results if r.get("reason") != "Unreadable image"]
    cutoff, threshold = analyzer.finalize_fft_blur(readable)

    rows = []
    for name, r in zip(names, results):
        row = {"Image File": name, "QC Result": r.get("reason", ""), "QC Pass": not r.get("is_bad", True)}
        for k, v in r.items():
            if k in ("reason", "is_bad", "fft_ring_power"):
                continue
            row[k] = v
        rows.append(row)
    summary = {
        "analyzer": "ImageQualityAnalyzer (GRIME AI ImageQualityCheck.py)",
        "settings": analyzer_settings or "analyzer defaults",
        "fft_cutoff": cutoff,
        "fft_threshold": threshold,
        "fft_blur_mode": analyzer.fft_blur_mode,
        "images_checked": len(rows),
        "images_passed": sum(1 for r in rows if r["QC Pass"]),
    }
    return pd.DataFrame(rows), summary

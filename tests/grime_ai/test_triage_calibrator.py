#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Image triage calibration: thresholds chosen from labeled Good, Blurry, Exposure and Color Imbalance folders,
checked on synthetic images that the chosen thresholds must separate."""
import cv2
import numpy as np
import pytest

from GRIME_AI.dialogs.triage.TriageCalibrator import CalibrationResult, TriageCalibrator
from GRIME_AI.ImageQualityCheck import ImageQualityAnalyzer


def scene(seed, h=120, w=160, lo=60, hi=200):
    rng = np.random.default_rng(seed)
    small = rng.integers(lo, hi, (h // 4, w // 4, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def fill(folder, images):
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images):
        cv2.imwrite(str(folder / f"{i:02d}.png"), img)
    return str(folder)


@pytest.fixture
def folders(tmp_path):
    good = fill(tmp_path / "good", [scene(i) for i in range(4)])
    blurry = fill(tmp_path / "blurry", [cv2.GaussianBlur(scene(10 + i), (0, 0), 6) for i in range(4)])
    exposure = fill(tmp_path / "exposure", [np.full((120, 160, 3), v, np.uint8) for v in (5, 10, 245, 250)])
    tint = [scene(20 + i).copy() for i in range(3)]
    for t in tint:
        t[..., 0] = 250                                   # BGR blue channel dominates
        t[..., 1:] //= 4
    color = fill(tmp_path / "color", tint)
    return good, blurry, exposure, color


def test_result_defaults_and_dict():
    r = CalibrationResult()
    assert not r.success and r.to_dict() == {"laplacian_threshold": 150.0, "brightness_min": 40.0,
                                             "brightness_max": 215.0, "color_imbalance_threshold": 0.5}


def test_calibration_separates_the_labeled_folders(folders):
    good, blurry, exposure, color = folders
    messages = []
    r = TriageCalibrator().calibrate(good, blurry, exposure, color,
                                     progress_callback=lambda m, p: messages.append((m, p)))
    assert r.success and (r.n_good, r.n_blurry, r.n_exposure, r.n_color_imbalance) == (4, 4, 4, 3)
    assert r.blur_f1 == 1.0 and r.brightness_accuracy == 1.0 and r.color_imbalance_accuracy == 1.0
    assert messages[0] == ("Loading images...", 0) and messages[-1] == ("Calibration complete.", 100)
    assert [p for _, p in messages] == sorted(p for _, p in messages)

    # The chosen thresholds give the same answers when triage applies them.
    analyzer = ImageQualityAnalyzer(use_fft_blur=False, laplacian_threshold=r.laplacian_threshold,
                                    brightness_min=r.brightness_min, brightness_max=r.brightness_max,
                                    use_color_imbalance=True, color_imbalance_threshold=r.color_imbalance_threshold,
                                    resize_percent=50.0)
    cal = TriageCalibrator()
    for _, img in cal._load_images(good):
        q = analyzer.analyze(img)
        assert not q["is_blurry_laplacian"] and not q["is_too_dark"] and not q["is_too_light"]
        assert not q["is_color_imbalanced"]
    assert all(analyzer.analyze(img)["is_blurry_laplacian"] for _, img in cal._load_images(blurry))
    assert all(analyzer.analyze(img)["is_color_imbalanced"] for _, img in cal._load_images(color))


def test_missing_good_images(tmp_path, folders):
    r = TriageCalibrator().calibrate(str(tmp_path / "none"), folders[1], folders[2])
    assert not r.success and "Good folder" in r.error_message


def test_missing_blurry_and_exposure_images(folders, tmp_path):
    r = TriageCalibrator().calibrate(folders[0], "", str(tmp_path / "none"))
    assert not r.success and "Blurry or Exposure" in r.error_message


def test_only_exposure_keeps_default_blur_threshold(folders, capsys):
    r = TriageCalibrator().calibrate(folders[0], "", folders[2])
    assert r.success and r.laplacian_threshold == 150.0 and r.color_imbalance_threshold == 0.5
    assert "[100%] Calibration complete." in capsys.readouterr().out


def test_load_images_skips_other_and_unreadable_files(tmp_path):
    fill(tmp_path, [scene(0)])
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    loaded = TriageCalibrator()._load_images(str(tmp_path))
    assert [p.replace("\\", "/").split("/")[-1] for p, _ in loaded] == ["00.png"]


def test_blur_search_picks_a_separating_threshold():
    good = [{"laplacian": v} for v in (300, 400, 500)]
    blurry = [{"laplacian": v} for v in (8, 12, 30)]
    thr, f1 = TriageCalibrator()._search_blur_thresholds(good, blurry)
    assert f1 == 1.0 and 30 < thr <= 300


def test_brightness_search():
    good = [{"brightness": v} for v in (100, 120, 140)]
    exposure = [{"brightness": v} for v in (5, 240)]
    bmin, bmax, acc = TriageCalibrator()._search_brightness_thresholds(good, exposure)
    assert acc == 1.0 and 5 < bmin <= 100 and 140 <= bmax < 240


def test_color_imbalance_search_handles_black_images():
    black = [("b", np.zeros((4, 4, 3), np.uint8))]
    tinted = [("t", np.dstack([np.full((4, 4), 250, np.uint8)] + [np.zeros((4, 4), np.uint8)] * 2))]
    thr, acc = TriageCalibrator()._search_color_imbalance_threshold(black, tinted)
    assert acc == 1.0 and 0.34 <= thr < 1.0


def test_report_ignores_callback_errors():
    def broken(m, p):
        raise RuntimeError("closed")

    TriageCalibrator._report(broken, "x", 5)


def test_fft_blur_calibration_used_by_triage(folders):
    good, blurry, exposure, _ = folders
    r = TriageCalibrator().calibrate(good, blurry, exposure)
    cal = r.fft_calibration
    assert r.fft_note == "" and not cal["overlap"] and cal["blurry_bound"] < cal["good_bound"]
    assert (cal["resize_percent"], cal["focus_roi"]) == (50.0, None)
    # Triage with the same resize uses the calibration and flags the blurry images only.
    analyzer = ImageQualityAnalyzer(use_laplacian_blur=False, use_brightness=False, use_contrast=False,
                                    use_exposure_clipping=False, resize_percent=50.0, fft_calibration=cal)
    loader = TriageCalibrator()
    images = loader._load_images(good) + loader._load_images(blurry)
    results = [analyzer.analyze(img) for _, img in images]
    analyzer.finalize_fft_blur(results)
    assert analyzer.fft_blur_mode.startswith("calibrated")
    assert [res["is_blurry_fft"] for res in results] == [False] * 4 + [True] * 4


def test_fft_calibration_records_the_focus_region(folders):
    good, blurry, exposure, _ = folders
    roi = (0.1, 0.1, 0.8, 0.8)
    cal = TriageCalibrator(resize_percent=100.0).calibrate(good, blurry, exposure, focus_roi=roi).fft_calibration
    assert cal["focus_roi"] == [0.1, 0.1, 0.8, 0.8] and cal["resize_percent"] == 100.0


def test_fft_blur_not_calibrated_when_not_separable(tmp_path):
    same = [scene(i) for i in range(3)]
    good = fill(tmp_path / "good", same)
    blurry = fill(tmp_path / "blurry", same)
    r = TriageCalibrator().calibrate(good, blurry, "")
    assert r.success and r.fft_calibration is None and "FFT blur not calibrated" in r.fft_note


def test_no_fft_calibration_without_blurry_images(folders):
    r = TriageCalibrator().calibrate(folders[0], "", folders[2])
    assert r.fft_calibration is None and r.fft_note == ""

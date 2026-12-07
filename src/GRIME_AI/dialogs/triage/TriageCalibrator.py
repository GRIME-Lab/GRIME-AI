#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: April 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# TriageCalibrator.py
#
# Pure calibration logic — no Qt dependency.
# Loads images from three labelled folders (good, blurry, exposure),
# computes ImageQualityAnalyzer metrics, and grid-searches for the
# optimal Laplacian and brightness thresholds. From the Good and Blurry images it
# also chooses the FFT blur cutoff and score bounds (fft_utils.calibrate_blur_bounds);
# triage keeps each folder's own FFT threshold between those bounds.
#
# Can be called from the GUI dialog or from a CLI script.

import os
import itertools
import numpy as np
import cv2
from pathlib import Path

from appcore.ImageQualityCheck import ImageQualityAnalyzer
from appcore.utils.fft_utils import fft_ring_power, calibrate_blur_bounds, DEFAULT_BLUR_MAD_K


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────────────────────

class CalibrationResult:

    def __init__(self):
        self.laplacian_threshold  = 150.0
        self.brightness_min       = 40.0
        self.brightness_max       = 215.0
        self.blur_f1              = 0.0
        self.brightness_accuracy  = 0.0
        self.n_good               = 0
        self.n_blurry             = 0
        self.n_exposure              = 0
        self.n_color_imbalance       = 0
        self.color_imbalance_threshold = 0.5
        self.color_imbalance_accuracy  = 0.0
        # FFT blur calibration (dict from fft_utils.calibrate_blur_bounds, plus the resize and focus
        # region it was made with), or None; fft_note says why there is none.
        self.fft_calibration      = None
        self.fft_note             = ""
        self.success              = False
        self.error_message        = ""

    def to_dict(self) -> dict:
        return {
            "laplacian_threshold": self.laplacian_threshold,
            "brightness_min":             self.brightness_min,
            "brightness_max":             self.brightness_max,
            "color_imbalance_threshold":  self.color_imbalance_threshold,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Main calibrator class
# ──────────────────────────────────────────────────────────────────────────────

class TriageCalibrator:

    def __init__(self, resize_percent: float = 50.0):
        self.className      = "TriageCalibrator"
        self.resize_percent = resize_percent

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def calibrate(self,
                  good_folder:            str,
                  blurry_folder:          str,
                  exposure_folder:        str,
                  color_imbalance_folder: str = '',
                  focus_roi=None,
                  progress_callback=None) -> CalibrationResult:
        """
        Run calibration against three labelled folders.

        focus_roi : list or None
            Normalised [x, y, w, h] passed directly to ImageQualityAnalyzer so
            that calibration and triage operate on the same image region.

        progress_callback(message: str, percent: int) — optional.
        """
        result = CalibrationResult()

        self._report(progress_callback, "Loading images...", 0)

        good_images            = self._load_images(good_folder)
        blurry_images          = self._load_images(blurry_folder)
        exposure_images        = self._load_images(exposure_folder)
        color_imbalance_images = self._load_images(color_imbalance_folder)

        result.n_good             = len(good_images)
        result.n_blurry           = len(blurry_images)
        result.n_exposure         = len(exposure_images)
        result.n_color_imbalance  = len(color_imbalance_images)

        if result.n_good == 0:
            result.error_message = "No images found in the Good folder."
            return result
        if result.n_blurry == 0 and result.n_exposure == 0:
            result.error_message = "No images found in either the Blurry or Exposure folders."
            return result

        self._report(progress_callback, "Computing image metrics...", 5)

        good_metrics     = self._compute_all_metrics(good_images,     focus_roi, progress_callback, 5,  35)
        blurry_metrics   = self._compute_all_metrics(blurry_images,   focus_roi, progress_callback, 35, 60)
        exposure_metrics = self._compute_all_metrics(exposure_images, focus_roi, progress_callback, 60, 75)

        self._report(progress_callback, "Searching blur thresholds...", 75)

        if result.n_blurry > 0:
            best_lap_thr, best_f1 = self._search_blur_thresholds(good_metrics, blurry_metrics)
            result.laplacian_threshold = best_lap_thr
            result.blur_f1             = best_f1
            result.fft_calibration, result.fft_note = self._calibrate_fft_blur(
                good_metrics, blurry_metrics, focus_roi)

        self._report(progress_callback, "Searching brightness thresholds...", 88)

        if result.n_exposure > 0:
            bmin, bmax, b_acc = self._search_brightness_thresholds(
                good_metrics, exposure_metrics
            )
            result.brightness_min      = bmin
            result.brightness_max      = bmax
            result.brightness_accuracy = b_acc

        # ── Grid search — color imbalance threshold ───────────────────────
        if result.n_color_imbalance > 0:
            self._report(progress_callback, "Searching color imbalance threshold...", 93)
            ci_thr, ci_acc = self._search_color_imbalance_threshold(
                good_images, color_imbalance_images
            )
            result.color_imbalance_threshold = ci_thr
            result.color_imbalance_accuracy  = ci_acc
        else:
            result.color_imbalance_threshold = 0.5   # default

        result.success = True
        self._report(progress_callback, "Calibration complete.", 100)
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Image loading
    # ──────────────────────────────────────────────────────────────────────────

    def _load_images(self, folder: str) -> list:
        images = []
        if not folder or not os.path.isdir(folder):
            return images
        for fname in sorted(os.listdir(folder)):
            if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                path = os.path.join(folder, fname)
                img  = cv2.imread(path)
                if img is not None:
                    images.append((path, img))
        return images

    # ──────────────────────────────────────────────────────────────────────────
    # Metric computation
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_all_metrics(self, images: list, focus_roi,
                              progress_callback, pct_start: int, pct_end: int) -> list:
        """
        For each image compute Laplacian and brightness.
        Blur metrics use focus_roi if provided; brightness uses the full frame.
        Returns list of dicts: {path, brightness, laplacian, fft_ring_power}
        """
        results = []
        n = len(images)
        if n == 0:
            return results

        analyzer = ImageQualityAnalyzer(
            use_fft_blur=False,
            use_laplacian_blur=False,
            use_brightness=False,
            use_contrast=False,
            use_exposure_clipping=False,
            resize_percent=self.resize_percent,
            focus_roi=focus_roi,
        )

        for i, (path, img) in enumerate(images):
            pct = pct_start + int((i / n) * (pct_end - pct_start))
            self._report(progress_callback, f"  {os.path.basename(path)}", pct)

            # Full-frame gray for brightness
            gray_full = analyzer._preprocess(img, apply_roi=False)
            brightness = analyzer._compute_brightness(gray_full)

            # ROI gray for blur metrics
            gray_blur = analyzer._preprocess(img, apply_roi=True)
            laplacian = analyzer._compute_laplacian_var(gray_blur)
            ring_power = fft_ring_power(gray_blur)       # the same rings triage records per image

            del gray_full, gray_blur

            results.append({
                "path":       path,
                "brightness": brightness,
                "laplacian":  laplacian,
                "fft_ring_power": ring_power,
            })

        return results

    # ──────────────────────────────────────────────────────────────────────────
    # Blur threshold grid search
    # ──────────────────────────────────────────────────────────────────────────

    def _search_blur_thresholds(self, good_metrics: list, blurry_metrics: list) -> tuple:
        lap_thresholds = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 125, 150, 175, 200, 250, 300]

        best_f1      = -1.0
        best_lap_thr = 150.0

        for lap_thr in lap_thresholds:
            tp = fp = fn = tn = 0

            for m in good_metrics:
                predicted = m["laplacian"] < lap_thr
                if predicted: fp += 1
                else:         tn += 1

            for m in blurry_metrics:
                predicted = m["laplacian"] < lap_thr
                if predicted: tp += 1
                else:         fn += 1

            precision = tp / (tp + fp) if (tp + fp) else 0
            recall    = tp / (tp + fn) if (tp + fn) else 0
            f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

            if f1 > best_f1:
                best_f1      = f1
                best_lap_thr = float(lap_thr)

        return best_lap_thr, best_f1

    # ──────────────────────────────────────────────────────────────────────────
    # FFT blur calibration
    # ──────────────────────────────────────────────────────────────────────────

    def _calibrate_fft_blur(self, good_metrics: list, blurry_metrics: list, focus_roi) -> tuple:
        """
        (calibration, note). The calibration records the resize and focus region it was made
        with; triage uses it only under the same ones. None, with the reason in note, when the
        Blurry images do not score lower than the Good images at any cutoff.
        """
        calibration = calibrate_blur_bounds([m["fft_ring_power"] for m in good_metrics],
                                            [m["fft_ring_power"] for m in blurry_metrics],
                                            k=DEFAULT_BLUR_MAD_K)
        if calibration is None:
            return None, ("FFT blur not calibrated: the Blurry images do not score lower than the "
                          "Good images at any cutoff, so triage chooses the FFT threshold from each folder.")
        calibration["resize_percent"] = float(self.resize_percent)
        calibration["focus_roi"] = list(focus_roi) if focus_roi is not None else None
        return calibration, ""

    # ──────────────────────────────────────────────────────────────────────────
    # Brightness threshold grid search
    # ──────────────────────────────────────────────────────────────────────────

    def _search_brightness_thresholds(self, good_metrics: list,
                                       exposure_metrics: list) -> tuple:
        bmin_candidates = list(range(10, 100, 5))
        bmax_candidates = list(range(150, 250, 5))

        best_acc  = -1.0
        best_bmin = 40.0
        best_bmax = 215.0

        good_brightness     = [m["brightness"] for m in good_metrics]
        exposure_brightness = [m["brightness"] for m in exposure_metrics]

        for bmin, bmax in itertools.product(bmin_candidates, bmax_candidates):
            if bmin >= bmax:
                continue

            correct = 0
            total   = len(good_brightness) + len(exposure_brightness)

            for b in good_brightness:
                if bmin <= b <= bmax:
                    correct += 1

            for b in exposure_brightness:
                if b < bmin or b > bmax:
                    correct += 1

            acc = correct / total if total else 0

            if acc > best_acc:
                best_acc  = acc
                best_bmin = float(bmin)
                best_bmax = float(bmax)

        return best_bmin, best_bmax, best_acc

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _search_color_imbalance_threshold(self, good_images: list,
                                           color_imbalance_images: list) -> tuple:
        """
        Grid search for the color imbalance threshold that best separates
        good images from color-imbalanced images.
        Returns (best_threshold, accuracy).
        """
        def max_channel_fraction(img):
            b = float(np.mean(img[:, :, 0]))
            g = float(np.mean(img[:, :, 1]))
            r = float(np.mean(img[:, :, 2]))
            total = r + g + b
            if total < 1e-6:
                return 0.333
            return max(r / total, g / total, b / total)

        good_scores = [max_channel_fraction(img) for _, img in good_images]
        bad_scores  = [max_channel_fraction(img) for _, img in color_imbalance_images]

        best_acc = -1.0
        best_thr = 0.5
        for thr in [x / 100 for x in range(34, 95)]:
            correct = sum(1 for s in good_scores if s <= thr) +                       sum(1 for s in bad_scores  if s >  thr)
            acc = correct / (len(good_scores) + len(bad_scores))
            if acc > best_acc:
                best_acc = acc
                best_thr = round(thr, 2)

        return best_thr, best_acc

    @staticmethod
    def _report(callback, message: str, percent: int):
        if callback is not None:
            try:
                callback(message, percent)
            except Exception:
                pass
        else:
            print(f"[{percent:3d}%] {message}")

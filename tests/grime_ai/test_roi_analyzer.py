#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ROI_Analyzer.py: loading an image and mask, ROI statistics, greenness, area, dominant colors and the results picture.

All images are small generated images with known values. Pixel values are BGR, as cv2 reads them.
"""
import os

import cv2
import numpy as np
import pytest

from GRIME_AI.ROI_Analyzer import ROI_Analyzer

GREEN = (0, 200, 0)     # BGR
BROWN = (30, 60, 120)   # BGR


def png_pair(folder, image, mask, name="site"):
    """Lossless image so exact color checks hold (load_data reads any format cv2 reads)."""
    img_path, mask_path = folder / f"{name}.png", folder / f"{name}_mask.png"
    cv2.imwrite(str(img_path), image)
    cv2.imwrite(str(mask_path), mask)
    return str(img_path), str(mask_path)


@pytest.fixture
def two_color(tmp_path):
    """40x40 image, rows 0-29 green and rows 30-39 brown. The mask covers rows 10-39:
    20 green rows (2/3 of the ROI) and 10 brown rows (1/3)."""
    img = np.zeros((40, 40, 3), np.uint8)
    img[:30] = GREEN
    img[30:] = BROWN
    mask = np.zeros((40, 40), np.uint8)
    mask[10:] = 255
    return png_pair(tmp_path, img, mask)


@pytest.fixture
def flat_green(tmp_path):
    img = np.full((40, 40, 3), GREEN, np.uint8)
    mask = np.zeros((40, 40), np.uint8)
    mask[10:30, 10:30] = 255
    return png_pair(tmp_path, img, mask)


def run(pair, **kwargs):
    a = ROI_Analyzer(*pair, **kwargs)
    a.run_analysis()
    return a


# ----------------------------------------------------------------------------------------------------------------------
# File pairs and loading
# ----------------------------------------------------------------------------------------------------------------------
def test_generate_file_pairs(tmp_path):
    for name in ("a.jpg", "a_mask.png", "b.JPG", "b_MASK.png", "c.jpg", "a_overlay.jpg", "d_mask.png", "e.png"):
        (tmp_path / name).write_bytes(b"x")
    pairs = ROI_Analyzer("", "").generate_file_pairs(str(tmp_path))
    assert sorted((os.path.basename(i), os.path.basename(m)) for i, m in pairs) == [
        ("a.jpg", "a_mask.png"), ("b.JPG", "b_MASK.png")]


def test_load_data_missing_files(tmp_path, flat_green):
    with pytest.raises(FileNotFoundError, match="Image"):
        ROI_Analyzer(str(tmp_path / "nope.png"), flat_green[1]).load_data()
    with pytest.raises(FileNotFoundError, match="Mask"):
        ROI_Analyzer(flat_green[0], str(tmp_path / "nope.png")).load_data()


def test_load_data_unreadable_files(tmp_path, flat_green):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Could not read image"):
        ROI_Analyzer(str(bad), flat_green[1]).load_data()
    with pytest.raises(ValueError, match="Could not read mask"):
        ROI_Analyzer(flat_green[0], str(bad)).load_data()


def test_load_data_empty_mask(tmp_path):
    pair = png_pair(tmp_path, np.zeros((10, 10, 3), np.uint8), np.ones((10, 10), np.uint8))  # value 1 is not ROI
    with pytest.raises(ValueError, match="Mask is empty"):
        ROI_Analyzer(*pair).load_data()


def test_load_data_resizes_mask_to_image(tmp_path):
    mask = np.zeros((20, 20), np.uint8)
    mask[:10] = 255
    pair = png_pair(tmp_path, np.zeros((40, 40, 3), np.uint8), mask)
    a = ROI_Analyzer(*pair)
    a.load_data()
    assert a.mask_bin.shape == (40, 40)
    assert np.count_nonzero(a.mask_bin) == 800


# ----------------------------------------------------------------------------------------------------------------------
# Composite, statistics, greenness, area
# ----------------------------------------------------------------------------------------------------------------------
def test_compute_composite(flat_green):
    a = run(flat_green)
    assert a.composite.shape == (40, 40, 4)
    assert a.composite[20, 20].tolist() == [0, 200, 0, 255]
    assert a.composite[0, 0].tolist() == [255, 255, 255, 255]


def test_analyze_roi_flat_region(flat_green):
    a = run(flat_green)
    assert a.roi_intensity == pytest.approx(cv2.cvtColor(np.uint8([[GREEN]]), cv2.COLOR_BGR2GRAY)[0, 0])
    assert a.roi_entropy == 0
    assert a.roi_texture == 0


def test_analyze_roi_two_levels(two_color):
    a = run(two_color)
    assert a.roi_entropy == pytest.approx(-(2 / 3 * np.log2(2 / 3) + 1 / 3 * np.log2(1 / 3)), abs=1e-5)
    assert a.roi_texture > 0  # edge between the two colors is inside the ROI


def test_compute_greenness_pure_green(flat_green):
    a = run(flat_green)
    assert a.mean_gli == pytest.approx(1.0, abs=1e-6)
    assert a.mean_gcc == pytest.approx(1.0, abs=1e-6)


def test_compute_greenness_known_color(tmp_path):
    b, g, r = BROWN
    pair = png_pair(tmp_path, np.full((10, 10, 3), BROWN, np.uint8), np.full((10, 10), 255, np.uint8))
    a = run(pair, clusters=1)
    assert a.mean_gli == pytest.approx((2 * g - r - b) / (2 * g + r + b), abs=1e-5)
    assert a.mean_gcc == pytest.approx(g / (r + g + b), abs=1e-5)


def test_compute_mask_area(flat_green):
    a = run(flat_green)
    assert (a.ROI_total_pixels, a.ROI_total_area) == (400, 400.0)
    assert (a.image_height, a.image_width, a.image_total_pixels) == (40, 40, 1600)
    assert a.ROI_percentage == pytest.approx(25.0)


def test_compute_mask_area_requires_load():
    with pytest.raises(ValueError, match="load_data"):
        ROI_Analyzer("", "").compute_mask_area()


# ----------------------------------------------------------------------------------------------------------------------
# Dominant colors
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["kmeans", "gmm", "meanshift", "KMeans"])
def test_dominant_colors_two_color_roi(two_color, method):
    a = run(two_color, clusters=2, clustering_method=method)
    assert a.percentages_list == pytest.approx([200 / 3, 100 / 3], abs=0.01)
    assert a.dominant_rgb_list[0] == pytest.approx(GREEN[::-1], abs=2)
    assert a.dominant_rgb_list[1] == pytest.approx(BROWN[::-1], abs=2)
    green_hsv = cv2.cvtColor(np.uint8([[GREEN]]), cv2.COLOR_BGR2HSV)[0, 0]
    assert a.dominant_hsv_list[0] == pytest.approx(tuple(green_hsv), abs=1)


def test_dominant_colors_exact_for_two_flat_colors(two_color):
    a = run(two_color, clusters=2)
    assert a.dominant_rgb_list[0] == GREEN[::-1]


def test_dominant_colors_more_clusters_than_pixels(tmp_path):
    mask = np.zeros((10, 10), np.uint8)
    mask[0, 0] = 255
    pair = png_pair(tmp_path, np.full((10, 10, 3), GREEN, np.uint8), mask)
    a = run(pair, clusters=3)
    assert a.percentages_list == [100.0]


def test_meanshift_fixed_bandwidth(two_color):
    a = run(two_color, clustering_method="meanshift", bandwidth=5.0)
    assert len(a.percentages_list) == 2


def test_quantile_none_uses_default():
    assert ROI_Analyzer("", "", quantile=None).quantile == 0.2


# ----------------------------------------------------------------------------------------------------------------------
# Results picture
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_get_results_pixmap(qapp, two_color, tmp_path):
    a = run(two_color, clusters=2)
    two_panels = a.get_results_pixmap("2025-04-15", "12:51:53")
    assert not two_panels.isNull() and two_panels.width() == 2000

    cv2.imwrite(str(tmp_path / "site_overlay.png"), np.zeros((40, 40, 3), np.uint8))
    three_panels = a.get_results_pixmap()
    assert three_panels.width() == 3000

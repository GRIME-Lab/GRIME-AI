#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Color.py: image loading, K-means color quantization, dominant HSV colors, color bars and color segmentation.

All images are small generated images with known colors.
"""
import cv2
import numpy as np
import pytest

from GRIME_AI.Color import Color

RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)  # RGB


def two_color_rgb(top=GREEN, bottom=BLUE, top_rows=15, size=20):
    img = np.zeros((size, size, 3), np.uint8)
    img[:top_rows] = top
    img[top_rows:] = bottom
    return img


class FakeRoi:
    def __init__(self, *hsv):
        self.centers = np.array(hsv, np.uint8)

    def getHSVClusterCenters(self):
        return [self.centers]


# ----------------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------------
def test_load_color_image_returns_rgb(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.full((4, 4, 3), (10, 20, 30), np.uint8))  # BGR
    assert Color().loadColorImage(str(tmp_path / "a.png"))[0, 0].tolist() == [30, 20, 10]


def test_load_color_image_missing_returns_empty(tmp_path):
    assert Color().loadColorImage(str(tmp_path / "nope.png")) == []


# ----------------------------------------------------------------------------------------------------------------------
# K-means, histogram and dominant colors
# ----------------------------------------------------------------------------------------------------------------------
def test_kmeans_two_colors():
    bar, centers, hist = Color.KMeans(two_color_rgb(), 2)
    assert bar.shape == (50, 400, 3)
    by_color = {tuple(c): h for c, h in zip(centers.tolist(), hist)}
    assert by_color == {GREEN: pytest.approx(0.75), BLUE: pytest.approx(0.25)}


def test_centroid_histogram():
    assert Color.centroid_histogram(np.array([0, 0, 0, 1])).tolist() == [0.75, 0.25]


def test_centroid_histogram_with_empty_cluster():
    assert Color.centroid_histogram(np.array([0, 0, 2, 2])).tolist() == [0.5, 0.0, 0.5]


def test_extract_dominant_hsv_sorted_by_share():
    hist, clusters = Color.extractDominant_HSV(two_color_rgb(top_rows=16), 2)  # 80% green, 20% blue
    assert hist.tolist() == pytest.approx([0.8, 0.2])
    green_hsv = cv2.cvtColor(np.uint8([[GREEN]]), cv2.COLOR_RGB2HSV)[0, 0].tolist()
    assert clusters[0].tolist() == green_hsv


def test_extract_dominant_hsv_from_polygon_pixel_list():
    """A freeform ROI arrives as an (N, 1, 3) list of the pixels inside it."""
    pixels = two_color_rgb(top_rows=16).reshape(-1, 1, 3)
    hist, clusters = Color.extractDominant_HSV(pixels, 2)
    assert hist.tolist() == pytest.approx([0.8, 0.2])


def test_extract_dominant_hsv_returns_requested_count():
    hist, clusters = Color.extractDominant_HSV(two_color_rgb(), 1)
    assert len(hist) == 1 and len(clusters) == 1


# ----------------------------------------------------------------------------------------------------------------------
# Color bars
# ----------------------------------------------------------------------------------------------------------------------
def test_create_color_bar_fills_width_in_proportion():
    hsv = np.array([[60, 255, 255], [120, 255, 255]], np.uint8)  # green, blue
    bar = Color.create_color_bar(np.array([0.3, 0.1]), hsv)      # rescaled to 75% / 25%
    assert bar.shape == (50, 100, 3)
    assert bar[0, 0].tolist() == list(GREEN) and bar[0, 74].tolist() == list(GREEN)
    assert bar[0, 76].tolist() == list(BLUE) and bar[0, 99].tolist() == list(BLUE)


def test_plot_colors_fills_whole_bar():
    bar = Color.plot_colors(np.array([0.5, 0.5]), np.array([RED, GREEN], np.uint8))
    assert (bar.sum(axis=2) > 0).all()


# ----------------------------------------------------------------------------------------------------------------------
# segmentColors
# ----------------------------------------------------------------------------------------------------------------------
def test_segment_colors_keeps_matching_hue():
    rgb = two_color_rgb()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = Color().segmentColors(rgb, hsv, [FakeRoi((60, 255, 255))])  # green
    assert out[0, 0].tolist() == list(GREEN[::-1])  # returned as BGR
    assert out[-1, 0].tolist() == [0, 0, 0]


def test_segment_colors_combines_rois():
    rgb = two_color_rgb()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = Color().segmentColors(rgb, hsv, [FakeRoi((60, 255, 255)), FakeRoi((120, 255, 255))])
    assert out[0, 0].tolist() == list(GREEN[::-1]) and out[-1, 0].tolist() == list(BLUE[::-1])


def test_segment_colors_red():
    rgb = two_color_rgb(top=RED)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = Color().segmentColors(rgb, hsv, [FakeRoi((2, 255, 255))])
    assert out[0, 0].tolist() == list(RED[::-1])


@pytest.mark.parametrize("pixel_hue, cluster_hue, matches", [
    (178, 2, True),      # 4 below across the wrap
    (3, 176, True),      # 7 above across the wrap
    (170, 2, False),     # 12 below: outside
    (60, 52, True), (60, 44, False), (60, 67, True), (60, 69, False),
])
def test_segment_colors_hue_wraps_around(pixel_hue, cluster_hue, matches):
    hsv = np.full((2, 2, 3), (pixel_hue, 255, 255), np.uint8)
    rgb = np.full((2, 2, 3), 100, np.uint8)
    out = Color().segmentColors(rgb, hsv, [FakeRoi((cluster_hue, 255, 255))])
    assert bool(out.any()) is matches


def test_segment_colors_limits_are_parameters():
    hsv = np.full((2, 2, 3), (60, 255, 255), np.uint8)
    rgb = np.full((2, 2, 3), 100, np.uint8)
    roi = [FakeRoi((70, 255, 255))]                                        # pixel is 10 below the cluster
    assert not Color().segmentColors(rgb, hsv, roi).any()
    assert Color().segmentColors(rgb, hsv, roi, hue_below=12).any()

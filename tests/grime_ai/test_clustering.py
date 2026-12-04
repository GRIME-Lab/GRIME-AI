#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Clustering.py: shared HSV color clustering of masked pixels, checked on generated images and against
ROI_Analyzer, which it is meant to match exactly."""
import cv2
import numpy as np
import pytest

from GRIME_AI.Clustering import ClusterResult, cluster_masked_pixels
from GRIME_AI.ROI_Analyzer import ROI_Analyzer

GREEN = (0, 200, 0)    # BGR
BROWN = (30, 60, 120)  # BGR


@pytest.fixture
def scene():
    """40x40 image, rows 0-29 green and rows 30-39 brown; mask rows 10-39 (2/3 green, 1/3 brown)."""
    img = np.zeros((40, 40, 3), np.uint8)
    img[:30] = GREEN
    img[30:] = BROWN
    mask = np.zeros((40, 40), np.uint8)
    mask[10:] = 255
    return img, mask


@pytest.mark.parametrize("method", ["kmeans", "gmm", "meanshift"])
def test_cluster_masked_pixels(scene, method):
    img, mask = scene
    r = cluster_masked_pixels(img, mask, method=method, clusters=2)
    assert r.labels_image.shape == (40, 40) and r.labels_image.dtype == np.int32
    assert (r.labels_image[:10] == -1).all()
    assert r.percentages.sum() == pytest.approx(100.0)
    assert r.percentages[r.order].tolist() == pytest.approx([200 / 3, 100 / 3], abs=0.01)
    dom = r.dominant_index()
    assert (r.labels_image[10:30] == dom).all() and (r.labels_image[30:] != dom).all()
    assert r.centers_rgb[dom].tolist() == pytest.approx(GREEN[::-1], abs=2)
    assert r.centers_rgb.dtype == np.uint8


def test_cluster_empty_mask(scene):
    img, _ = scene
    r = cluster_masked_pixels(img, np.zeros((40, 40), np.uint8))
    assert (r.labels_image == -1).all()
    assert r.centers_hsv.shape == (0, 3) and r.percentages.size == 0
    assert r.dominant_index() == -1


def test_fewer_pixels_than_clusters_gives_one_cluster(scene):
    img, _ = scene
    mask = np.zeros((40, 40), np.uint8)
    mask[0, 0] = 1
    r = cluster_masked_pixels(img, mask, clusters=3)
    assert r.percentages.tolist() == [100.0]


def test_meanshift_subsamples_large_masks(scene):
    img, mask = scene
    r = cluster_masked_pixels(img, mask, method="meanshift", max_meanshift=100)
    assert (r.labels_image[10:] >= 0).all()  # every masked pixel still gets a label
    assert len(r.percentages) == 2


@pytest.mark.parametrize("method", ["kmeans", "gmm", "meanshift"])
def test_matches_roi_analyzer(scene, method, tmp_path):
    img, mask = scene
    cv2.imwrite(str(tmp_path / "a.png"), img)
    cv2.imwrite(str(tmp_path / "a_mask.png"), mask)
    a = ROI_Analyzer(str(tmp_path / "a.png"), str(tmp_path / "a_mask.png"), clusters=2, clustering_method=method)
    a.run_analysis()
    r = cluster_masked_pixels(img, a.mask_bin, method=method, clusters=2)
    assert [float(p) for p in r.percentages[r.order]] == pytest.approx(a.percentages_list)
    assert [tuple(int(v) for v in c) for c in r.centers_rgb[r.order]] == a.dominant_rgb_list


def test_cluster_result_slots():
    r = ClusterResult(np.zeros((1, 1)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0, int))
    with pytest.raises(AttributeError):
        r.extra = 1

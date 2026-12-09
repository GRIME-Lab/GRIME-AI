#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# test_cascade_prompts.py
#
# Unit tests for appcore/ml_core/cascade_prompts.py. No GPU, model or image
# files needed: every mask is drawn here. Settings are the ModelConfigManager
# defaults, so the tests check the values GRIME AI actually ships with.
#
#   pytest test_cascade_prompts.py -v

import random

import cv2
import numpy as np
import pytest

from appcore.ml_core.cascade_prompts import (generate_prompts, degrade_mask, keep_regions_inside,
                                             mask_iou, prompt_settings_from_config, SETTINGS_KEYS)

# Image size of a typical USGS HIVIS frame.
H, W = 1080, 1920


@pytest.fixture
def settings():
    return prompt_settings_from_config({})


def _river_east_west():
    m = np.zeros((H, W), np.uint8)
    pts = np.array([[0, 600], [W - 1, 500], [W - 1, 700], [0, 800]], np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m


def _river_north_south():
    m = np.zeros((H, W), np.uint8)
    pts = np.array([[850, 0], [1050, 0], [1150, H - 1], [750, H - 1]], np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m


def _river_bend():
    """A U-shaped bend: the mean x,y of its pixels lies on the bank, outside the water."""
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (W // 2, 200), (700, 700), 0, 0, 180, 1, thickness=120)
    return m


def _at(mask, coords, labels, label):
    pts = coords[labels == label]
    return [int(mask[int(round(y)), int(round(x))]) for x, y in pts]


# ----------------------------------------------------------------------------------------------------------------------
def test_settings_have_every_key(settings):
    assert set(settings) == set(SETTINGS_KEYS)


@pytest.mark.parametrize("make", [_river_east_west, _river_north_south, _river_bend])
def test_positives_on_target_negatives_off(settings, make):
    mask = make()
    coords, labels = generate_prompts(mask, settings)
    assert coords is not None
    assert (labels == 1).sum() >= 1
    assert all(v == 1 for v in _at(mask, coords, labels, 1)), "a positive point is off the target"
    assert all(v == 0 for v in _at(mask, coords, labels, 0)), "a negative point is on the target"


def test_bend_mean_point_is_off_target():
    """The case the stored blob centroids get wrong; generate_prompts is tested on it above."""
    mask = _river_bend()
    ys, xs = np.nonzero(mask)
    assert mask[int(ys.mean()), int(xs.mean())] == 0


def test_point_counts_and_spacing(settings):
    coords, labels = generate_prompts(_river_east_west(), settings)
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    assert 1 <= n_pos <= settings["cascade_num_positive_points"]
    assert n_neg <= n_pos * settings["cascade_negative_balance"]
    spacing = settings["cascade_point_spacing_fraction"] * np.hypot(H, W)
    for lab in (0, 1):
        p = coords[labels == lab]
        d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
        d[np.diag_indices(len(p))] = np.inf
        # Points are placed on the reduced work image, so allow one work pixel of rounding per point.
        scale = min(1.0, settings["cascade_prompt_work_size"] / max(H, W))
        assert d.min() >= spacing - 2.0 / scale


def test_coords_in_image(settings):
    coords, _ = generate_prompts(_river_north_south(), settings)
    assert coords[:, 0].min() >= 0 and coords[:, 0].max() <= W - 1
    assert coords[:, 1].min() >= 0 and coords[:, 1].max() <= H - 1


def test_inference_is_repeatable(settings):
    a = generate_prompts(_river_bend(), settings)
    b = generate_prompts(_river_bend(), settings)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_training_draws_differ(settings):
    a = generate_prompts(_river_bend(), settings, rng=random.Random(1))
    b = generate_prompts(_river_bend(), settings, rng=random.Random(2))
    assert not np.array_equal(a[0], b[0])


def test_every_region_gets_a_point(settings):
    """A braided river: separate channels each get at least one positive."""
    mask = np.zeros((H, W), np.uint8)
    for x0 in (200, 800, 1400):
        cv2.rectangle(mask, (x0, 300), (x0 + 250, 900), 1, -1)
    coords, labels = generate_prompts(mask, settings)
    n_lbl, lbl = cv2.connectedComponents(mask)
    hit = {int(lbl[int(round(y)), int(round(x))]) for x, y in coords[labels == 1]}
    assert hit == set(range(1, n_lbl))


def test_thin_region_still_prompted(settings):
    """A staff gage only a few pixels wide is thinner than the erosion distance."""
    mask = np.zeros((H, W), np.uint8)
    cv2.rectangle(mask, (960, 200), (967, 900), 1, -1)
    coords, labels = generate_prompts(mask, settings)
    assert coords is not None and all(v == 1 for v in _at(mask, coords, labels, 1))


def test_empty_and_tiny_masks(settings):
    assert generate_prompts(np.zeros((H, W), np.uint8), settings) == (None, None)
    tiny = np.zeros((H, W), np.uint8)
    tiny[10:13, 10:13] = 1                         # far below cascade_min_region_fraction
    assert generate_prompts(tiny, settings) == (None, None)


def test_missing_setting_is_reported(settings):
    del settings["cascade_erosion_fraction"]
    with pytest.raises(KeyError):
        generate_prompts(_river_east_west(), settings)


# ----------------------------------------------------------------------------------------------------------------------
def test_degrade_keeps_size_and_largest_region(settings):
    mask = np.zeros((H, W), np.uint8)
    cv2.rectangle(mask, (100, 300), (1500, 900), 1, -1)      # main channel
    cv2.rectangle(mask, (1700, 100), (1800, 200), 1, -1)     # small side pool
    out = degrade_mask(mask, dict(settings, cascade_degrade_drop_probability=1.0), random.Random(0))
    assert out.shape == mask.shape and out.dtype == np.uint8
    assert out[600, 800] == 1                                # main channel kept
    assert out[150:160, 1740:1760].sum() == 0                # side pool dropped


def test_degrade_changes_mask_but_stays_close(settings):
    mask = _river_bend()
    out = degrade_mask(mask, settings, random.Random(3))
    inter = np.logical_and(mask, out).sum()
    union = np.logical_or(mask, out).sum()
    assert 0.5 < inter / union < 1.0


def test_degrade_needs_rng(settings):
    with pytest.raises(ValueError):
        degrade_mask(_river_bend(), settings, None)


def test_prompts_from_degraded_mask(settings):
    """The training path: degrade, then prompt. Positives still land on the true water."""
    mask = _river_east_west()
    rng = random.Random(5)
    for _ in range(5):
        coords, labels = generate_prompts(degrade_mask(mask, settings, rng), settings, rng=rng)
        assert coords is not None
        assert np.mean(_at(mask, coords, labels, 1)) >= 0.75


# ----------------------------------------------------------------------------------------------------------------------
def test_overlap_filter_keeps_target_drops_stray(settings):
    """The cascade's replacement for the blob filter: keep SAM2 regions SegFormer also found."""
    segformer = _river_north_south()
    sam2 = segformer.copy()
    cv2.rectangle(sam2, (100, 100), (200, 200), 1, -1)      # a stray region SegFormer did not find
    out = keep_regions_inside(sam2, segformer, settings["cascade_min_overlap_fraction"])
    assert out[540, 950] == 1 and out[150, 150] == 0


def test_overlap_filter_threshold():
    ref = np.zeros((100, 100), np.uint8)
    ref[:, :50] = 1
    region = np.zeros((100, 100), np.uint8)
    region[40:60, 40:60] = 1                                 # half inside the reference
    assert keep_regions_inside(region, ref, 0.5).any()
    assert not keep_regions_inside(region, ref, 0.6).any()


def test_mask_iou():
    a = np.zeros((10, 10), np.uint8)
    a[:, :5] = 1
    b = np.zeros((10, 10), np.uint8)
    b[:, :10] = 1
    assert mask_iou(a, b) == 0.5
    assert mask_iou(np.zeros((4, 4)), np.zeros((4, 4))) == 1.0

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# cascade_prompts.py

"""
Point prompts for the SegFormer -> SAM2 cascade.

SegFormer finds the target region in each image; SAM2 then refines its
boundary. SAM2 needs point prompts, and this module makes them from a mask:

  generate_prompts(mask, settings)
      Positive points inside the mask and negative points outside it. Points
      are taken from the interior (away from the boundary, using a distance
      transform), so a curved or braided river gets points on water, not on
      the bank. Inference passes no rng and gets the same points every time.

  degrade_mask(mask, settings, rng)
      Used in training only. SAM2 is trained on prompts made from human
      ground-truth masks, but at inference its prompts come from SegFormer
      masks, which are coarser and sometimes miss or grow regions. Degrading
      the ground-truth mask first makes the training prompts look like the
      inference prompts.

Every tuning value comes from the settings dict (see prompt_settings_from_config).
"""

import math
import random

import cv2
import numpy as np

from appcore.ml_core import segformer_sizing


# Settings keys, as stored in site_config.json and in the cascade .torch file.
PROMPT_KEYS = (
    "cascade_num_positive_points",       # max positive points per image
    "cascade_negative_balance",          # negatives = this x number of positives
    "cascade_erosion_fraction",          # min distance from the mask edge, fraction of image diagonal
    "cascade_min_region_fraction",       # regions smaller than this fraction of the image are ignored
    "cascade_point_spacing_fraction",    # min spacing between points, fraction of image diagonal
    "cascade_prompt_work_size",          # longest side (px) the prompt search runs at
)
DEGRADE_KEYS = (
    "cascade_degrade_max_fraction",      # training: max erosion/dilation, fraction of image diagonal
    "cascade_degrade_drop_probability",  # training: chance each smaller region is dropped
    "segformer_input_size",              # training: SegFormer's input size; the mask is reduced to
                                         #   SegFormer's output size for it and enlarged back
)
FILTER_KEYS = (
    "cascade_min_overlap_fraction",      # inference: a SAM2 region is kept when at least this
                                         #   fraction of it lies inside the SegFormer mask
    "cascade_flag_iou",                  # inference: images whose SegFormer and final masks agree
                                         #   below this IoU are listed as flagged images
)
SETTINGS_KEYS = PROMPT_KEYS + DEGRADE_KEYS + FILTER_KEYS


# ======================================================================================================================
# Settings
# ======================================================================================================================
def prompt_settings_from_config(config: dict) -> dict:
    """
    The cascade prompt settings from a site_config dict, with missing values
    taken from ModelConfigManager defaults. The returned dict is what the
    trainer saves in the cascade .torch file and what inference reads back.
    """
    from appcore.dialogs.ML_image_processing.model_config_manager import ModelConfigManager
    config = config or {}
    settings = {}
    for key in SETTINGS_KEYS:
        value = config.get(key)
        if value is None:
            value = ModelConfigManager.get_default(key)
        if value is None:
            raise KeyError(f"No value or default for cascade setting '{key}'.")
        settings[key] = value
    return settings


def _check_settings(settings: dict, keys):
    missing = [k for k in keys if k not in settings or settings[k] is None]
    if missing:
        raise KeyError(f"Cascade settings missing: {', '.join(missing)}")


# ======================================================================================================================
# Helpers
# ======================================================================================================================
def _binary(mask) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


def _work_scale(h: int, w: int, work_size: int) -> float:
    """Scale factor that brings the longest side down to work_size (never enlarges)."""
    longest = max(h, w)
    return min(1.0, float(work_size) / float(longest)) if longest > 0 else 1.0


def _resize_mask(mask: np.ndarray, scale: float) -> np.ndarray:
    """Area-averaged resize of a 0/1 mask; a pixel stays target when at least half of it was target."""
    if scale >= 1.0:
        return mask
    h, w = mask.shape
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return (cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)


def _remove_small_regions(mask: np.ndarray, min_area_px: float) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for lbl in range(1, n):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area_px:
            keep[labels == lbl] = 1
    return keep


def _pick_points(dist: np.ndarray, region: np.ndarray, count: int, min_depth: float,
                 spacing: float, rng) -> list:
    """
    Up to `count` points inside `region`, each at least `spacing` from the others.

    Candidates are pixels at least `min_depth` from the region edge. With no
    rng the deepest candidates are taken first (same points every call); with
    an rng the candidates are visited in random order (a new draw every call).
    If no pixel is that deep (a thin region such as a staff gage), the single
    deepest pixel of the region is used, so every kept region gets a point.
    """
    if count <= 0:
        return []
    region_dist = np.where(region > 0, dist, 0.0)
    candidates = region_dist >= max(min_depth, 1e-6)
    # Points closer than `spacing` are never both chosen, so testing every pixel
    # is wasted work: test a grid at half the spacing instead.
    stride = max(1, int(spacing // 2))
    if stride > 1:
        grid = np.zeros_like(candidates)
        grid[::stride, ::stride] = True
        if (candidates & grid).any():
            candidates &= grid
    ys, xs = np.nonzero(candidates)
    if xs.size == 0:
        y, x = np.unravel_index(int(np.argmax(region_dist)), region_dist.shape)
        return [(float(x), float(y))] if region_dist[y, x] > 0 else []

    if rng is None:
        order = np.argsort(-region_dist[ys, xs], kind="stable")
    else:
        order = np.arange(xs.size)
        rng.shuffle(order)

    chosen = []
    spacing_sq = spacing * spacing
    for idx in order:
        x, y = float(xs[idx]), float(ys[idx])
        if all((x - cx) ** 2 + (y - cy) ** 2 >= spacing_sq for cx, cy in chosen):
            chosen.append((x, y))
            if len(chosen) >= count:
                break
    return chosen


def _allocate(areas: list, total: int) -> list:
    """Split `total` points over regions in proportion to area, at least one each, largest first."""
    if not areas or total <= 0:
        return [0] * len(areas)
    order = sorted(range(len(areas)), key=lambda i: -areas[i])
    counts = [0] * len(areas)
    for i in order[:total]:                      # one point for each of the largest regions
        counts[i] = 1
    remaining = total - sum(counts)
    funded = [i for i in order if counts[i] > 0]
    area_sum = float(sum(areas[i] for i in funded)) or 1.0
    extra = [int(math.floor(remaining * areas[i] / area_sum)) for i in funded]
    for i, e in zip(funded, extra):
        counts[i] += e
    leftover = remaining - sum(extra)
    for i in funded[:leftover]:                  # rounding remainder to the largest regions
        counts[i] += 1
    return counts


# ======================================================================================================================
# Prompt generation (training and inference)
# ======================================================================================================================
def generate_prompts(mask, settings: dict, rng=None):
    """
    Point prompts for one image from a target mask.

    mask     : HxW array, nonzero = target (a SegFormer mask at inference,
               a degraded ground-truth mask in training)
    settings : dict with the cascade_* keys (prompt_settings_from_config)
    rng      : None at inference (same points every time);
               a random.Random in training (a new draw every epoch)

    Returns (coords float32 [N,2] as x,y in the mask's pixel space,
             labels int64 [N], 1 = positive, 0 = negative),
    or (None, None) when the mask has no region large enough to prompt.
    """
    _check_settings(settings, PROMPT_KEYS)
    m = _binary(mask)
    h, w = m.shape
    if h == 0 or w == 0 or not m.any():
        return None, None

    scale = _work_scale(h, w, int(settings["cascade_prompt_work_size"]))
    mw = _resize_mask(m, scale)
    wh, ww = mw.shape
    diag = math.hypot(wh, ww)

    min_area = float(settings["cascade_min_region_fraction"]) * wh * ww
    depth = float(settings["cascade_erosion_fraction"]) * diag
    spacing = float(settings["cascade_point_spacing_fraction"]) * diag
    n_pos = int(settings["cascade_num_positive_points"])
    n_neg_per_pos = int(settings["cascade_negative_balance"])

    target = _remove_small_regions(mw, min_area)
    if not target.any():
        return None, None

    # Positives: interior of each target region, points shared by area.
    dist_in = cv2.distanceTransform(target, cv2.DIST_L2, 5)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(target, connectivity=8)
    region_ids = list(range(1, n_lbl))
    counts = _allocate([int(stats[r, cv2.CC_STAT_AREA]) for r in region_ids], n_pos)
    positives = []
    for r, c in zip(region_ids, counts):
        positives += _pick_points(dist_in, (labels == r).astype(np.uint8), c, depth, spacing, rng)
    if not positives:
        return None, None

    # Negatives: interior of the background, the same distance from the edge.
    background = (1 - target).astype(np.uint8)
    background = _remove_small_regions(background, min_area)
    negatives = []
    if background.any() and n_neg_per_pos > 0:
        dist_out = cv2.distanceTransform(background, cv2.DIST_L2, 5)
        negatives = _pick_points(dist_out, background, len(positives) * n_neg_per_pos,
                                 depth, spacing, rng)

    pts = positives + negatives
    coords = np.asarray(pts, dtype=np.float32) / np.float32(scale)
    coords[:, 0] = np.clip(coords[:, 0], 0, w - 1)
    coords[:, 1] = np.clip(coords[:, 1], 0, h - 1)
    labels_out = np.asarray([1] * len(positives) + [0] * len(negatives), dtype=np.int64)
    return coords, labels_out


# ======================================================================================================================
# Mask degradation (training only)
# ======================================================================================================================
def degrade_mask(mask, settings: dict, rng: random.Random) -> np.ndarray:
    """
    A ground-truth mask made to look like a SegFormer prediction:
      1. smaller regions are dropped at random (SegFormer misses some; the
         largest region is always kept),
      2. the mask is reduced to the size SegFormer predicts at for this image
         (segformer_sizing.output_size of segformer_input_size) and enlarged
         back (SegFormer's coarse output resolution softens the boundary),
      3. the whole mask is eroded or dilated by a random amount up to
         cascade_degrade_max_fraction of the image diagonal (SegFormer
         under- or over-segments).
    Returns an HxW uint8 mask (0/1) the size of the input.
    """
    _check_settings(settings, DEGRADE_KEYS)
    if rng is None:
        raise ValueError("degrade_mask needs an rng; it is used in training only.")
    m = _binary(mask)
    h, w = m.shape
    if not m.any():
        return m

    # 1. Drop smaller regions.
    p_drop = float(settings["cascade_degrade_drop_probability"])
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n_lbl > 2 and p_drop > 0:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        for r in range(1, n_lbl):
            if r != largest and rng.random() < p_drop:
                m[labels == r] = 0

    # 2. Coarse resolution.
    cw, ch = segformer_sizing.output_size(w, h, int(settings["segformer_input_size"]))
    if cw < w or ch < h:
        small = cv2.resize(m.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
        m = (cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5).astype(np.uint8)

    # 3. Random erosion or dilation.
    max_px = float(settings["cascade_degrade_max_fraction"]) * math.hypot(h, w)
    k = int(round(rng.uniform(0.0, max_px)))
    if k > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        grown = rng.random() < 0.5          # erode or dilate with equal chance
        m = cv2.dilate(m, kernel) if grown else cv2.erode(m, kernel)
    return m.astype(np.uint8)


# ======================================================================================================================
# Region filter (inference)
# ======================================================================================================================
def keep_regions_inside(mask, reference, min_overlap_fraction: float) -> np.ndarray:
    """
    The regions of `mask` (8-connected) of which at least min_overlap_fraction
    lies inside `reference`. The cascade uses it in place of the position-based
    blob filter: a SAM2 region is kept when SegFormer also found the target
    there, wherever it is in the frame.
    """
    m = _binary(mask)
    ref = _binary(reference)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n_lbl <= 1:
        return m
    inside = np.bincount(labels[ref > 0].ravel(), minlength=n_lbl)
    keep = np.zeros(n_lbl, dtype=bool)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep[1:] = inside[1:] >= float(min_overlap_fraction) * areas[1:]
    return keep[labels].astype(np.uint8)


def mask_iou(a, b) -> float:
    """IoU of two masks; 1.0 when both are empty."""
    a, b = _binary(a) > 0, _binary(b) > 0
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum()) / float(union)

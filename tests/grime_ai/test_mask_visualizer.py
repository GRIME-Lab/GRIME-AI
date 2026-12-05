#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Mask Viewer drawing: decoding COCO polygons and RLE masks, mask centroids, and the overlay, border and
corner-marker drawings, on masks whose centroid is known."""
import numpy as np
import pycocotools.mask as maskutils
import pytest

from GRIME_AI.dialogs.ML_image_processing.mask_visualizer import MaskVisualizer

H, W = 50, 60
SQUARE = [10, 10, 30, 10, 30, 30, 10, 30]          # x 10-30, y 10-30: centroid (20, 20)


@pytest.fixture
def v():
    return MaskVisualizer(category_color_fn=lambda cid: (0, 0, 255))


def rle(mask, compressed=True):
    r = maskutils.encode(np.asfortranarray(mask.astype(np.uint8)))
    r["counts"] = r["counts"].decode("ascii")               # as read from a JSON file
    return r


def box_mask(y0, y1, x0, x1):
    m = np.zeros((H, W), np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


def test_default_colors_are_stable_per_category():
    a, b = MaskVisualizer(), MaskVisualizer()
    assert a.category_color(3) == b.category_color(3) and len(a.category_color(3)) == 3


def test_polygons_from_seg(v):
    assert v._polygons_from_seg(SQUARE) == [SQUARE]
    assert v._polygons_from_seg([SQUARE, SQUARE]) == [SQUARE, SQUARE]
    assert v._polygons_from_seg([]) == [] and v._polygons_from_seg({"counts": ""}) == []


def test_decode_polygon_and_cache(v):
    ann = {"segmentation": [SQUARE]}
    m = v._decode_mask(ann, H, W)
    assert m.shape == (H, W) and m[20, 20] == 1 and m[5, 5] == 0
    assert ann[f"_decoded_mask_{H}x{W}"] is m
    assert v._decode_mask(ann, H, W) is m


def test_decode_without_cache(v):
    viz = MaskVisualizer(enable_cache=False)
    ann = {"segmentation": [SQUARE]}
    viz._decode_mask(ann, H, W)
    assert list(ann) == ["segmentation"]


def test_decode_compressed_and_uncompressed_rle(v):
    m = box_mask(5, 15, 20, 40)
    assert np.array_equal(v._decode_mask({"segmentation": rle(m)}, H, W), m)
    # Uncompressed RLE: column-major run lengths, starting with background.
    counts = [5 * H + 10, 5, H * W - 5 * H - 15]          # rows 10-14 of column 5
    out = v._decode_mask({"segmentation": {"counts": counts, "size": [H, W]}}, H, W)
    assert out.sum() == 5 and out[10:15, 5].all()


def test_decode_bad_input(v):
    assert v._decode_mask({"segmentation": None}, H, W) is None
    assert v._decode_mask({"segmentation": [["a", "b"]]}, H, W).sum() == 0


@pytest.mark.parametrize("seg", [SQUARE, [SQUARE], [list(reversed([10, 10, 30, 10, 30, 30, 10, 30]))]])
def test_polygon_centroid(v, seg):
    cx, cy = v.compute_mask_centroid({"segmentation": seg}, H, W)
    assert (cx, cy) == pytest.approx((20, 20))


def test_centroid_of_two_polygons_is_area_weighted(v):
    small = [0, 0, 10, 0, 10, 10, 0, 10]                 # area 100, centroid (5, 5)
    big = [40, 20, 40, 40, 60, 40, 60, 20]               # area 400 (clockwise), centroid (50, 30), clipped to 59
    cx, cy = v.compute_mask_centroid({"segmentation": [small, big]}, H, W)
    big_area, big_cx = 20 * 19, 49.5
    assert cx == pytest.approx((5 * 100 + big_cx * big_area) / (100 + big_area))
    assert cy == pytest.approx((5 * 100 + 30 * big_area) / (100 + big_area))


def test_centroid_of_degenerate_polygon_uses_its_points(v):
    line = [10, 10, 20, 10, 30, 10]                       # zero area
    assert v.compute_mask_centroid({"segmentation": [line]}, H, W) == pytest.approx((20, 10))


def test_rle_centroid(v):
    ann = {"segmentation": rle(box_mask(10, 20, 30, 50))}
    assert v.compute_mask_centroid(ann, H, W) == pytest.approx((39.5, 14.5))
    assert v.compute_mask_centroid({"segmentation": rle(np.zeros((H, W)))}, H, W) == (None, None)
    assert v.compute_mask_centroid({}, H, W) == (None, None)


# ----------------------------------------------------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------------------------------------------------
def blank():
    return np.zeros((H, W, 3), np.uint8)


def filled(img, y0, y1, x0, x1):
    """Fraction of the box drawn in the category color, half-blended over black (labels cover the rest)."""
    return float(np.all(img[y0:y1, x0:x1] == (0, 0, 128), axis=2).mean())


BIG_H, BIG_W = 200, 240
BIG_SQUARE = [40, 40, 120, 40, 120, 120, 40, 120]


def big_rle_box():
    m = np.zeros((BIG_H, BIG_W), np.uint8)
    m[140:190, 150:230] = 1
    return rle(m)


def test_overlay_all_masks_fills_each_annotation(v):
    anns = [{"segmentation": [BIG_SQUARE], "category_id": 1}, {"segmentation": big_rle_box(), "category_id": 2}]
    img = np.zeros((BIG_H, BIG_W, 3), np.uint8)
    out = v.overlay_all_masks(img, anns)
    assert out.shape == img.shape and not img.any()           # input unchanged
    assert filled(out, 40, 121, 40, 121) > 0.8 and filled(out, 140, 150, 200, 230) > 0.8
    assert filled(out, 125, 135, 20, 130) == 0


def test_overlay_single_mask(v):
    out = v.overlay_single_mask(np.zeros((BIG_H, BIG_W, 3), np.uint8), {"segmentation": big_rle_box()})
    assert filled(out, 140, 150, 200, 230) > 0.8 and filled(out, 40, 121, 40, 121) == 0
    out = v.overlay_single_mask(np.zeros((BIG_H, BIG_W, 3), np.uint8), {"segmentation": [BIG_SQUARE]})
    assert filled(out, 40, 121, 40, 121) > 0.8


def test_draw_mask_border(v):
    img = blank()
    out = v.draw_mask_border(img, {"segmentation": [SQUARE]}, color=(9, 9, 9), thickness=1, draw_inplace=False)
    assert not img.any() and tuple(out[10, 20]) != (0, 0, 0) and tuple(out[20, 20]) == (0, 0, 0)
    out = v.draw_mask_border(blank(), {"segmentation": rle(box_mask(10, 20, 10, 20))}, thickness=1)
    assert out[10, 15].any() and not out[15, 15].any()


def test_draw_centroid_and_corner_markers(v):
    img = blank()
    assert v.draw_centroid(img, None, 5) is img and not img.any()
    v.draw_centroid(img, 58.0, 1.0, label="c")             # near the corner: label kept inside the image
    assert img.any()
    marked = v.draw_corner_markers(blank(), draw_labels=False)
    assert marked[8, 8].any() and marked[H - 9, W - 9].any()

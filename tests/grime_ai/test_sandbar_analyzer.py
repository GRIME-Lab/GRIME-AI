#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Sandbar Analyzer: image/mask pairing, internal edges inside the eroded mask, edge statistics and the overlay
images, on a synthetic sandbar with one known internal edge."""
import os

import cv2
import numpy as np
import pytest

from GRIME_AI.Sandbar_Analyzer import Sandbar_Analyzer, _SandbarEdgeSettings

H, W = 80, 120


def make_pair(folder, name="bar", mask_scale=1):
    """A bright rectangle (the bar) on dark water, with one internal edge: the bar's right half is darker."""
    img = np.full((H, W, 3), 40, np.uint8)
    img[20:60, 20:100] = 200
    img[20:60, 60:100] = 120
    mask = np.zeros((H, W), np.uint8)
    mask[20:60, 20:100] = 255
    if mask_scale != 1:
        mask = cv2.resize(mask, (W // mask_scale, H // mask_scale), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(folder / f"{name}.jpg"), img)
    cv2.imwrite(str(folder / f"{name}_mask.png"), mask)
    return str(folder / f"{name}.jpg"), str(folder / f"{name}_mask.png")


def test_settings_adapter():
    s = _SandbarEdgeSettings("25", 150.0, canny_kernel=5)
    assert (s.getCannyThresholdLow(), s.getCannyThresholdHigh(), s.getCannyKernel()) == (25, 150, 5)


def test_generate_file_pairs(tmp_path):
    make_pair(tmp_path, "a")
    make_pair(tmp_path, "b")
    (tmp_path / "c.jpg").write_bytes(b"")                 # no mask
    (tmp_path / "a_overlay.jpg").write_bytes(b"")
    (tmp_path / "d_mask.png").write_bytes(b"")            # no image
    pairs = Sandbar_Analyzer.generate_file_pairs(str(tmp_path))
    assert sorted((os.path.basename(p[0]), os.path.basename(p[1])) for p in pairs) == \
        [("a.jpg", "a_mask.png"), ("b.jpg", "b_mask.png")]


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="image"):
        Sandbar_Analyzer(str(tmp_path / "x.jpg"), str(tmp_path / "x_mask.png")).load_data()
    img, _ = make_pair(tmp_path)
    with pytest.raises(FileNotFoundError, match="mask"):
        Sandbar_Analyzer(img, str(tmp_path / "none.png")).load_data()


def test_small_mask_is_resized_to_the_image(tmp_path):
    a = Sandbar_Analyzer(*make_pair(tmp_path, mask_scale=2))
    a.load_data()
    assert a.mask_bin.shape == (H, W) and set(np.unique(a.mask_bin)) == {0, 255}


@pytest.mark.parametrize("operator", Sandbar_Analyzer.OPERATORS)
def test_internal_edge_found_and_mask_boundary_excluded(tmp_path, operator):
    a = Sandbar_Analyzer(*make_pair(tmp_path))
    stats = a.run(operator=operator, canny_low=20, canny_high=60, blur_ksize=0, erode_px=4)
    cols = np.nonzero(a.edges)[1]
    assert cols.size, "the internal edge was not found"
    assert cols.min() >= 55 and cols.max() <= 64              # only the edge at column 60
    assert not a.edges[:, :24].any() and not a.edges[:, 96:].any()
    assert stats["roi_pixels"] == int(np.count_nonzero(a.mask_eroded))
    assert stats["edge_pixels"] == int(np.count_nonzero(a.edges))
    assert stats["edge_density"] == pytest.approx(stats["edge_pixels"] / stats["roi_pixels"])
    assert stats["mean_gradient"] > 0


def test_no_erosion_keeps_the_mask_boundary(tmp_path):
    a = Sandbar_Analyzer(*make_pair(tmp_path))
    a.run(operator="canny", canny_low=20, canny_high=60, blur_ksize=0, erode_px=0)
    assert a.edges[:, 18:24].any()


def test_flat_region_has_no_edges(tmp_path):
    img = np.full((H, W, 3), 90, np.uint8)
    mask = np.zeros((H, W), np.uint8)
    mask[10:70, 10:110] = 255
    cv2.imwrite(str(tmp_path / "f.jpg"), img)
    cv2.imwrite(str(tmp_path / "f_mask.png"), mask)
    stats = Sandbar_Analyzer(str(tmp_path / "f.jpg"), str(tmp_path / "f_mask.png")).run(operator="sobel")
    assert stats["edge_pixels"] == 0 and stats["edge_density"] == 0.0


def test_empty_mask_gives_zero_stats(tmp_path):
    cv2.imwrite(str(tmp_path / "e.jpg"), np.full((H, W, 3), 90, np.uint8))
    cv2.imwrite(str(tmp_path / "e_mask.png"), np.zeros((H, W), np.uint8))
    stats = Sandbar_Analyzer(str(tmp_path / "e.jpg"), str(tmp_path / "e_mask.png")).run()
    assert stats == {"roi_pixels": 0, "edge_pixels": 0, "edge_density": 0.0, "mean_gradient": 0.0}


def test_unknown_operator(tmp_path):
    with pytest.raises(ValueError, match="Unknown operator"):
        Sandbar_Analyzer(*make_pair(tmp_path)).run(operator="roberts")


def test_overlay_dims_outside_and_marks_edges_yellow(tmp_path):
    a = Sandbar_Analyzer(*make_pair(tmp_path))
    a.run(operator="canny", canny_low=20, canny_high=60, blur_ksize=0)
    o = a.edge_overlay_rgb
    assert tuple(o[5, 5]) == (14, 14, 14)                  # 40 * 0.35, outside the bar
    ys, xs = np.nonzero(a.edges)
    assert tuple(o[ys[0], xs[0]]) == (255, 255, 0)


def test_fit_to_pads_and_crops():
    a = np.ones((2, 2), np.uint8)
    np.testing.assert_array_equal(Sandbar_Analyzer._fit_to(a, 4, 4)[1:3, 1:3], a)
    assert Sandbar_Analyzer._fit_to(np.ones((6, 6)), 4, 4).shape == (4, 4)


def test_poc_composite(tmp_path):
    a = Sandbar_Analyzer(*make_pair(tmp_path))
    with pytest.raises(RuntimeError, match="run"):
        a.build_poc_composite()
    a.run(operator="canny", canny_low=20, canny_high=60, blur_ksize=0)
    rgb = a.build_poc_composite(method="kmeans", clusters=2)
    assert rgb.shape == (H, W, 3) and a.cluster_result is not None
    assert tuple(rgb[20, 50]) == (255, 0, 0)                 # red mask boundary along the top of the bar
    rgb = a.build_poc_composite(method="kmeans", clusters=2, outline_mode="dominant")
    assert rgb is a.poc_composite_rgb

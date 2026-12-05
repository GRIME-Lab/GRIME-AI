#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""SAM2 mask drawing helpers and mask-to-polygon conversion, on masks with known outlines and holes."""
import cv2
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from GRIME_AI.utils.Visualization import mask_to_polygon, show_box, show_mask, show_masks, show_points  # noqa: E402


def square_with_hole():
    m = np.zeros((60, 60), np.uint8)
    m[10:50, 10:50] = 1
    m[25:35, 25:35] = 0
    return m


def test_polygon_of_a_square():
    m = np.zeros((40, 40), np.uint8)
    m[5:25, 10:30] = 1
    [poly] = mask_to_polygon(m)
    pts = np.array(poly).reshape(-1, 2)
    assert (pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()) == (10, 29, 5, 24)


def test_holes_are_kept_with_reversed_point_order():
    polys = mask_to_polygon(square_with_hole())
    assert len(polys) == 2
    areas = sorted(cv2.contourArea(np.array(p, np.int32).reshape(-1, 1, 2)) for p in polys)
    assert areas[0] < areas[1] / 4            # the 10 x 10 hole inside the 40 x 40 square


def test_small_or_empty_regions_are_dropped():
    m = np.zeros((40, 40), np.uint8)
    m[2:5, 2:5] = 1                       # area 4 after contour tracing, below the 50-pixel minimum
    assert mask_to_polygon(m) == [] and mask_to_polygon(np.zeros((10, 10))) == []
    assert len(mask_to_polygon(m, min_contour_area=1)) == 1


@pytest.mark.parametrize("random_color, borders", [(False, True), (True, False)])
def test_show_mask(random_color, borders):
    fig, ax = plt.subplots()
    show_mask(square_with_hole().astype(bool), ax, random_color=random_color, borders=borders)
    rgba = ax.images[0].get_array()
    assert rgba.shape == (60, 60, 4) and rgba[0, 0, 3] == 0 and rgba[15, 15, 3] > 0
    plt.close(fig)


def test_points_and_box():
    fig, ax = plt.subplots()
    show_points(np.array([[1, 2], [3, 4], [5, 6]]), np.array([1, 0, 1]), ax)
    show_box([10, 20, 30, 60], ax)
    assert [len(c.get_offsets()) for c in ax.collections] == [2, 1]
    rect = ax.patches[0]
    assert (rect.get_x(), rect.get_y(), rect.get_width(), rect.get_height()) == (10, 20, 20, 40)
    plt.close(fig)


def test_show_masks_saves_the_picture(tmp_path):
    image = np.zeros((60, 60, 3), np.uint8)
    show_masks(str(tmp_path), "a.png", image, square_with_hole(), [0.9],
               point_coords=np.array([[30, 30]]), input_labels=np.array([1]), box_coords=[10, 10, 50, 50])
    assert (tmp_path / "images" / "a.png").is_file() and plt.get_fignums() == []

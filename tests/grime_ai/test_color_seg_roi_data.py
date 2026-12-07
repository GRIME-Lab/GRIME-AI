#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/color_segmentation/color_seg_roi_data.py: one color-segmentation ROI. Its stored values, scaling a
rectangle or polygon drawn on screen to image pixels, and the pixels inside it (rectangle, polygon, clipped at the
image edge, empty or outside the image, gray or color).
"""
import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5.QtCore import QPoint, QRect, QSize  # noqa: E402

from GRIME_AI.dialogs.color_segmentation.color_seg_roi_data import ROIShape, roiData, roi_patch_and_mask  # noqa: E402


def test_stored_values():
    r = roiData()
    assert (r.getROIName(), r.getROIShape(), r.getDisplayPolygon(), r.getImagePolygon()) == \
        ("", ROIShape.RECTANGLE, [], [])
    r.setTrainingImageName("a.jpg")
    r.setNumColorClusters(4)
    r.setROIName("Water")
    r.setDisplayROI(QRect(1, 2, 3, 4))
    r.setImageROI(QRect(5, 6, 7, 8))
    r.setROIShape(ROIShape.POLYGON)
    r.setDisplayPolygon((QPoint(1, 1), QPoint(2, 2)))
    r.setImagePolygon((QPoint(3, 3),))
    r.setClusterCenters([[1, 2, 3]], [0.5])
    r.setHSVClusterCenters([[4, 5, 6]], [0.25])
    assert (r.getTrainingImageName(), r.getNumColorClusters(), r.getROIName()) == ("a.jpg", 4, "Water")
    assert (r.getDisplayROI(), r.getImageROI(), r.getROIShape()) == (QRect(1, 2, 3, 4), QRect(5, 6, 7, 8),
                                                                     ROIShape.POLYGON)
    assert r.getDisplayPolygon() == [QPoint(1, 1), QPoint(2, 2)] and r.getImagePolygon() == [QPoint(3, 3)]
    assert r.getClusterCenters() == ([[1, 2, 3]], [0.5]) and r.getHSVClusterCenters() == ([[4, 5, 6]], [0.25])


def test_screen_roi_scaled_to_image():
    r = roiData()
    r.setImageSize(QSize(400, 200))
    r.setDisplaySize(QSize(200, 100))
    r.setDisplayROI(QRect(10, 20, 30, 40))
    r.calcROI()
    assert r.getImageROI() == QRect(20, 40, 60, 80) and r.getImagePolygon() == []
    r.setDisplayPolygon([QPoint(5, 5), QPoint(50, 5), QPoint(50, 25)])
    r.calcROI()
    assert r.getImagePolygon() == [QPoint(10, 10), QPoint(100, 10), QPoint(100, 50)]


def test_extract_rectangle():
    image = np.arange(100).reshape(10, 10)
    assert roiData().extractROI(QRect(2, 3, 4, 2), image).tolist() == [[32, 33, 34, 35], [42, 43, 44, 45]]


def test_rectangle_pixels():
    image = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)
    r = roiData()
    r.setImageROI(QRect(2, 3, 4, 2))
    patch, mask = r.patchAndMask(image)
    assert patch.shape == (2, 4, 3) and mask.all()
    assert r.insidePixels(image).shape == (8, 1, 3)


def test_polygon_pixels():
    image = np.zeros((20, 20), np.uint8)
    r = roiData()
    r.setROIShape(ROIShape.FREEFORM)
    r.setImagePolygon([QPoint(0, 0), QPoint(9, 0), QPoint(0, 9)])
    r.setImageROI(QRect(0, 0, 20, 20))                     # ignored: the polygon is the ROI
    patch, mask = r.patchAndMask(image)
    assert patch.shape == (10, 10) and mask[0, 0] and not mask[9, 9]
    assert r.insidePixels(image).shape == (int(mask.sum()), 1)


def test_polygon_with_too_few_points_uses_the_rectangle():
    r = roiData()
    r.setROIShape(ROIShape.POLYGON)
    r.setImagePolygon([QPoint(0, 0), QPoint(5, 5)])
    r.setImageROI(QRect(1, 1, 3, 3))
    patch, mask = r.patchAndMask(np.zeros((10, 10), np.uint8))
    assert patch.shape == (3, 3) and mask.all()


def test_clipped_at_the_image_edge():
    patch, mask = roi_patch_and_mask(np.zeros((10, 10), np.uint8), (-5, 8, 10, 10))
    assert patch.shape == (2, 5)
    patch, mask = roi_patch_and_mask(np.zeros((10, 10), np.uint8), None, [(8, 8), (15, 8), (8, 15)])
    assert patch.shape == (2, 2) and mask.all()


@pytest.mark.parametrize("rect, polygon", [((20, 20, 5, 5), None), ((0, 0, 0, 4), None),
                                           (None, [(20, 20), (25, 20), (20, 25)])])
def test_outside_or_empty(rect, polygon):
    assert roi_patch_and_mask(np.zeros((10, 10), np.uint8), rect, polygon) == (None, None)
    r = roiData()
    if polygon:
        r.setROIShape(ROIShape.POLYGON)
        r.setImagePolygon([QPoint(*p) for p in polygon])
    else:
        r.setImageROI(QRect(*rect))
    assert r.insidePixels(np.zeros((10, 10), np.uint8)) is None

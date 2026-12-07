#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""App_QLabel.py: the main image label. Color segmentation regions (rectangles dragged, polygons clicked and closed
by right-click or double-click, free-form outlines traced), mask polygons (kept when added, filled when asked, in the
chosen color), the composite slice (moved, resized, clamped to the image, converted to image columns), the hover
text, and painting in each mode.

Runs offscreen with mouse events sent to the label.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402
from PyQt5.QtCore import QPoint, QRect, Qt  # noqa: E402

import GRIME_AI.App_QLabel as aq  # noqa: E402
from GRIME_AI.QLabel_drawing_modes import DrawingMode  # noqa: E402
from GRIME_AI.dialogs.color_segmentation.color_seg_roi_data import ROIShape, roiData  # noqa: E402

RED = QtGui.QColor(Qt.red)


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def make(qapp):
    made = []

    def build(mode=DrawingMode.OFF, shape=ROIShape.RECTANGLE, size=(200, 100), image=None):
        lbl = aq.App_QLabel()
        lbl.resize(*size)
        if image:
            pm = QtGui.QPixmap(*image)
            pm.fill(Qt.white)
            lbl.setPixmap(pm)
        lbl.setDrawingMode(mode)
        lbl.setROIShape(shape)
        lbl.show()
        QtWidgets.QApplication.processEvents()
        made.append(lbl)
        return lbl

    yield build
    for lbl in made:
        lbl.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def mouse(lbl, kind, pos, button=Qt.LeftButton):
    types = {"press": QtCore.QEvent.MouseButtonPress, "release": QtCore.QEvent.MouseButtonRelease,
             "move": QtCore.QEvent.MouseMove, "double": QtCore.QEvent.MouseButtonDblClick}
    buttons = Qt.NoButton if kind == "release" else button
    event = QtGui.QMouseEvent(types[kind], QtCore.QPointF(*pos), Qt.NoButton if kind == "move" else button,
                              buttons, Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(lbl, event)


def drag(lbl, start, end, button=Qt.LeftButton):
    mouse(lbl, "press", start, button)
    mouse(lbl, "move", end, button)
    mouse(lbl, "release", end, button)


def pixel(lbl, x, y):
    return lbl.grab().toImage().pixelColor(x, y)


# ---------------------------------------------------------------------------------------------------------------------
# Color segmentation regions
# ---------------------------------------------------------------------------------------------------------------------
def test_rectangle_region(make):
    lbl = make(DrawingMode.COLOR_SEGMENTATION)
    mouse(lbl, "press", (120, 60))
    mouse(lbl, "move", (20, 10))
    assert lbl.getROI() == QRect(20, 10, 100, 50) and pixel(lbl, 70, 10) == RED      # rubber band
    mouse(lbl, "release", (20, 10))
    assert lbl.savedROIs == [QRect(20, 10, 100, 50)] and lbl.getROI() == QRect(20, 10, 100, 50)
    assert pixel(lbl, 70, 10) == RED and not lbl.flag
    lbl.clearROIs()
    assert lbl.savedROIs == [] and lbl.getROI() is None


def test_release_without_a_region(make):
    lbl = make(DrawingMode.COLOR_SEGMENTATION)
    mouse(lbl, "release", (5, 5))
    assert lbl.savedROIs == []


def test_polygon_region(make):
    lbl = make(DrawingMode.COLOR_SEGMENTATION, ROIShape.POLYGON)
    for pos in ((10, 10), (90, 10), (90, 80)):
        mouse(lbl, "press", pos)
        mouse(lbl, "release", pos)
    assert lbl.points.count() == 3 and pixel(lbl, 50, 10) == RED
    mouse(lbl, "press", (5, 5), Qt.RightButton)
    assert lbl.getColorSegPolygons() == [[(10, 10), (90, 10), (90, 80)]]
    assert lbl.getLastColorSegPolygon() == [(10, 10), (90, 10), (90, 80)] and lbl.points.count() == 0
    assert pixel(lbl, 50, 10) == RED                                                  # closed polygons stay drawn


def test_polygon_closed_by_double_click(make):
    lbl = make(DrawingMode.COLOR_SEGMENTATION, ROIShape.POLYGON)
    for pos in ((10, 10), (90, 10)):
        mouse(lbl, "press", pos)
    mouse(lbl, "double", (90, 10))
    assert lbl.getColorSegPolygons() == []                    # two points: not yet a polygon
    mouse(lbl, "press", (90, 80))
    mouse(lbl, "double", (90, 80))
    assert len(lbl.getColorSegPolygons()) == 1


def test_polygon_with_two_points_is_dropped(make):
    lbl = make(DrawingMode.COLOR_SEGMENTATION, ROIShape.POLYGON)
    mouse(lbl, "press", (10, 10))
    mouse(lbl, "press", (50, 50))
    mouse(lbl, "press", (0, 0), Qt.RightButton)
    assert lbl.getColorSegPolygons() == [] and lbl.getLastColorSegPolygon() is None


def test_freeform_region(make):
    lbl = make(DrawingMode.COLOR_SEGMENTATION, ROIShape.FREEFORM)
    mouse(lbl, "press", (10, 10))
    for pos in ((60, 10), (60, 60), (10, 60)):
        mouse(lbl, "move", pos)
    mouse(lbl, "release", (10, 60))
    assert lbl.getColorSegPolygons() == [[(10, 10), (60, 10), (60, 60), (10, 60)]]
    lbl.clearColorSegPolygons()
    assert lbl.getColorSegPolygons() == [] and lbl.getLastColorSegPolygon() is None


def test_switching_shape_drops_a_half_drawn_one(make):
    lbl = make(DrawingMode.COLOR_SEGMENTATION, ROIShape.POLYGON)
    mouse(lbl, "press", (10, 10))
    lbl.setROIShape(ROIShape.RECTANGLE)
    assert lbl.points.count() == 0 and lbl.getROIShape() == ROIShape.RECTANGLE and not lbl.flag


def test_regions_from_saved_rois(make):
    lbl = make(DrawingMode.COLOR_SEGMENTATION)
    rect, poly = roiData(), roiData()
    rect.setDisplayROI(QRect(5, 5, 20, 20))
    poly.setROIShape(ROIShape.POLYGON)
    poly.setDisplayPolygon([QPoint(50, 5), QPoint(90, 5), QPoint(90, 40)])
    empty = roiData()
    empty.setROIShape(ROIShape.FREEFORM)
    lbl.lastPolygon = "previous"
    lbl.setROIs([rect, poly, empty])
    assert lbl.savedROIs == [QRect(5, 5, 20, 20)] and len(lbl.savedPolygons) == 1 and lbl.lastPolygon is None


# ---------------------------------------------------------------------------------------------------------------------
# Mask polygons
# ---------------------------------------------------------------------------------------------------------------------
def test_mask_polygons_are_kept_when_added(make):
    lbl = make(DrawingMode.MASK)
    for pos in ((10, 10), (60, 10), (60, 60)):
        mouse(lbl, "press", pos)
        mouse(lbl, "release", pos)
    lbl.incrementPolygon()
    for pos in ((100, 10), (150, 10), (150, 60)):
        mouse(lbl, "press", pos)
    lbl.incrementPolygon()
    kept = lbl.getPolygon()
    assert [[(p.x(), p.y()) for p in poly] for poly in kept] == [[(10, 10), (60, 10), (60, 60)],
                                                                [(100, 10), (150, 10), (150, 60)]]
    assert lbl.polygonListCount == 2 and lbl.points.count() == 0


def test_mask_polygons_filled_in_the_chosen_color(make):
    lbl = make(DrawingMode.MASK)
    for pos in ((10, 10), (90, 10), (90, 90), (10, 90)):
        mouse(lbl, "press", pos)
    lbl.incrementPolygon()
    lbl.setBrushColor(QtGui.QColor("orange"))
    assert pixel(lbl, 50, 50) != QtGui.QColor("orange")
    lbl.enablePolygonFill(True)
    assert pixel(lbl, 50, 50) == QtGui.QColor("orange")                                # kept polygon filled
    for pos in ((120, 10), (190, 10), (190, 90)):
        mouse(lbl, "press", pos)
    assert pixel(lbl, 170, 40) == QtGui.QColor("orange")                               # the one being drawn too


def test_reset_mask(make):
    lbl = make(DrawingMode.MASK)
    lbl.resetMask()
    mouse(lbl, "press", (10, 10))
    lbl.resetMask()
    assert lbl.points.count() == 0


# ---------------------------------------------------------------------------------------------------------------------
# Composite slice
# ---------------------------------------------------------------------------------------------------------------------
def slice_label(make):
    lbl = make(DrawingMode.SLICE, size=(300, 100), image=(200, 100))      # drawn 200 wide, 50 px in from the left
    lbl.setOriginalImageShape((400, 800, 3))
    lbl.setSliceWidth(20)
    lbl.setSliceCenter(150)
    return lbl


def test_slice_settings_clamped_to_the_image(make):
    lbl = slice_label(make)
    assert (lbl.getSliceCenter(), lbl.getSliceWidth()) == (150, 20)
    lbl.setSliceCenter(10)
    assert lbl.getSliceCenter() == 60                                     # half the width inside the image
    lbl.setSliceWidth(500)
    assert lbl.getSliceWidth() == 200 and lbl.getSliceCenter() == 150
    lbl.setSliceWidth(1)
    assert lbl.getSliceWidth() == lbl._minSliceWidth


def test_slice_without_an_image(make):
    lbl = make(DrawingMode.SLICE)
    lbl.setSliceCenter(42)
    lbl.setSliceWidth(1)
    assert (lbl.getSliceCenter(), lbl.getSliceWidth()) == (42, lbl._minSliceWidth)
    assert lbl.getSliceRectInOriginal() == QRect()


def test_slice_in_image_columns(make):
    lbl = slice_label(make)
    assert lbl.getSliceRectInOriginal() == QRect(360, 0, 80, 400)
    assert lbl.getSliceCenterInOriginal() == 400 and lbl.getSliceWidthInOriginal() == 80


def test_slice_moved_by_dragging(make):
    lbl = slice_label(make)
    drag(lbl, (150, 50), (180, 50))
    assert lbl.getSliceCenter() == 180 and not lbl._draggingSlice
    drag(lbl, (180, 50), (400, 50))
    assert lbl.getSliceCenter() == 240                                    # stops at the image edge


def test_slice_resized_with_the_right_button(make):
    lbl = slice_label(make)
    drag(lbl, (160, 50), (190, 50), Qt.RightButton)
    assert lbl.getSliceWidth() == 80
    drag(lbl, (190, 50), (290, 50), Qt.RightButton)
    assert lbl.getSliceWidth() == 200                                     # both edges kept on the image
    drag(lbl, (250, 50), (160, 50), Qt.RightButton)
    assert lbl.getSliceWidth() == 20
    lbl.setSliceCenter(80)
    drag(lbl, (90, 50), (200, 50), Qt.RightButton)
    assert lbl.getSliceWidth() == 60 and lbl.getSliceCenter() == 80        # 30 px left of center is the image edge


def test_press_away_from_the_slice(make):
    lbl = slice_label(make)
    drag(lbl, (60, 50), (90, 80))
    assert lbl.getSliceCenter() == 150 and lbl.savedROIs == [QRect(60, 50, 30, 30)]


def test_slice_painted(make):
    lbl = slice_label(make)
    assert pixel(lbl, 150, 50) == RED and pixel(lbl, 140, 50) == QtGui.QColor(Qt.magenta)


def test_resize_keeps_the_slice_place(make):
    lbl = slice_label(make)
    got = []
    lbl.resized.connect(lambda: got.append(1))
    pm = QtGui.QPixmap(400, 200)
    pm.fill(Qt.white)
    lbl.setPixmap(pm)
    lbl.resize(500, 200)
    QtWidgets.QApplication.processEvents()
    assert got and lbl.getSliceCenter() == 50 + 200 and lbl.getSliceWidth() == 40


# ---------------------------------------------------------------------------------------------------------------------
# Hover text and other modes
# ---------------------------------------------------------------------------------------------------------------------
def test_hover_text(make, monkeypatch):
    shown = []
    monkeypatch.setattr(QtWidgets.QToolTip, "showText", lambda pos, text, w=None: shown.append(text))
    lbl = make()
    lbl.tooltipGenerator = lambda: "Image 3 of 9"
    QtWidgets.QApplication.sendEvent(lbl, QtGui.QEnterEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5),
                                                            QtCore.QPointF(5, 5)))
    lbl.tooltipGenerator = lambda: 1 / 0
    QtWidgets.QApplication.sendEvent(lbl, QtGui.QEnterEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5),
                                                            QtCore.QPointF(5, 5)))
    assert shown == ["Image 3 of 9", "Error retrieving tooltip: division by zero"]


def test_nothing_drawn_when_off(make):
    lbl = make(DrawingMode.OFF)
    lbl.savedROIs = [QRect(10, 10, 50, 50)]
    assert pixel(lbl, 30, 10) != RED
    lbl.setDrawingMode(DrawingMode.MASK)
    assert pixel(lbl, 30, 10) == RED                                       # saved rectangles shown in other modes

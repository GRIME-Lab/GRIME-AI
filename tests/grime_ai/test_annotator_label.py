#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""AnnotatorLabel.py: the image label used to draw annotations. Mapping the mouse to image pixels (letterboxed and
clamped), the three modes (box, click polygon, drag outline), shapes too small to keep, the label given to every
shape, painting (finished shapes, the shape being drawn, only drag outlines filled) and the image kept at its own
resolution while the label is resized.

Runs offscreen with mouse events sent to the label.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402
from PyQt5.QtCore import QPoint, Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402

import GRIME_AI.AnnotatorLabel as al  # noqa: E402

GREEN = QtGui.QColor(Qt.green)
WATER = {"id": 2, "name": "Water"}


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def base(w=200, h=100):
    pm = QtGui.QPixmap(w, h)
    pm.fill(Qt.white)
    return pm


@pytest.fixture
def make(qapp):
    made = []

    def build(mode="drag", size=(200, 100), image=(200, 100), shape_label=WATER):
        lbl = al.AnnotatorLabel(base(*image), mode=mode, shape_label=shape_label)
        lbl.resize(*size)
        lbl.show()
        QtWidgets.QApplication.processEvents()
        made.append(lbl)
        return lbl

    yield build
    for lbl in made:
        lbl.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def move(lbl, pos, buttons=Qt.LeftButton):
    event = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(*pos), Qt.NoButton, buttons, Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(lbl, event)


def press(lbl, pos, button=Qt.LeftButton):
    # A mouse event sent directly: QTest reads QPoint(0, 0) as "the middle of the widget".
    event = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, QtCore.QPointF(*pos), button, button, Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(lbl, event)


def release(lbl, pos, button=Qt.LeftButton):
    QTest.mouseRelease(lbl, button, Qt.NoModifier, QPoint(*pos))


def points(shape):
    return [(p.x(), p.y()) for p in shape["points"]]


def test_simplify_path():
    assert al.simplify_path([(0, 0), (1, 1)]) == []
    assert al.simplify_path([(i, i) for i in range(12)], stride=5) == [(0, 0), (5, 5), (10, 10)]


def test_mouse_mapped_to_image_pixels(make):
    lbl = make(size=(400, 300))                    # 200x100 image shown 400x200, 50 px bands above and below
    assert lbl.pixmap().size() == QtCore.QSize(400, 200)
    assert lbl._map_to_base(QPoint(200, 150)) == QPoint(100, 50)
    assert lbl._map_to_base(QPoint(-10, 10)) == QPoint(0, 0)          # clamped into the image
    assert lbl._map_to_base(QPoint(999, 999)) == QPoint(199, 99)
    lbl.clear()
    assert lbl._map_to_base(QPoint(1, 1)) is None


def test_box(make):
    lbl = make(mode="bbox")
    press(lbl, (20, 10))
    move(lbl, (120, 60))
    assert lbl.drawing and lbl.active_bbox_end == QPoint(120, 60)
    release(lbl, (120, 60))
    (shape,) = lbl.shapes
    assert shape["type"] == "bbox" and shape["label"] == WATER
    assert points(shape) == [(20, 10), (120, 10), (120, 60), (20, 60)]
    assert lbl.annotations == [[(20, 10), (120, 10), (120, 60), (20, 60)]]
    assert not lbl.drawing and lbl.active_bbox_start is None


def test_box_from_the_image_corner(make):
    lbl = make(mode="bbox")
    press(lbl, (0, 0))
    move(lbl, (50, 40))
    release(lbl, (50, 40))
    assert points(lbl.shapes[0])[0] == (0, 0)


def test_a_click_is_not_a_box(make):
    lbl = make(mode="bbox")
    press(lbl, (30, 30))
    release(lbl, (30, 30))
    assert lbl.shapes == [] and not lbl.drawing


def test_click_polygon(make):
    lbl = make(mode="click")
    for pos in ((10, 10), (60, 10), (60, 50)):
        press(lbl, pos)
        release(lbl, pos)
    assert [(p.x(), p.y()) for p in lbl.active_pts] == [(10, 10), (60, 10), (60, 50)]
    press(lbl, (5, 5), Qt.RightButton)
    (shape,) = lbl.shapes
    assert shape["type"] == "click" and points(shape) == [(10, 10), (60, 10), (60, 50)] and lbl.active_pts == []


def test_click_polygon_needs_three_points(make):
    lbl = make(mode="click")
    press(lbl, (10, 10))
    press(lbl, (5, 5), Qt.RightButton)
    assert lbl.shapes == [] and lbl.active_pts == []


def test_drag_outline(make):
    lbl = make(mode="drag")
    press(lbl, (10, 10))
    for i in range(1, 15):
        move(lbl, (10 + 5 * i, 10 + 3 * i))
    assert len(lbl.active_path) == 15
    release(lbl, (80, 52))
    (shape,) = lbl.shapes
    assert shape["type"] == "drag" and points(shape) == [(10, 10), (35, 25), (60, 40)]
    assert lbl.active_path == [] and not lbl.drawing


def test_short_drag_is_dropped(make):
    lbl = make(mode="drag")
    press(lbl, (10, 10))
    move(lbl, (12, 12))
    release(lbl, (12, 12))
    assert lbl.shapes == []


def test_moves_and_releases_without_drawing(make):
    lbl = make(mode="click")
    move(lbl, (20, 20), Qt.NoButton)
    release(lbl, (20, 20))
    lbl2 = make(mode="drag")
    press(lbl2, (10, 10), Qt.RightButton)
    assert lbl.shapes == [] and lbl2.shapes == [] and not lbl2.drawing


def test_default_shape_label(make):
    lbl = make(mode="bbox", shape_label=None)
    press(lbl, (10, 10))
    move(lbl, (40, 40))
    release(lbl, (40, 40))
    assert lbl.shapes[0]["label"] == {"id": -1, "name": "unknown"}


def test_painting(make):
    lbl = make(mode="bbox")
    press(lbl, (20, 10))
    move(lbl, (120, 60))
    preview = lbl.pixmap().toImage()
    assert preview.pixelColor(70, 10) == QtGui.QColor(Qt.red)            # dashed preview edge
    release(lbl, (120, 60))
    done = lbl.pixmap().toImage()
    assert done.pixelColor(70, 10) == GREEN and done.pixelColor(70, 35) == QtGui.QColor(Qt.white)
    assert lbl._base.toImage().pixelColor(70, 10) == GREEN               # kept on the image itself


def test_only_drag_outlines_are_filled(make):
    lbl = make(mode="drag")
    press(lbl, (10, 10))
    for i in range(1, 15):
        move(lbl, (10 + 10 * i, 10 + 5 * i if i < 8 else 80 - 5 * (i - 7)))
    release(lbl, (150, 45))
    lbl.mode = "bbox"
    press(lbl, (160, 5))
    move(lbl, (195, 95))
    release(lbl, (195, 95))
    image = lbl.pixmap().toImage()
    assert image.pixelColor(178, 50) == QtGui.QColor(Qt.white)           # inside the box: not filled
    assert len(lbl.shapes) == 2


def test_click_shapes_and_points_painted(make):
    lbl = make(mode="click")
    for pos in ((10, 10), (100, 10), (100, 80)):
        press(lbl, pos)
    assert lbl.pixmap().toImage().pixelColor(55, 10) == QtGui.QColor(Qt.red)   # in progress
    press(lbl, (5, 5), Qt.RightButton)
    assert lbl.pixmap().toImage().pixelColor(55, 10) == GREEN


def test_short_drag_shape_painted(make):
    lbl = make()
    lbl.shapes.append({"type": "drag", "points": [QPoint(10, 10), QPoint(50, 50)], "label": WATER})
    lbl._render_scaled()
    assert lbl.pixmap().toImage().pixelColor(30, 30) == GREEN


def test_resize_keeps_the_image_resolution(make):
    lbl = make()
    lbl.resize(100, 50)
    QtWidgets.QApplication.processEvents()
    assert lbl.pixmap().size() == QtCore.QSize(100, 50) and lbl._base.size() == QtCore.QSize(200, 100)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/triage/RoiEditorLabel.py: the image label with one editable region. Drawing a region (a click keeps the
old one), moving it (kept inside the image), resizing it from every edge and corner (never smaller than the
minimum), the cursor for each spot, Esc cancelling a drag, the region reported in image fractions also when the
image is letterboxed, setting and clearing the region, and painting.

Runs offscreen with mouse and key events sent to the label.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402
from PyQt5.QtCore import QPoint, Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402

import GRIME_AI.dialogs.triage.RoiEditorLabel as rl  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pixmap(w, h):
    pm = QtGui.QPixmap(w, h)
    pm.fill(Qt.gray)
    return pm


@pytest.fixture
def label(qapp):
    lbl = rl.RoiEditorLabel()
    lbl.resize(200, 100)
    lbl.setImage(pixmap(400, 200))            # fills the label exactly: image = label coordinates
    lbl.sent = []
    lbl.roiChanged.connect(lbl.sent.append)
    yield lbl
    lbl.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def move(lbl, pos, buttons=Qt.NoButton):
    """A mouse move event (QTest.mouseMove does not reach a widget's mouseMoveEvent everywhere)."""
    event = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(*pos), Qt.NoButton, buttons, Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(lbl, event)


def drag(lbl, start, end, button=Qt.LeftButton):
    QTest.mousePress(lbl, button, Qt.NoModifier, QPoint(*start))
    move(lbl, end, button)
    QTest.mouseRelease(lbl, button, Qt.NoModifier, QPoint(*end))


def roi(lbl):
    return [round(v, 3) for v in lbl.normalizedRoi()]


def test_draw_a_region(label):
    drag(label, (20, 10), (120, 60))
    assert roi(label) == [0.1, 0.1, 0.5, 0.5]
    assert [round(v, 3) for v in label.sent[-1]] == [0.1, 0.1, 0.5, 0.5]


def test_draw_backwards(label):
    drag(label, (120, 60), (20, 10))
    assert roi(label) == [0.1, 0.1, 0.5, 0.5]


def test_a_click_keeps_the_old_region(label):
    label.setNormalizedRoi([0.1, 0.1, 0.2, 0.2])
    drag(label, (150, 80), (152, 81))
    assert roi(label) == [0.1, 0.1, 0.2, 0.2] and label.sent == []
    drag(label, (150, 80), (151, 80))
    assert label.sent == []


def test_a_click_on_an_empty_image_draws_nothing(label):
    drag(label, (50, 50), (51, 51))
    assert label.normalizedRoi() is None


def test_move_inside_the_image(label):
    label.setNormalizedRoi([0.1, 0.1, 0.5, 0.5])
    drag(label, (70, 35), (90, 45))                        # move by (0.1, 0.1)
    assert roi(label) == [0.2, 0.2, 0.5, 0.5]
    drag(label, (70, 45), (199, 99))                       # pushed past the corner: stops at the edge
    assert roi(label) == [0.5, 0.5, 0.5, 0.5]


@pytest.mark.parametrize("grab, to, expected", [
    ((120, 60), (160, 80), [0.1, 0.1, 0.7, 0.7]),          # bottom right
    ((20, 10), (0, 0), [0.0, 0.0, 0.6, 0.6]),              # top left
    ((120, 10), (140, 20), [0.1, 0.2, 0.6, 0.4]),          # top right
    ((20, 60), (40, 70), [0.2, 0.1, 0.4, 0.6]),            # bottom left
    ((20, 35), (60, 35), [0.3, 0.1, 0.3, 0.5]),            # left
    ((120, 35), (100, 35), [0.1, 0.1, 0.4, 0.5]),          # right
    ((70, 10), (70, 30), [0.1, 0.3, 0.5, 0.3]),            # top
    ((70, 60), (70, 80), [0.1, 0.1, 0.5, 0.7]),            # bottom
])
def test_resize_from_each_handle(label, grab, to, expected):
    label.setNormalizedRoi([0.1, 0.1, 0.5, 0.5])
    drag(label, grab, to)
    assert roi(label) == expected


def test_resize_never_below_the_minimum(label):
    label.setNormalizedRoi([0.1, 0.1, 0.5, 0.5])
    drag(label, (120, 35), (0, 35))                        # right edge dragged past the left edge
    r = label.normalizedRoi()
    assert r[2] == pytest.approx(rl.MIN_ROI_PIXELS / 200)


def test_cursor_shows_the_action(label):
    label.setNormalizedRoi([0.1, 0.1, 0.5, 0.5])
    for pos, shape in [((20, 10), Qt.SizeFDiagCursor), ((120, 10), Qt.SizeBDiagCursor),
                       ((70, 35), Qt.SizeAllCursor), ((20, 35), Qt.SizeHorCursor),
                       ((70, 60), Qt.SizeVerCursor), ((180, 90), Qt.CrossCursor)]:
        move(label, pos)
        assert label.cursor().shape() == shape
    label.setImage(None)
    move(label, (30, 30))
    assert label.cursor().shape() == Qt.ArrowCursor


def test_escape_cancels_a_drag(label):
    label.setNormalizedRoi([0.1, 0.1, 0.5, 0.5])
    QTest.mousePress(label, Qt.LeftButton, Qt.NoModifier, QPoint(70, 35))
    move(label, (100, 50), Qt.LeftButton)
    QTest.keyClick(label, Qt.Key_Escape)
    assert roi(label) == [0.1, 0.1, 0.5, 0.5]
    QTest.mouseRelease(label, Qt.LeftButton, Qt.NoModifier, QPoint(100, 50))
    assert label.sent == [] and roi(label) == [0.1, 0.1, 0.5, 0.5]


def test_escape_cancels_a_new_region(label):
    QTest.mousePress(label, Qt.LeftButton, Qt.NoModifier, QPoint(10, 10))
    move(label, (100, 50), Qt.LeftButton)
    QTest.keyClick(label, Qt.Key_Escape)
    assert label.normalizedRoi() is None


def test_escape_without_a_drag_is_passed_on(label):
    window = QtWidgets.QDialog()
    label.setParent(window)
    window.show()
    QTest.keyClick(label, Qt.Key_Escape)
    assert not window.isVisible()
    label.setParent(None)
    window.deleteLater()


def test_ignored_presses(label):
    drag(label, (20, 10), (120, 60), button=Qt.RightButton)
    assert label.normalizedRoi() is None
    label.setImage(None)
    drag(label, (20, 10), (120, 60))
    assert label.normalizedRoi() is None


def test_letterboxed_image(qapp):
    lbl = rl.RoiEditorLabel()
    lbl.resize(200, 100)
    lbl.setImage(pixmap(400, 100))                         # shown 200 x 50, 25 px bands above and below
    assert lbl._image_rect() == QtCore.QRect(0, 25, 200, 50)
    drag(lbl, (20, 5), (120, 50))                          # starts in the band: ignored
    assert lbl.normalizedRoi() is None
    drag(lbl, (20, 30), (120, 95))                         # ends in the band: clamped to the image
    assert [round(v, 3) for v in lbl.normalizedRoi()] == [0.1, 0.1, 0.5, 0.9]
    lbl.show()
    lbl.resize(400, 200)                                   # the region stays on the same part of the image
    QtWidgets.QApplication.processEvents()
    assert lbl._image_rect() == QtCore.QRect(0, 50, 400, 100)
    assert [round(v, 3) for v in lbl.normalizedRoi()] == [0.1, 0.1, 0.5, 0.9]
    lbl.deleteLater()


def test_set_and_clear(label):
    label.setNormalizedRoi([0.2, 0.3, 0.4, 0.1])
    assert roi(label) == [0.2, 0.3, 0.4, 0.1]
    label.clearRoi()
    assert label.normalizedRoi() is None and label.sent == [None]
    label.setNormalizedRoi([])
    assert label.normalizedRoi() is None


def test_painting(label):
    assert label.grab().toImage().pixelColor(70, 10) != rl.ROI_COLOR
    label.setNormalizedRoi([0.1, 0.1, 0.5, 0.5])
    image = label.grab().toImage()
    assert image.pixelColor(70, 10) == rl.ROI_COLOR          # top edge
    assert image.pixelColor(70, 35) != rl.ROI_COLOR          # inside
    assert image.pixelColor(23, 13) == rl.ROI_COLOR          # inside the top-left handle
    QTest.mousePress(label, Qt.LeftButton, Qt.NoModifier, QPoint(70, 35))
    assert label.grab().toImage().pixelColor(23, 13) != rl.ROI_COLOR   # no handles while dragging
    QTest.mouseRelease(label, Qt.LeftButton, Qt.NoModifier, QPoint(70, 35))
    label.setImage(pixmap(0, 0))
    assert label.pixmap() is None or label.pixmap().isNull()
    label.grab()

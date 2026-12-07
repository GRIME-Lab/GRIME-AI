#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/triage/PointerSlider.py: the Too bright / Too dark brightness sliders. Sizes, value to position and back
(clamped, any range), clicking and dragging anywhere to move the pointer, other buttons and a disabled slider left
alone, and painting: each limit's pointer and colored part of the track, the disabled colors and the focus box.

Runs offscreen with mouse events sent to the slider.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402
from PyQt5.QtCore import QPoint, Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402

import GRIME_AI.dialogs.triage.PointerSlider as ps  # noqa: E402

WIDTH = 214                         # usable width 200: one value step per pixel on 0-200


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def make(qapp):
    made = []

    def build(kind="too_bright", lo=0, hi=200, value=100):
        s = ps.PointerSlider()
        if kind is not None:
            s.setProperty("limitKind", kind)
        s.setRange(lo, hi)
        s.setValue(value)
        s.resize(WIDTH, s.sizeHint().height())
        s.show()
        QtWidgets.QApplication.processEvents()
        made.append(s)
        return s

    yield build
    for s in made:
        s.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def move(s, x, buttons=Qt.LeftButton):
    event = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(x, 10), Qt.NoButton, buttons, Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(s, event)


def color_at(s, x, y):
    return s.grab().toImage().pixelColor(int(x), int(y)).name().upper()


def test_sizes(make):
    s = make()
    h = ps.EDGE_MARGIN * 2 + ps.POINTER_HEIGHT + ps.TRACK_GAP + ps.TRACK_HEIGHT
    assert s.sizeHint() == QtCore.QSize(200, h) and s.minimumSizeHint() == QtCore.QSize(ps.POINTER_WIDTH * 4, h)
    assert s.orientation() == Qt.Horizontal and s.sizePolicy().verticalPolicy() == QtWidgets.QSizePolicy.Fixed


def test_value_and_position(make):
    s = make()
    assert s._x_for_value(0) == 7.0 and s._x_for_value(200) == 207.0 and s._x_for_value(50) == 57.0
    assert s._value_for_x(57) == 50 and s._value_for_x(-30) == 0 and s._value_for_x(999) == 200
    s.setRange(5, 5)
    assert s._x_for_value(5) == 7.0
    s.resize(4, 30)
    assert s._usable_width() == 1.0


def test_click_and_drag_move_the_pointer(make):
    s = make(value=0)
    values, released = [], []
    s.valueChanged.connect(values.append)
    s.sliderReleased.connect(lambda: released.append(1))
    QTest.mousePress(s, Qt.LeftButton, Qt.NoModifier, QPoint(107, 10))
    assert s.value() == 100 and s.isSliderDown() and s.hasFocus()
    move(s, 157)
    assert s.value() == 150
    QTest.mouseRelease(s, Qt.LeftButton, Qt.NoModifier, QPoint(157, 10))
    assert not s.isSliderDown() and released == [1] and values[-1] == 150
    move(s, 30, Qt.NoButton)                                  # not dragging: no change
    assert s.value() == 150


def test_other_buttons_and_disabled_slider(make):
    s = make(value=20)
    QTest.mousePress(s, Qt.RightButton, Qt.NoModifier, QPoint(150, 10))
    QTest.mouseRelease(s, Qt.RightButton, Qt.NoModifier, QPoint(150, 10))
    s.setEnabled(False)
    QTest.mousePress(s, Qt.LeftButton, Qt.NoModifier, QPoint(150, 10))
    QTest.mouseRelease(s, Qt.LeftButton, Qt.NoModifier, QPoint(150, 10))
    assert s.value() == 20 and not s.isSliderDown()


def test_keyboard(make):
    s = make(value=100)
    QTest.keyClick(s, Qt.Key_Right)
    assert s.value() == 101


def test_too_bright_painting(make):
    s = make("too_bright", value=100)
    style = ps.LIMIT_STYLES["too_bright"]
    track_y = ps.EDGE_MARGIN + ps.POINTER_HEIGHT + ps.TRACK_GAP + ps.TRACK_HEIGHT // 2
    assert color_at(s, 160, track_y) == style["fill"]               # poor range: pointer to maximum
    assert color_at(s, 50, track_y) == ps.TRACK_BACKGROUND           # kept range
    assert color_at(s, 107, ps.EDGE_MARGIN + 5) == style["pointer"]  # pointer above the track


def test_too_dark_painting(make):
    s = make("too_dark", value=100)
    style = ps.LIMIT_STYLES["too_dark"]
    track_y = ps.EDGE_MARGIN + ps.TRACK_HEIGHT // 2
    assert color_at(s, 50, track_y) == style["fill"]                # poor range: minimum to pointer
    assert color_at(s, 160, track_y) == ps.TRACK_BACKGROUND
    bottom = ps.EDGE_MARGIN + ps.TRACK_HEIGHT + ps.TRACK_GAP + ps.POINTER_HEIGHT
    assert color_at(s, 107, bottom - 4) == style["pointer"]           # pointer below the track


def test_unknown_or_missing_kind_is_too_bright(make):
    for kind in (None, "sideways"):
        s = make(kind)
        assert s._style()["direction"] == "down"


def test_disabled_colors(make):
    s = make("too_dark", value=100)
    s.setEnabled(False)
    style = s._style()
    assert style["pointer"] == ps.DISABLED_STYLE["pointer"] and style["direction"] == "up"
    assert color_at(s, 50, ps.EDGE_MARGIN + ps.TRACK_HEIGHT // 2) == ps.DISABLED_STYLE["fill"]


def test_no_colored_part_at_the_end(make):
    s = make("too_bright", value=200)
    track_y = ps.EDGE_MARGIN + ps.POINTER_HEIGHT + ps.TRACK_GAP + ps.TRACK_HEIGHT // 2
    assert color_at(s, 150, track_y) == ps.TRACK_BACKGROUND


def test_focus_box(make):
    s = make(value=100)
    def column():
        image = s.grab().toImage()
        return [image.pixelColor(98, y).name() for y in range(ps.EDGE_MARGIN, ps.POINTER_HEIGHT)]
    s.clearFocus()
    QtWidgets.QApplication.processEvents()
    before = column()
    s.setFocus()
    QtWidgets.QApplication.processEvents()
    if not s.hasFocus():
        pytest.skip("no keyboard focus on this platform")
    assert column() != before and set(before) == {"#efefef"}          # the dotted box appears with focus

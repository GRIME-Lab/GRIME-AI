#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""utils/zoomable_image_view.py: the zoomable image view used by the ROI Analyzer and the Sandbar Analyzer. Fitting
the image, wheel zoom in and out, double-click to fit again, keeping the zoom for a new image once zoomed, following
resizes until zoomed, and ViewLink keeping views together while linked and apart while not.

Runs offscreen.
"""
import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

from GRIME_AI.utils import zoomable_image_view as ziv  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def view(qapp):
    v = ziv.ZoomableImageView()
    v.resize(400, 300)
    v.show()
    qapp.processEvents()
    yield v
    v.close()
    v.deleteLater()


def image(h=120, w=160, channels=3, value=90):
    return np.full((h, w, channels), value, np.uint8)


def wheel(v, delta):
    pos = QtCore.QPointF(v.viewport().rect().center())
    event = QtGui.QWheelEvent(pos, v.viewport().mapToGlobal(pos.toPoint()), QtCore.QPoint(0, 0),
                              QtCore.QPoint(0, delta), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                              QtCore.Qt.NoScrollPhase, False)
    v.wheelEvent(event)


def test_array_to_pixmap_rgb_and_rgba(qapp):
    assert ziv.array_to_pixmap(image()).size() == QtCore.QSize(160, 120)
    rgba = ziv.array_to_pixmap(image(channels=4))
    assert rgba.size() == QtCore.QSize(160, 120) and rgba.hasAlphaChannel()


def test_new_view_has_no_image_and_ignores_zoom(view):
    assert not view.has_image()
    view.zoom_by(2.0)
    wheel(view, 120)
    assert not view.is_zoomed() and view.zoom_factor() == 1.0


def test_image_fits_the_view(view):
    view.set_array(image())
    assert view.has_image() and not view.is_zoomed()
    shown = view.mapFromScene(view.sceneRect()).boundingRect()
    assert shown.width() <= view.viewport().width() + 1 and shown.height() <= view.viewport().height() + 1
    assert max(shown.width() / view.viewport().width(), shown.height() / view.viewport().height()) > 0.9


def test_wheel_zooms_by_the_step_and_double_click_fits(view, qapp):
    view.set_array(image())
    fitted = view.zoom_factor()
    wheel(view, 120)
    assert view.is_zoomed() and view.zoom_factor() == pytest.approx(fitted * ziv.DEFAULT_ZOOM_STEP)
    wheel(view, -120)
    wheel(view, -120)
    assert view.zoom_factor() == pytest.approx(fitted / ziv.DEFAULT_ZOOM_STEP)
    wheel(view, 0)
    assert view.zoom_factor() == pytest.approx(fitted / ziv.DEFAULT_ZOOM_STEP)
    pos = view.viewport().rect().center()
    QtWidgets.QApplication.sendEvent(view.viewport(), QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonDblClick, QtCore.QPointF(pos), QtCore.Qt.LeftButton, QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier))
    assert not view.is_zoomed() and view.zoom_factor() == pytest.approx(fitted)


def test_zoom_step_is_a_parameter(qapp):
    v = ziv.ZoomableImageView(zoom_step=2.0)
    v.resize(400, 300)
    v.set_array(image())
    fitted = v.zoom_factor()
    wheel(v, 120)
    assert v.zoom_factor() == pytest.approx(fitted * 2.0)
    v.deleteLater()


def test_new_image_keeps_the_zoom_once_zoomed(view):
    view.set_array(image())
    view.zoom_by(3.0)
    zoomed = view.zoom_factor()
    view.set_array(image(value=200))
    assert view.is_zoomed() and view.zoom_factor() == pytest.approx(zoomed)


def test_follows_resizes_until_zoomed(view, qapp):
    view.set_array(image())
    before = view.zoom_factor()
    view.resize(800, 600)
    qapp.processEvents()
    assert view.zoom_factor() > before
    view.zoom_by(2.0)
    zoomed = view.zoom_factor()
    view.resize(400, 300)
    qapp.processEvents()
    assert view.zoom_factor() == pytest.approx(zoomed)


def test_clear_and_none_pixmap(view):
    view.set_array(image())
    view.clear_image()
    assert not view.has_image()
    view.set_pixmap(None)
    assert not view.has_image()


def test_view_link_follows_while_linked(qapp):
    a, b = ziv.ZoomableImageView(), ziv.ZoomableImageView()
    for v in (a, b):
        v.resize(400, 300)
        v.show()
        v.set_array(image(240, 320))
    qapp.processEvents()
    link = ziv.ViewLink([a, b])
    assert link.is_linked()
    a.zoom_by(3.0)
    assert b.is_zoomed() and b.zoom_factor() == pytest.approx(a.zoom_factor())
    a.horizontalScrollBar().setValue(a.horizontalScrollBar().maximum())
    # same spot at the center of both views (centerOn rounds to the pixel)
    ca, cb = a.view_state()[2], b.view_state()[2]
    assert abs(ca.x() - cb.x()) <= 1 and abs(ca.y() - cb.y()) <= 1
    b.fit()
    assert not a.is_zoomed() and a.zoom_factor() == pytest.approx(b.zoom_factor())

    link.set_linked(False)
    a.zoom_by(2.0)
    assert not b.is_zoomed()
    link.set_linked(True)          # lines the others up with the first view
    assert b.zoom_factor() == pytest.approx(a.zoom_factor())
    for v in (a, b):
        v.deleteLater()


def test_scrolling_before_zoom_does_not_move_linked_views(qapp):
    a, b = ziv.ZoomableImageView(), ziv.ZoomableImageView()
    for v in (a, b):
        v.resize(400, 300)
        v.set_array(image())
    ziv.ViewLink([a, b])
    a.horizontalScrollBar().setValue(1)
    assert not b.is_zoomed()
    for v in (a, b):
        v.deleteLater()

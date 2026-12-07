#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/composite_slice/CompositeSliceDlg.py: the Composite Slice dialog. Loading an image (label, slider and
width ranges), the slider and width box moving the slice, the controls following the slice when the dialog is
resized, the extracted-slice popup, Generate and Cancel, and the helper values.

Runs offscreen with small images written on the fly.
"""
import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402
from PyQt5.QtCore import QPoint  # noqa: E402

import GRIME_AI.dialogs.composite_slice.CompositeSliceDlg as csd  # noqa: E402
from GRIME_AI.QLabel_drawing_modes import DrawingMode  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def make_dlg(qapp):
    made = []

    def make():
        d = csd.CompositeSliceDlg()
        d.label_Image.setDrawingMode(DrawingMode.SLICE)
        made.append(d)
        return d

    yield make
    for d in made:
        d.hide()
        d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture
def image(tmp_path):
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, :, 2] = np.arange(200, dtype=np.uint8)[None, :]     # red ramp left to right (BGR)
    path = tmp_path / "frame.jpg"
    cv2.imwrite(str(path), img)
    return str(path)


def record(signal):
    got = []
    signal.connect(lambda *a: got.append(a))
    return got


def test_initial_values_from_the_form(make_dlg):
    d = make_dlg()
    assert d.sliceCenter == d.horizontalSlider.value() and d.sliceWidth == d.spinBox_Width.value()
    assert d.lineEdit_HorizontalPosition.text() == str(d.sliceCenter)
    assert d.getMultipliers()[:2] == (0, 0)


def test_load_image(make_dlg, image):
    d = make_dlg()
    d.loadImage(image)
    lbl = d.label_Image
    assert d._originalImage.shape == (100, 200, 3) and d._originalImage[0, -1, 0] > 150   # converted to RGB
    assert not lbl.pixmap().isNull()
    assert d.horizontalSlider.maximum() == lbl.width() and d.spinBox_Width.minimum() == lbl._minSliceWidth
    assert d.widthMultiplier == pytest.approx(200 / lbl.width())
    assert lbl.getSliceCenter() == d.sliceCenter


def test_missing_image_is_ignored(make_dlg, tmp_path):
    d = make_dlg()
    d.loadImage(str(tmp_path / "none.jpg"))
    assert d._originalPixmap is None and not hasattr(d, "_originalImage")


def test_slider_and_width_move_the_slice(make_dlg, image):
    d = make_dlg()
    d.loadImage(image)
    d.spinBox_Width.setValue(20)
    d.horizontalSlider.setValue(d.label_Image.width() // 3)
    assert d.label_Image.getSliceWidth() == 20 == d.sliceWidth
    assert d.lineEdit_HorizontalPosition.text() == str(d.sliceCenter)
    assert d.label_Image.getSliceCenter() == d.sliceCenter
    assert d.getSliceCenter() == d.sliceCenter
    assert d.getMultipliers()[2:] == (d.label_Image.getSliceCenter(), 20)


def test_controls_follow_the_slice_after_a_resize(make_dlg, image):
    d = make_dlg()
    d.loadImage(image)
    d.show()
    d.resize(900, 700)
    QtWidgets.QApplication.processEvents()
    lbl = d.label_Image
    assert lbl.width() / lbl.height() == pytest.approx(2.0, abs=0.05)     # image aspect kept
    assert d.horizontalSlider.maximum() == lbl.width()
    assert d.horizontalSlider.value() == lbl.getSliceCenter() == d.sliceCenter
    assert d.spinBox_Width.value() == lbl.getSliceWidth()
    assert d.lineEdit_HorizontalPosition.text() == str(lbl.getSliceCenter())
    assert d.widthMultiplier == pytest.approx(200 / lbl.pixmap().width())
    assert d.pushButton_Generate.y() > lbl.geometry().bottom()


def test_resize_before_an_image_keeps_the_form_ranges(make_dlg):
    d = make_dlg()
    d.show()
    d.resize(700, 500)
    QtWidgets.QApplication.processEvents()
    assert d.horizontalSlider.maximum() == 600
    d.updateMultipliers()
    assert d.widthMultiplier == 0


def test_extracted_slice_popup(make_dlg, image):
    d = make_dlg()
    d.showExtractedSlice(0, 10)                     # no image yet: nothing
    assert not d.findChildren(QtWidgets.QDialog)
    d.loadImage(image)
    d.showExtractedSlice(5, 5)                      # empty slice: nothing
    assert not d.findChildren(QtWidgets.QDialog)
    d.showExtractedSlice(40, 70)
    popup = d.findChildren(QtWidgets.QDialog)[-1]
    shown = popup.findChild(QtWidgets.QLabel).pixmap()
    assert popup.windowTitle() == "Extracted Slice"
    assert (shown.width(), shown.height()) == (30, 100)
    popup.close()


def test_generate_and_cancel(make_dlg):
    d = make_dlg()
    gen, cancel = record(d.compositeSliceGenerateSignal), record(d.compositeSliceCancelSignal)
    d.pushButton_Generate.click()
    assert gen == [()]
    d.show()
    d.pushButton_Cancel.click()
    assert cancel and not d.isVisible()
    n = len(cancel)
    d.show()
    d.onCancel()
    assert len(cancel) > n and not d.isVisible()


def test_edge_helpers(make_dlg):
    d = make_dlg()
    d.sliceCenter, d.sliceWidth = 100, 40
    assert d.isWithinCenterLine(QPoint(105, 0)) and not d.isWithinCenterLine(QPoint(120, 0))
    assert d.isWithinLeftEdgeLine(QPoint(82, 0)) and d.isWithinRightEdgeLine(QPoint(118, 0))


def test_slice_stays_on_the_same_image_columns_after_a_resize(make_dlg, image):
    d = make_dlg()
    d.loadImage(image)
    d.show()
    d.resize(500, 400)
    QtWidgets.QApplication.processEvents()
    d.horizontalSlider.setValue(d.label_Image.width() // 4)
    before = d.label_Image.getSliceRectInOriginal()
    d.resize(1000, 800)
    QtWidgets.QApplication.processEvents()
    after = d.label_Image.getSliceRectInOriginal()
    assert abs(after.center().x() - before.center().x()) <= 2

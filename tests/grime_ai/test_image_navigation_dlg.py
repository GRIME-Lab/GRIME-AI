#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/image_navigation/ImageNavigationDlg.py: the Image Navigation dialog. Filling the filmstrip (thumbnails
loaded in batches, missing or unreadable files left blank) without changing the image the main window shows, the
image index set by the main window (spin box and filmstrip), the user's choice in the spin box or filmstrip sent
once, Reset, and the selected-thumbnail border.

Runs offscreen with small images written on the fly.
"""
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

import GRIME_AI.dialogs.image_navigation.ImageNavigationDlg as nav  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Entry:
    def __init__(self, path):
        self.fullPathAndFilename = path


@pytest.fixture
def entries(tmp_path):
    out = []
    for i in range(7):
        p = tmp_path / f"img_{i}.jpg"
        cv2.imwrite(str(p), np.full((30, 40, 3), 30 * i, np.uint8))
        out.append(Entry(p))
    (tmp_path / "broken.jpg").write_text("not an image")
    out.append(Entry(tmp_path / "broken.jpg"))
    out.append(Entry(tmp_path / "missing.jpg"))
    return out


@pytest.fixture
def dlg(qapp):
    d = nav.ImageNavigationDlg()
    d.sent = []
    d.imageIndexSignal.connect(d.sent.append)
    yield d
    d._pendingThumbnails.clear()
    d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def wait_for_thumbnails(d, timeout=5.0):
    end = time.monotonic() + timeout
    while d._pendingThumbnails and time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.01)
    QtWidgets.QApplication.processEvents()


def test_nothing_sent_before_images(dlg):
    dlg.onImageIndexChanged(1)
    dlg.resetImageIndex()
    assert dlg.sent == [] and dlg.imageCount == 0


def test_filling_the_filmstrip(dlg, entries):
    dlg.setImageList(entries)
    lw = dlg.listWidgetFilmstrip
    assert lw.count() == 9 and dlg.imageCount == 9
    assert dlg.labelImageCountNumber.text() == "9" and dlg.spinBoxImageIndex.maximum() == 9
    assert lw.currentRow() == 0 and dlg.sent == []
    assert dlg.scrollAreaFilmstrip.height() >= lw.height() > 0
    wait_for_thumbnails(dlg)
    icons = [not lw.item(i).icon().isNull() for i in range(9)]
    assert icons == [True] * 7 + [False, False]


def test_opening_at_the_current_image(dlg, entries):
    dlg.setImageList(entries)
    dlg.setImageIndex(4)
    dlg.setImageCount(9)
    assert dlg.spinBoxImageIndex.value() == 4 and dlg.listWidgetFilmstrip.currentRow() == 3
    assert dlg.sent == []


def test_user_picks_in_the_filmstrip(dlg, entries):
    dlg.setImageList(entries)
    dlg.setImageIndex(4)
    dlg.listWidgetFilmstrip.setCurrentRow(0)
    assert dlg.sent == [1] and dlg.spinBoxImageIndex.value() == 1
    dlg.listWidgetFilmstrip.setCurrentRow(5)
    assert dlg.sent == [1, 6]


def test_user_changes_the_spin_box(dlg, entries):
    dlg.setImageList(entries)
    dlg.spinBoxImageIndex.setValue(3)
    dlg.onImageIndexChanged(3)
    assert dlg.sent == [3]


def test_spin_box_entry_moves_the_filmstrip(dlg, entries):
    dlg.setImageList(entries)
    dlg.spinBoxImageIndex.setValue(6)
    dlg.spinBoxImageIndex.editingFinished.emit()
    assert dlg.listWidgetFilmstrip.currentRow() == 5
    dlg.listWidgetFilmstrip.clear()
    dlg._onSpinboxIndexEntered()
    assert dlg.listWidgetFilmstrip.count() == 0


def test_reset(dlg, entries):
    dlg.setImageList(entries)
    dlg.setImageIndex(5)
    dlg.reset()
    assert dlg.sent == [1] and dlg.spinBoxImageIndex.value() == 1
    assert dlg.listWidgetFilmstrip.currentRow() == 0
    dlg.pushButtonResetImageIndex.click()
    assert dlg.sent == [1]


def test_new_list_replaces_the_old(dlg, entries):
    dlg.setImageList(entries)
    dlg.setImageList(entries[:2])
    assert dlg.listWidgetFilmstrip.count() == 2 and len(dlg._pendingThumbnails) == 2
    wait_for_thumbnails(dlg)
    assert not dlg.listWidgetFilmstrip.item(1).icon().isNull()


def test_selected_border(qapp):
    lw = QtWidgets.QListWidget()
    lw.addItem("x")
    delegate = nav.BorderDelegate(lw)
    image = QtGui.QImage(40, 40, QtGui.QImage.Format_RGB32)
    for selected in (False, True):
        image.fill(QtCore.Qt.white)
        option = QtWidgets.QStyleOptionViewItem()
        option.rect = QtCore.QRect(0, 0, 40, 40)
        option.state = QtWidgets.QStyle.State_Selected if selected else QtWidgets.QStyle.State_None
        painter = QtGui.QPainter(image)
        delegate.paint(painter, option, lw.model().index(0, 0))
        painter.end()
        edge = QtGui.QColor(image.pixel(1, 20))
        assert (edge == QtGui.QColor(QtCore.Qt.darkBlue)) == selected
    lw.deleteLater()


def test_cancel_closes(dlg):
    dlg.show()
    dlg.onCancel()
    assert not dlg.isVisible()

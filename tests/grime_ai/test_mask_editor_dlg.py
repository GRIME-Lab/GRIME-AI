#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/mask_editor/MaskEditorDlg.py: the Mask Editor dialog. Each drawing-color button sends its own color
(one a brush paints solid in that color), the add, generate, reset, fill polygon and close signals, and the
auto-save and fill settings.

Runs offscreen.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

import GRIME_AI.dialogs.mask_editor.MaskEditorDlg as me  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def dlg(qapp):
    d = me.MaskEditorDlg()
    yield d
    d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def record(signal):
    got = []
    signal.connect(lambda *a: got.append(a))
    return got


@pytest.mark.parametrize("name, css, color", [("Red", "red", "#ff0000"), ("Orange", "orange", "#ffa500"),
                                              ("Yellow", "yellow", "#ffff00"), ("Green", "green", "#00ff00"),
                                              ("Blue", "blue", "#0000ff"), ("Purple", "purple", "#800080")])
def test_each_color_button_sends_its_color(dlg, name, css, color):
    got = record(dlg.drawingColorChange_Signal)
    button = getattr(dlg, "radioButton_DrawingColor_" + name)
    button.click()
    sent = got[-1][0]
    assert sent.name() == color and css in button.styleSheet()
    brush = QtGui.QBrush(sent)          # how the image label paints with it
    assert brush.style() == QtCore.Qt.SolidPattern and brush.color().name() == color


def test_colors_are_all_different(dlg):
    got = record(dlg.drawingColorChange_Signal)
    for name in ("Red", "Orange", "Yellow", "Green", "Blue", "Purple"):
        getattr(dlg, "radioButton_DrawingColor_" + name).click()
    assert len({g[0].name() for g in got}) == 6


def test_buttons_send_their_signals(dlg):
    add, gen, reset, fill, close = (record(dlg.addMask_Signal), record(dlg.generateMask_Signal),
                                    record(dlg.reset_Signal), record(dlg.polygonFill_Signal),
                                    record(dlg.close_signal))
    dlg.pushButton_AddMask.click()
    dlg.pushButton_GenerateMask.click()
    dlg.pushButton_ResetMask.click()
    dlg.checkBox_FillPolygon.click()
    dlg.closeClicked()
    assert (add, gen, reset, close) == ([()], [()], [()], [()])
    assert fill == [(dlg.checkBox_FillPolygon.isChecked(),)]


def test_closing_sends_close(dlg):
    got = record(dlg.close_signal)
    dlg.show()
    dlg.close()
    assert got == [()]


def test_settings(dlg):
    dlg.checkBox_MaskAutoSave.setChecked(True)
    dlg.checkBox_FillPolygon.setChecked(False)
    assert dlg.getCheckBox_Save() and not dlg.getEnablePolygonFill()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""QProgressWheel.py: the progress wheel. With no display (offscreen, or no application) it becomes the console
version, which prints progress (a bar on a terminal, every 5% otherwise). With a display: range and value kept in
order, the title, the percent or value text, each bar style painted (also with a range that does not start at 0),
closing (the close callback, calls after closing ignored), and the format and color settings.

Runs offscreen; the windowed wheel is forced where a test needs it.
"""
import io
import sys

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

import GRIME_AI.QProgressWheel as qpw  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def windowed(qapp, monkeypatch):
    """Wheels made in this test are the windowed kind, as on a desktop."""
    monkeypatch.setattr(qpw, "_running_headless", lambda: False)
    made = []

    def make(*args, **kwargs):
        w = qpw.QProgressWheel(*args, **kwargs)
        made.append(w)
        return w

    yield make
    for w in made:
        if not w._is_closed:
            w.close()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


class Terminal(io.StringIO):
    def isatty(self):
        return True


# ---------------------------------------------------------------------------------------------------------------------
# Choosing the kind of wheel
# ---------------------------------------------------------------------------------------------------------------------
def test_headless_check(qapp, monkeypatch):
    assert qpw._running_headless()                       # the tests run offscreen
    monkeypatch.setattr(QtWidgets.QApplication, "instance", staticmethod(lambda: None))
    assert qpw._running_headless()

    def broken():
        raise RuntimeError("no Qt")
    monkeypatch.setattr(QtWidgets.QApplication, "instance", staticmethod(broken))
    assert qpw._running_headless()


def test_desktop_platform_is_not_headless(qapp, monkeypatch):
    class App:
        def platformName(self):
            return "windows"
    monkeypatch.setattr(QtWidgets.QApplication, "instance", staticmethod(lambda: App()))
    assert not qpw._running_headless()

    class Odd:
        def platformName(self):
            raise RuntimeError("unknown")
    monkeypatch.setattr(QtWidgets.QApplication, "instance", staticmethod(lambda: Odd()))
    assert not qpw._running_headless()


# ---------------------------------------------------------------------------------------------------------------------
# Console wheel
# ---------------------------------------------------------------------------------------------------------------------
def test_console_wheel_prints_every_five_percent(qapp, capsys):
    w = qpw.QProgressWheel(title="Copying", total=40)
    assert isinstance(w, qpw.QProgressWheel) and type(w) is qpw._QProgressWheelConsole
    for v in range(1, 41):
        w.setValue(v)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Copying: 0% (0/40)"
    assert "Copying: 5% (2/40)" in lines and lines[-1] == "Copying: 100% (40/40)"
    assert len(lines) == 21


def test_console_wheel_settings(qapp, capsys):
    calls = []
    w = qpw.QProgressWheel(0, 10, on_close=lambda: calls.append(1))
    w.setRange(10, 0)                                     # reversed: put in order
    assert (w.minimum(), w.maximum()) == (0, 10)
    w.setValue(-3)
    assert w.getValue() == 0
    w.setValue(99)
    assert w.getValue() == 10
    w.setWindowTitle("Saving")
    w.setBarStyle(qpw.QProgressWheel.BarStyle.LINE)        # cosmetic setters are harmless
    w.setFormat("%v")
    w.show()
    w.repaint()
    assert w.isVisible() and "Saving: 100% (10/10)" in capsys.readouterr().out
    w.close()
    w.close()
    assert calls == [1] and not w.isVisible()
    w.setValue(5)
    assert w.getValue() == 10 and capsys.readouterr().out == ""


def test_console_wheel_range_clamps_the_value(qapp):
    w = qpw.QProgressWheel(startVal=8, maxVal=10)
    w.setRange(0, 5)
    assert w.getValue() == 5
    w.setRange(6, 9)
    assert w.getValue() == 6
    w.setRange(4, 4)
    assert w._pct() == 0.0


def test_console_wheel_on_a_terminal(qapp, monkeypatch):
    term = Terminal()
    monkeypatch.setattr(sys, "stdout", term)
    w = qpw.QProgressWheel(title="Copying", total=4)
    w.setValue(2)
    w.close()
    text = term.getvalue()
    assert "\rCopying [" in text and " 50.0% (2/4)" in text and text.endswith("\n")


def test_console_wheel_survives_a_broken_terminal(qapp, monkeypatch):
    class Broken:
        def isatty(self):
            raise OSError("closed")

        def write(self, text):
            raise OSError("closed")
    monkeypatch.setattr(sys, "stdout", Broken())
    w = qpw.QProgressWheel(total=3, on_close=lambda: 1 / 0)
    w.setValue(1)
    w._isatty = True
    w.setValue(2)
    w.close()
    assert w._is_closed


# ---------------------------------------------------------------------------------------------------------------------
# Windowed wheel
# ---------------------------------------------------------------------------------------------------------------------
def test_windowed_wheel(windowed):
    w = windowed(title="Training", total=20)
    assert type(w) is qpw.QProgressWheel and w.isVisible() and w.windowTitle() == "Training"
    assert (w.minimum(), w.maximum(), w.getValue()) == (0, 20, 1)
    w.setValue(10)
    assert w.getValue() == 10 and w.valueToText(10) == "50.0%"
    w.setValue(-4)
    assert w.getValue() == 0
    w.setValue(50)
    assert w.getValue() == 20
    w.setMinimum(5)
    w.setMaximum(15)
    assert (w.minimum(), w.maximum(), w.getValue()) == (5, 15, 15)
    w.setRange(30, 10)
    assert (w.minimum(), w.maximum()) == (10, 30) and w.getValue() == 15
    w.setRange(20, 30)
    assert w.getValue() == 20
    w.setAlwaysOnTop(True)


def test_text_formats(windowed):
    w = windowed(0, 10)
    w.setFormat("%v of max")
    assert w.valueToText(3) == "3 of max"
    w.setFormat("%m items")
    assert w.valueToText(3) == "11 items"
    w.setDecimals(0)
    w.setDecimals(-1)
    w.setFormat("%p%")
    assert w.valueToText(4) == "40%"
    w.resetFormat()
    assert w.m_format is None
    w.grab()                                              # no text drawn, no error
    w.setRange(3, 3)
    w.setFormat("%p%")
    assert w.valueToText(3) == "0%"


@pytest.mark.parametrize("style", list(qpw.QProgressWheel.BarStyle))
@pytest.mark.parametrize("value", [0, 4, 10])
def test_every_bar_style_paints(windowed, style, value):
    w = windowed(0, 10)
    w.setBarStyle(style)
    w.setOutlinePenWidth(2)
    w.setDataPenWidth(2)
    w.setNullPosition(qpw.QProgressWheel.PositionTop)
    w.setValue(value)
    image = w.grab().toImage()
    assert not image.isNull()


def test_range_not_starting_at_zero_paints(windowed):
    w = windowed(-10, 10)
    w.setRange(-10, 10)
    w.setValue(0)
    for style in qpw.QProgressWheel.BarStyle:
        w.setBarStyle(style)
        w.grab()                                          # value above a negative minimum: no division by zero
    w.setValue(-10)
    w.grab()


def test_colors(windowed):
    w = windowed(0, 10)
    stops = [(0.0, QtCore.Qt.red), (1.0, QtCore.Qt.blue)]
    w.setDataColors(stops)
    assert w.m_gradientData == stops and w.m_rebuildBrush
    w.rebuildDataBrushIfNeeded()
    assert not w.m_rebuildBrush
    w.setBarStyle(qpw.QProgressWheel.BarStyle.EXPAND)
    w.rebuildDataBrushIfNeeded()
    w.setBarStyle(qpw.QProgressWheel.BarStyle.LINE)
    w.rebuildDataBrushIfNeeded()
    assert w.m_rebuildBrush                               # a line has no gradient


def test_dark_theme(windowed, monkeypatch):
    from GRIME_AI.utils import theme
    monkeypatch.setattr(theme, "is_dark", lambda: True)
    assert "#19232D" in windowed(0, 5).styleSheet()

    def broken():
        raise RuntimeError("no theme")
    monkeypatch.setattr(theme, "is_dark", broken)
    assert windowed(0, 5).styleSheet() == "background-color: white;"


def test_closing(windowed):
    calls = []
    w = windowed(0, 10, on_close=lambda: calls.append(1))
    w.close()
    assert calls == [1] and w._is_closed and not w.isVisible()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    # After the window is gone the caller's calls are ignored
    w.setValue(5)
    w.setRange(0, 20)
    w.setMaximum(30)
    w.setFormat("%v")
    w.setWindowTitle("x")
    w.show()
    w.repaint()
    w.close()
    assert calls == [1] and w.maximum() == 30


def test_qt_errors_are_ignored(windowed, monkeypatch):
    w = windowed(0, 10)
    for name in ("setWindowTitle", "show", "isVisible", "close", "repaint", "update"):
        def broken(*a, **k):
            raise RuntimeError("deleted")
        monkeypatch.setattr(QtWidgets.QWidget, name, broken)
    w.setWindowTitle("x")
    w.show()
    w.repaint()
    w.update()
    w.close()
    assert w.isVisible() is False
    monkeypatch.undo()
    w.close()

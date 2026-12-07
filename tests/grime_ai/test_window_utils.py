#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""utils/window_utils.py: placing the main window inside the usable screen area. Centering (the frame, title bar
included, lands where intended), shrinking a window that is too big, pinning one that cannot shrink to the top
left, keeping the position when asked, the guessed top panel when no work area is published, the screen lookup
fallbacks, the placement guard (first placement, screen changes), Reset Window Layout, and windows that were
deleted.

Runs offscreen with real windows; the screen is a stand-in with a set size and work area.
"""
import logging

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets, sip  # noqa: E402
from PyQt5.QtCore import QRect, QSize  # noqa: E402

import GRIME_AI.utils.window_utils as wu  # noqa: E402

FULL = QRect(0, 0, 1000, 800)
WORK = QRect(0, 40, 1000, 760)          # a 40 px panel at the top
M = wu.DEFAULT_MARGIN


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class FakeScreen:
    def __init__(self, full=FULL, avail=WORK, dpr=1.0):
        self._full, self._avail, self._dpr = full, avail, dpr

    def geometry(self):
        return QRect(self._full)

    def availableGeometry(self):
        return QRect(self._avail)

    def devicePixelRatio(self):
        if isinstance(self._dpr, Exception):
            raise self._dpr
        return self._dpr

    def name(self):
        return "test-screen"


@pytest.fixture
def screen(monkeypatch):
    scr = FakeScreen()
    monkeypatch.setattr(wu, "_screen_for", lambda win: scr)
    return scr


@pytest.fixture
def make_win(qapp):
    made = []

    def make(w=300, h=200, minimum=None):
        win = QtWidgets.QWidget()
        if minimum:
            win.setMinimumSize(*minimum)
        win.resize(w, h)
        win.show()
        QtWidgets.QApplication.processEvents()
        made.append(win)
        return win

    yield make
    for win in made:
        if not sip.isdeleted(win):
            win.close()
            win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def inside(frame, area, margin=M):
    return (frame.left() >= area.left() + margin and frame.top() >= area.top() + margin and
            frame.left() + frame.width() <= area.left() + area.width() - margin and
            frame.top() + frame.height() <= area.top() + area.height() - margin)


def test_rect_text():
    assert wu._r(QRect(5, 6, 300, 200)) == "300x200+5+6"


def test_small_window_centered(screen, make_win):
    win = make_win()
    wu.fix_window_placement(win)
    f = win.frameGeometry()
    assert win.size() == QSize(300, 200)
    assert (f.left(), f.top()) == (WORK.left() + (WORK.width() - f.width()) // 2,
                                   WORK.top() + (WORK.height() - f.height()) // 2)


def test_large_window_shrunk_to_fit(screen, make_win):
    win = make_win(1200, 900)
    wu.fix_window_placement(win)
    f = win.frameGeometry()
    assert (f.width(), f.height()) == (WORK.width() - 2 * M, WORK.height() - 2 * M)
    assert (f.left(), f.top()) == (WORK.left() + M, WORK.top() + M) and inside(f, WORK)


def test_window_that_cannot_shrink_pinned_top_left(screen, make_win, caplog):
    win = make_win(1200, 900, minimum=(1100, 850))
    with caplog.at_level(logging.WARNING, logger=wu.log.name):
        wu.fix_window_placement(win)
    f = win.frameGeometry()
    assert (f.left(), f.top()) == (WORK.left() + M, WORK.top() + M)
    text = caplog.text
    assert "will not shrink" in text and "wider than the work area" in text and "taller than" in text


def test_position_kept_when_not_centering(screen, make_win):
    win = make_win()
    win.move(100, 300)
    QtWidgets.QApplication.processEvents()
    wu.fix_window_placement(win, center=False)
    assert win.frameGeometry().topLeft() == QtCore.QPoint(100, 300)
    win.move(-50, 5)                                       # under the panel and off the left edge
    QtWidgets.QApplication.processEvents()
    wu.fix_window_placement(win, center=False)
    assert win.frameGeometry().topLeft() == QtCore.QPoint(WORK.left() + M, WORK.top() + M)


def test_no_work_area_assumes_a_top_panel(monkeypatch, make_win, caplog):
    scr = FakeScreen(avail=FULL, dpr=RuntimeError("no dpr"))
    monkeypatch.setattr(wu, "_screen_for", lambda win: scr)
    win = make_win(1200, 900)
    with caplog.at_level(logging.WARNING, logger=wu.log.name):
        wu.fix_window_placement(win)
    assert "assuming a %d px" % wu.FALLBACK_TOP_MARGIN in caplog.text
    assert win.frameGeometry().top() == wu.FALLBACK_TOP_MARGIN + M


def test_no_window(caplog):
    with caplog.at_level(logging.WARNING, logger=wu.log.name):
        wu.fix_window_placement(None)
        wu.reset_window_layout(None)
    assert "win=None" in caplog.text


def test_deleted_window_is_ignored(qapp, screen):
    win = QtWidgets.QWidget()
    sip.delete(win)
    wu.fix_window_placement(win)
    wu.reset_window_layout(win)
    assert wu._alive(win) is False and wu._alive(object()) is True


def test_screen_lookup(qapp, make_win):
    win = make_win()
    assert wu._screen_for(win) is win.windowHandle().screen()

    class NoHandle:
        def windowHandle(self):
            raise RuntimeError("deleted")

        def screen(self):
            return "own screen"
    assert wu._screen_for(NoHandle()) == "own screen"

    class Nothing:
        def windowHandle(self):
            return None

        def screen(self):
            raise AttributeError("Qt older than 5.14")
    assert wu._screen_for(Nothing()) is QtWidgets.QApplication.primaryScreen()


def test_minimum_size_hint_unavailable(screen, caplog):
    class Window:
        """A window that refuses to shrink and has no minimumSizeHint."""
        def __init__(self):
            self.moved = None

        def geometry(self):
            return QRect(0, 0, 2000, 1500)

        frameGeometry = geometry

        def resize(self, w, h):
            pass

        def minimumSizeHint(self):
            raise RuntimeError("no hint")

        def minimumWidth(self):
            return 2000

        def minimumHeight(self):
            return 1500

        def move(self, x, y):
            self.moved = (x, y)
    win = Window()
    with caplog.at_level(logging.WARNING, logger=wu.log.name):
        wu.fix_window_placement(win)
    assert "minimumSizeHint=-1 x -1" in caplog.text and win.moved == (WORK.left() + M, WORK.top() + M)
    assert "title-bar height reads as 0" in caplog.text


def test_guard_places_now_and_on_screen_changes(qapp, make_win, monkeypatch):
    calls = []
    monkeypatch.setattr(wu, "fix_window_placement", lambda win, margin=M, center=True: calls.append(center))
    win = make_win()
    wu.install_window_placement_guard(win)
    QtWidgets.QApplication.processEvents()
    assert calls == [True] and callable(win._grime_placement_handler)
    win._grime_placement_handler(QRect())
    assert calls == [True, False]
    scr = win.windowHandle().screen()
    scr.availableGeometryChanged.disconnect(win._grime_placement_handler)
    scr.geometryChanged.disconnect(win._grime_placement_handler)


def test_guard_without_a_screen(qapp, make_win, monkeypatch):
    calls = []
    monkeypatch.setattr(wu, "fix_window_placement", lambda win, margin=M, center=True: calls.append(center))
    monkeypatch.setattr(wu, "_screen_for", lambda win: None)
    win = make_win()
    wu.install_window_placement_guard(win)
    QtWidgets.QApplication.processEvents()
    assert calls == [True] and not hasattr(win, "_grime_placement_handler")


def test_guard_signals_unavailable(qapp, make_win, monkeypatch, caplog):
    monkeypatch.setattr(wu, "fix_window_placement", lambda *a, **k: None)
    monkeypatch.setattr(wu, "_screen_for", lambda win: FakeScreen())
    win = make_win()
    with caplog.at_level(logging.WARNING, logger=wu.log.name):
        wu.install_window_placement_guard(win)
    assert "could not connect screen-change signals" in caplog.text


def test_reset_window_layout(screen, make_win):
    win = make_win(400, 300)
    win.showMaximized()
    QtWidgets.QApplication.processEvents()
    wu.reset_window_layout(win)
    QtWidgets.QApplication.processEvents()
    assert not win.isMaximized()
    assert win.size() == QSize(int(WORK.width() * 0.85), int(WORK.height() * 0.85))
    assert inside(win.frameGeometry(), WORK)


def test_reset_caps_the_size(monkeypatch, make_win):
    big = FakeScreen(full=QRect(0, 0, 4000, 3000), avail=QRect(0, 0, 4000, 2960))
    monkeypatch.setattr(wu, "_screen_for", lambda win: big)
    win = make_win()
    wu.reset_window_layout(win)
    assert win.size() == QSize(1600, 1000)


def test_reset_when_maximized_state_is_unknown(screen):
    class Window:
        def isMaximized(self):
            raise RuntimeError("no state")

        def resize(self, w, h):
            self.size = (w, h)

        def geometry(self):
            return QRect(0, 50, *self.size)

        frameGeometry = geometry

        def minimumWidth(self):
            return 0

        minimumHeight = minimumWidth

        def move(self, x, y):
            self.pos = (x, y)
    win = Window()
    wu.reset_window_layout(win)
    assert win.size == (int(WORK.width() * 0.85), int(WORK.height() * 0.85))

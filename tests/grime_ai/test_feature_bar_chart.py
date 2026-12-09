#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""utils/feature_bar_chart.py: the small bar chart the ROI Analyzer shows for LBP and Fourier. Bar heights on a
linear or log scale, missing values, the bar under the mouse and its tooltip, the end labels, and drawing.

Runs offscreen.
"""
import math

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

from GRIME_AI.utils import feature_bar_chart as fbc  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def chart(qapp, values, log_scale=False, names=None):
    names = names or [f"LBP Bin {i}" for i in range(len(values))]
    c = fbc.FeatureBarChart(names, values, log_scale=log_scale)
    c.resize(200, fbc.DEFAULT_CHART_HEIGHT)
    return c


def test_linear_heights_are_fractions_of_the_largest(qapp):
    c = chart(qapp, [1, 2, 4, None, "x", -1])
    assert c._heights() == [0.25, 0.5, 1.0, 0.0, 0.0, 0.0]
    assert math.isnan(c.values[3]) and math.isnan(c.values[4])


@pytest.mark.parametrize("values", [[], [0, 0], [None]])
def test_linear_heights_with_nothing_to_draw(qapp, values):
    assert chart(qapp, values)._heights() == [0.0] * len(values)


def test_log_heights(qapp):
    h = chart(qapp, [1, 10, 100, 0, None], log_scale=True)._heights()
    assert h[0] == pytest.approx(0.05) and h[2] == 1.0 and h[1] == pytest.approx(0.525)
    assert h[3:] == [0.0, 0.0]
    assert chart(qapp, [5, 5], log_scale=True)._heights() == [1.0, 1.0]
    assert chart(qapp, [0, None], log_scale=True)._heights() == [0.0, 0.0]


def test_value_text_and_short_names(qapp):
    c = chart(qapp, [0.123456789, None])
    assert c.value_text(0) == "0.123457" and c.value_text(1) == "n/a"
    assert fbc.FeatureBarChart._short("Fourier Ring 32") == "Ring 32" and fbc.FeatureBarChart._short("x") == "x"


def test_bar_index_at(qapp):
    c = chart(qapp, [1, 2, 3, 4])
    plot, _ = c._plot_rect()
    assert c.bar_index_at(plot.left()) == 0 and c.bar_index_at(plot.right() - 1) == 3
    assert c.bar_index_at(plot.left() - 5) is None and c.bar_index_at(plot.right() + 5) is None
    assert chart(qapp, []).bar_index_at(10) is None


def test_tooltip_shows_name_and_value(qapp, monkeypatch):
    shown = []
    monkeypatch.setattr(fbc.QToolTip, "showText", lambda pos, text, w=None: shown.append(text))
    monkeypatch.setattr(fbc.QToolTip, "hideText", lambda: shown.append(None))
    c = chart(qapp, [0.5, 0.25])
    plot, _ = c._plot_rect()
    for x in (plot.left() + 1, plot.right() + 5):
        c.mouseMoveEvent(QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(x, 10), QtCore.Qt.NoButton,
                                           QtCore.Qt.NoButton, QtCore.Qt.NoModifier))
    assert shown == ["LBP Bin 0: 0.500000", None]


@pytest.mark.parametrize("values, log_scale", [([0.1, 0.4, 0.2], False), ([1, 10, 1000], True), ([], False),
                                               ([0.0, 0.0], False)])
def test_paints(qapp, values, log_scale):
    c = chart(qapp, values, log_scale=log_scale)
    image = c.grab().toImage()
    assert image.width() == 200 and image.height() == fbc.DEFAULT_CHART_HEIGHT
    if any(values):
        plot, _ = c._plot_rect()
        slot = plot.width() / len(values)
        last_bar_center = int(plot.left() + (len(values) - 0.5) * slot)
        assert image.pixelColor(last_bar_center, int(plot.bottom()) - 2).name() == fbc.BAR_COLOR.name()


def test_size_and_options(qapp):
    c = fbc.FeatureBarChart(["a"], [1], chart_height=50, decimals=2)
    assert c.minimumHeight() == 50 and c.value_text(0) == "1.00"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# feature_bar_chart.py
#
# A small bar chart for a feature that is a list of values (an LBP histogram, a
# Fourier ring profile). The first and last bar names are written under the bars;
# hovering over a bar shows its name and exact value. Text is black and the bars
# are a single blue, so the chart reads the same for color-blind users.

import math

from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QPainter, QColor, QFont, QFontMetrics
from PyQt5.QtWidgets import QWidget, QToolTip, QSizePolicy

BAR_COLOR = QColor(70, 130, 180)        # steel blue, as the GRIME AI buttons
TEXT_COLOR = QColor(0, 0, 0)
AXIS_COLOR = QColor(0, 0, 0)
DEFAULT_CHART_HEIGHT = 90
DEFAULT_FONT_POINTS = 8


class FeatureBarChart(QWidget):

    def __init__(self, names, values, parent=None, log_scale=False, decimals=6,
                 chart_height=DEFAULT_CHART_HEIGHT, font_points=DEFAULT_FONT_POINTS):
        """
        names:     one name per bar, shown in the tooltip (e.g. "LBP Bin 3")
        values:    the bar heights; NaN or None draws no bar
        log_scale: heights on a log scale, for values spanning several decades
        """
        super().__init__(parent)
        self.names = list(names)
        self.values = [self._as_float(v) for v in values]
        self.log_scale = bool(log_scale)
        self.decimals = int(decimals)
        self._font = QFont("Arial", int(font_points))
        self.setMouseTracking(True)
        self.setMinimumHeight(int(chart_height))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    @staticmethod
    def _as_float(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return float("nan")
        return f

    # ------------------------------------------------------------------------------------------------------------------
    def value_text(self, i):
        v = self.values[i]
        return "n/a" if math.isnan(v) else f"{v:.{self.decimals}f}"

    def _heights(self):
        """Bar heights as fractions 0..1 of the plot height."""
        if self.log_scale:
            logs = [math.log10(v) if v > 0 and not math.isnan(v) else None for v in self.values]
            present = [x for x in logs if x is not None]
            if not present:
                return [0.0] * len(self.values)
            lo, hi = min(present), max(present)
            span = hi - lo
            # the smallest bar keeps a sliver so it is still visible
            return [0.0 if x is None else (1.0 if span == 0 else 0.05 + 0.95 * (x - lo) / span)
                    for x in logs]
        present = [v for v in self.values if not math.isnan(v)]
        top = max(present) if present else 0.0
        if top <= 0:
            return [0.0] * len(self.values)
        return [0.0 if math.isnan(v) or v <= 0 else v / top for v in self.values]

    def _plot_rect(self):
        fm = QFontMetrics(self._font)
        label_h = fm.height() + 2
        return QRectF(1, 1, max(self.width() - 2, 1), max(self.height() - label_h - 2, 1)), label_h

    def bar_index_at(self, x):
        """Index of the bar under x, or None."""
        if not self.values:
            return None
        plot, _ = self._plot_rect()
        if x < plot.left() or x >= plot.right():
            return None
        i = int((x - plot.left()) / (plot.width() / len(self.values)))
        return min(max(i, 0), len(self.values) - 1)

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setFont(self._font)
        plot, label_h = self._plot_rect()
        n = len(self.values)
        if n:
            slot = plot.width() / n
            gap = slot * 0.15 if slot >= 4 else 0.0
            for i, h in enumerate(self._heights()):
                bar_h = h * plot.height()
                if bar_h <= 0:
                    continue
                painter.fillRect(QRectF(plot.left() + i * slot + gap / 2, plot.bottom() - bar_h,
                                        max(slot - gap, 1.0), bar_h), BAR_COLOR)
        painter.setPen(AXIS_COLOR)
        painter.drawLine(int(plot.left()), int(plot.bottom()), int(plot.right()), int(plot.bottom()))
        if n:
            painter.setPen(TEXT_COLOR)
            label_rect = QRectF(plot.left(), plot.bottom() + 1, plot.width(), label_h)
            painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignTop, self._short(self.names[0]))
            painter.drawText(label_rect, Qt.AlignRight | Qt.AlignTop, self._short(self.names[-1]))
            if self.log_scale:
                painter.drawText(label_rect, Qt.AlignHCenter | Qt.AlignTop, "log scale")
        painter.end()

    @staticmethod
    def _short(name):
        """The bar's own label, e.g. 'Bin 0' from 'LBP Bin 0'."""
        parts = str(name).split()
        return " ".join(parts[-2:]) if len(parts) >= 2 else str(name)

    def mouseMoveEvent(self, event):
        i = self.bar_index_at(event.pos().x())
        if i is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPos(), f"{self.names[i]}: {self.value_text(i)}", self)
        super().mouseMoveEvent(event)

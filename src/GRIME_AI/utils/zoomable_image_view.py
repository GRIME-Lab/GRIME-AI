#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# zoomable_image_view.py
#
# An image display that zooms and pans the way the SAGE canvas does:
#   mouse wheel      zoom in or out about the cursor
#   left-drag        pan
#   double-click     fit the whole image in the view
# The image fits the view (and follows resizes) until the user zooms. After that
# a new image keeps the zoom and position, so the same spot can be compared
# across views and across images from a fixed camera.
#
# ViewLink keeps two or more views at the same zoom and position while linked.

import numpy as np

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter
from PyQt5.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QFrame

# Zoom factor for one wheel step, the same as the SAGE canvas.
DEFAULT_ZOOM_STEP = 1.25


def array_to_pixmap(arr):
    """QPixmap from an RGB or RGBA uint8 array."""
    c = np.ascontiguousarray(arr)
    h, w = c.shape[:2]
    channels = c.shape[2]
    fmt = QImage.Format_RGBA8888 if channels == 4 else QImage.Format_RGB888
    # copy() so the QImage owns its pixels once the array is gone
    return QPixmap.fromImage(QImage(c.data, w, h, w * channels, fmt).copy())


class ZoomableImageView(QGraphicsView):

    # Emitted whenever the user zooms or pans, so linked views can follow.
    view_changed = pyqtSignal()

    def __init__(self, parent=None, zoom_step=DEFAULT_ZOOM_STEP):
        super().__init__(parent)
        self.zoom_step = float(zoom_step)
        self._user_zoomed = False

        self._scene = QGraphicsScene(self)
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.SmoothTransformation)
        self._scene.addItem(self._item)
        self.setScene(self._scene)

        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setFrameShape(QFrame.NoFrame)
        self.setAlignment(Qt.AlignCenter)

        self.horizontalScrollBar().valueChanged.connect(self._on_scrolled)
        self.verticalScrollBar().valueChanged.connect(self._on_scrolled)

    # ------------------------------------------------------------------------------------------------------------------
    def has_image(self):
        return not self._item.pixmap().isNull()

    def is_zoomed(self):
        return self._user_zoomed

    def zoom_factor(self):
        return self.transform().m11()

    def set_pixmap(self, pixmap):
        """Show pixmap. Fits the view unless the user has zoomed, in which case the
        zoom and position are kept."""
        self._item.setPixmap(pixmap if pixmap is not None else QPixmap())
        self._scene.setSceneRect(self._item.boundingRect())
        if not self._user_zoomed:
            self._fit()

    def set_array(self, arr):
        """Show an RGB or RGBA uint8 array."""
        self.set_pixmap(array_to_pixmap(arr))

    def clear_image(self):
        self._item.setPixmap(QPixmap())

    def fit(self):
        """Fit the whole image in the view and go back to following resizes."""
        self._user_zoomed = False
        self._fit()
        self.view_changed.emit()

    def _fit(self):
        if self.has_image():
            self.fitInView(self._item, Qt.KeepAspectRatio)

    def zoom_by(self, factor):
        if not self.has_image():
            return
        self._user_zoomed = True
        self.scale(factor, factor)
        self.view_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            return
        self.zoom_by(self.zoom_step if delta > 0 else 1.0 / self.zoom_step)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.fit()
        else:
            super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._user_zoomed:
            self._fit()

    def _on_scrolled(self, *_):
        if self._user_zoomed:
            self.view_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def view_state(self):
        """(zoomed, scale, scene point at the view center)."""
        center = self.mapToScene(self.viewport().rect().center())
        return self._user_zoomed, self.zoom_factor(), center

    def apply_view_state(self, state):
        zoomed, scale, center = state
        self._user_zoomed = zoomed
        if not zoomed:
            self._fit()
            return
        self.resetTransform()
        self.scale(scale, scale)
        self.centerOn(center)


class ViewLink:
    """
    Keeps views at the same zoom and position while linked. Zooming or panning one
    view moves the others. Turning the link on lines the others up with the first view.
    """

    def __init__(self, views, linked=True):
        self.views = list(views)
        self._linked = bool(linked)
        self._syncing = False
        for view in self.views:
            view.view_changed.connect(lambda v=view: self._follow(v))

    def is_linked(self):
        return self._linked

    def set_linked(self, linked):
        self._linked = bool(linked)
        if self._linked and self.views:
            self._follow(self.views[0])

    def _follow(self, source):
        if not self._linked or self._syncing:
            return
        self._syncing = True
        try:
            state = source.view_state()
            for view in self.views:
                if view is not source:
                    view.apply_view_state(state)
        finally:
            self._syncing = False

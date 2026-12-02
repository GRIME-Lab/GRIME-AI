#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugin_lib/qt_helpers.py
#
# Qt pieces several plugins use: a one-call worker thread, a table model over a
# DataFrame, a tree item that sorts numbers as numbers, the application's map
# widget, and image decoding with a Pillow fallback.

import io
import importlib
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QAbstractTableModel, QModelIndex
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QTreeWidgetItem


class CallWorker(QThread):
    """Runs one callable off the GUI thread."""
    result = pyqtSignal(object)
    error  = pyqtSignal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs

    def run(self):
        try:
            self.result.emit(self.fn(*self.args, **self.kwargs))
        except Exception as e:
            self.error.emit(f"{e.__class__.__name__}: {e}")


class DataFrameModel(QAbstractTableModel):
    """Read-only table model over a pandas DataFrame."""

    def __init__(self, df=None):
        super().__init__()
        self._df = df

    def set_frame(self, df):
        self.beginResetModel()
        self._df = df
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if self._df is None else len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if self._df is None else len(self._df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if role != Qt.DisplayRole or self._df is None:
            return None
        v = self._df.iat[index.row(), index.column()]
        return "" if v is None or (isinstance(v, float) and v != v) else str(v)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole or self._df is None:
            return None
        return str(self._df.columns[section]) if orientation == Qt.Horizontal else str(section + 1)


class SortableTreeItem(QTreeWidgetItem):
    """Sorts numeric columns by value (stored in UserRole) instead of text; blanks sort first."""

    def __lt__(self, other):
        col = self.treeWidget().sortColumn() if self.treeWidget() else 0
        a, b = self.data(col, Qt.UserRole), other.data(col, Qt.UserRole)
        if a is not None and b is not None:
            return a < b
        if (a is None) != (b is None):
            return a is None
        return self.text(col).lower() < other.text(col).lower()


def import_map_widget():
    """Locate openstreetmap_viewer.py inside the host package and return its OpenStreetMapWidget class."""
    import appcore
    root = Path(appcore.__file__).resolve().parent
    for path in root.rglob("openstreetmap_viewer.py"):
        parts = path.relative_to(root).with_suffix("").parts
        module = importlib.import_module("appcore." + ".".join(parts))
        return module.OpenStreetMapWidget
    raise ImportError("openstreetmap_viewer.py was not found in the application package.")


def image_from_bytes(data):
    """QImage from bytes; falls back to Pillow when Qt has no plugin for the format (WebP, for one)."""
    img = QImage()
    if img.loadFromData(data):
        return img
    from PIL import Image
    buf = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(buf, format="PNG")
    img.loadFromData(buf.getvalue())
    return img

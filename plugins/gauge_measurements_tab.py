#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# gauge_measurements_tab.py
# "Extract Gauge Measurements" tab for the Machine Learning dialog.
# Mirrors the structure/wiring of ROIAnalyzerTab: a QWidget whose UI widgets are
# assigned by the parent (which loads gauge_measurements_tab.ui) before calling
# wire_connections().
#
# Pipeline (per image): take the exposed-gauge mask -> largest connected
# component (the gauge) -> bottom edge = surface / lowest uncovered point ->
# interpolate against the per-scene calibration (gauge_calibration.json) -> height.
# The digit-reader that would make this self-registering is stubbed
# (_read_scale_from_gauge) and is the next iteration.
#
# Author: John Edward Stranzl, Jr.
# License: Apache License, Version 2.0

import os
import re
import json
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime

from PyQt5.QtCore import Qt, QSize, QRectF, QEvent
from PyQt5.QtWidgets import (QWidget, QFileDialog, QListWidgetItem, QMessageBox,
                             QGraphicsScene, QGraphicsView)
from PyQt5.QtGui import QPixmap, QIcon, QImage

# Host-application conventions; fall back so the tab still runs standalone.
try:
    from appcore import PROJECT_ROOT
    from appcore.CSS_Styles import BUTTON_CSS_STEEL_BLUE
    from appcore.app_identity import USER_ROOT as _USER_ROOT
except Exception:
    PROJECT_ROOT = str(Path.home())
    BUTTON_CSS_STEEL_BLUE = ""
    _USER_ROOT = Path.home()

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CALIB_NAME = "gauge_calibration.json"
# A component must be at least this fraction of frame area to count as the gauge.
_MIN_GAUGE_FRAC = 0.001

# EasyOCR (Tesseract was flaky): one reader shared with the other plugins, from
# plugin_lib.ocr. The models must already be in one of its model folders; this tab
# never downloads them.
from plugin_lib.ocr import get_reader as _shared_ocr_reader


def _get_easyocr_reader():
    return _shared_ocr_reader(allow_download=False)


_OCR_BAND_PAD = 40      # extract a band this many px wider than the mask each side
_OCR_MIN_CONF = 0.30
_OCR_VALUE_MIN = 0      # plausible printed-number range for this gauge;
_OCR_VALUE_MAX = 100    # rejects merged-digit OCR garbage like '403'.


class GaugeMeasurementsTab(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        # EXPECTED UI WIDGETS (assigned by the parent before wire_connections()):
        # - self.lineEdit_gauge_images_folder
        # - self.pushButton_browse_gauge_images_folder
        # - self.pushButton_export_measurements
        # - self.listWidget_filmstrip
        # - self.graphicsView_display
        # - self.lineEdit_d
        # - self.lineEdit_last_number
        # - self.lineEdit_state

        self._triples = []        # [(base_name, orig_path, mask_path, overlay_path)]
        self.folder = None
        self.anchors = []         # calibration: [ {"x","y","value"}, ... ]
        self._current_trip = None
        self._current_result = None
        self._show_overlay = False
        self._show_ocr = False

    # ------------------------------------------------------------------ wiring
    def wire_connections(self):
        self.pushButton_browse_gauge_images_folder.clicked.connect(self.browse_folder)
        self.pushButton_export_measurements.clicked.connect(self.export_measurements)
        self.pushButton_toggle_overlay.toggled.connect(self._toggle_overlay)
        self.pushButton_toggle_ocr.toggled.connect(self._toggle_ocr)
        if BUTTON_CSS_STEEL_BLUE:
            self.pushButton_export_measurements.setStyleSheet(BUTTON_CSS_STEEL_BLUE)
        self.listWidget_filmstrip.itemClicked.connect(self.on_filmstrip_item_clicked)
        self._configure_filmstrip()
        # Zoomable image view: wheel zooms (anchored at cursor), drag pans.
        self._scene = QGraphicsScene(self)
        self._pix_item = None
        self.graphicsView_display.setScene(self._scene)
        self.graphicsView_display.setDragMode(QGraphicsView.ScrollHandDrag)
        self.graphicsView_display.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.graphicsView_display.viewport().installEventFilter(self)

    def _configure_filmstrip(self):
        lw = self.listWidget_filmstrip
        lw.setViewMode(lw.IconMode)
        lw.setFlow(lw.LeftToRight)
        lw.setWrapping(False)
        lw.setMovement(lw.Static)
        lw.setFixedHeight(150)
        lw.setIconSize(QSize(120, 110))

    # ----------------------------------------------------------------- folder
    def browse_folder(self):
        start = self.folder or str(PROJECT_ROOT)
        folder = QFileDialog.getExistingDirectory(self, "Select predictions folder", start)
        if not folder:
            return
        self.folder = folder
        self.lineEdit_gauge_images_folder.setText(folder)
        self._load_calibration()
        self._triples = self._pair_files(folder)
        self._populate_filmstrip()

    def _pair_files(self, folder):
        """Find <base>.<img> with sibling <base>_mask.png and <base>_overlay.png."""
        files = os.listdir(folder)
        masks = {m[:-len("_mask.png")] for m in files if m.lower().endswith("_mask.png")}
        triples = []
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in IMAGE_EXTS:
                continue
            if stem.endswith("_mask") or stem.endswith("_overlay"):
                continue
            if stem not in masks:
                continue
            orig = os.path.join(folder, f)
            mask = os.path.join(folder, f"{stem}_mask.png")
            overlay = os.path.join(folder, f"{stem}_overlay.png")
            overlay = overlay if os.path.exists(overlay) else None
            triples.append((stem, orig, mask, overlay))
        return triples

    def _populate_filmstrip(self):
        lw = self.listWidget_filmstrip
        lw.clear()
        for stem, orig, mask, overlay in self._triples:
            thumb_src = orig
            pm = QPixmap(thumb_src)
            if pm.isNull():
                continue
            thumb = pm.scaled(120, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            it = QListWidgetItem(QIcon(thumb), stem)
            it.setData(Qt.UserRole, stem)
            lw.addItem(it)

    def on_filmstrip_item_clicked(self, item: QListWidgetItem):
        stem = item.data(Qt.UserRole)
        trip = next((t for t in self._triples if t[0] == stem), None)
        if trip is None:
            return
        self._current_trip = trip
        _, orig, mask, overlay = trip
        self._current_result = self._measure(orig, mask)
        self._render_current()

    def _render_current(self, preserve_view=False):
        """(Re)draw the selected frame per the original/overlay toggle, with the
        measurement overlay on top so the caps can be checked against the mask."""
        if self._current_trip is None:
            return
        _, orig, mask, overlay = self._current_trip
        src = overlay if (self._show_overlay and overlay) else orig
        self._show_image(src, preserve_view=preserve_view)
        self._show_result(self._current_result)
        self._draw_measurement(self._current_result)
        if self._show_ocr:
            self._draw_ocr_anchors(self._current_result)

    def _toggle_overlay(self, on):
        self._show_overlay = bool(on)
        self.pushButton_toggle_overlay.setText("Show Original" if on else "Show Overlay")
        self._render_current(preserve_view=True)

    def _show_image(self, path, preserve_view=False):
        """Load an image into the zoomable view. Fits to the viewport unless
        preserve_view is set (used when toggling original/overlay so the zoom
        and pan stay put)."""
        prev = self.graphicsView_display.transform() if preserve_view else None
        pm = QPixmap(path)
        self._scene.clear()
        self._pix_item = None
        if pm.isNull():
            return
        self._pix_item = self._scene.addPixmap(pm)
        self.graphicsView_display.setSceneRect(QRectF(pm.rect()))
        if preserve_view and prev is not None:
            self.graphicsView_display.setTransform(prev)
        else:
            self.graphicsView_display.resetTransform()
            self.graphicsView_display.fitInView(self._pix_item, Qt.KeepAspectRatio)

    def _draw_measurement(self, r):
        """Overlay zero->bottom line + arrowheads + d label + last-number mark
        on the zoomable view (scene coords = image pixels)."""
        from PyQt5.QtWidgets import QGraphicsLineItem
        from PyQt5.QtGui import QColor, QPen
        if self._pix_item is None or r.get("state") != "ok":
            return
        x, yz, sy = r.get("gauge_x"), r.get("zero_y"), r.get("surface_y")
        if x is None or yz is None or sy is None:
            return
        col = QColor(0, 230, 255)
        line = QGraphicsLineItem(x, yz, x, sy)
        line.setPen(QPen(col, 0))          # cosmetic: constant screen width
        line.setZValue(50)
        self._scene.addItem(line)
        cap = 22   # half-length of the horizontal cap, image px
        for cap_y in (yz, sy):
            tick = QGraphicsLineItem(x - cap, cap_y, x + cap, cap_y)
            tick.setPen(QPen(col, 0))   # cosmetic width
            tick.setZValue(51)
            self._scene.addItem(tick)
        self._add_label(f"d = {r['d']:.1f}", x, (yz + sy) / 2.0, col, 10, -8)
        if r.get("last_number") is not None:
            self._add_label(f"{r['last_number']}", x, sy,
                            QColor(255, 210, 90), 10, 12)

    def _add_label(self, text, x, y, color, dx, dy):
        """Constant-on-screen-size label anchored at image point (x, y). The
        offset is in the anchor's unscaled frame so it doesn't drift on zoom."""
        from PyQt5.QtWidgets import QGraphicsEllipseItem, QGraphicsSimpleTextItem, QGraphicsItem
        from PyQt5.QtGui import QPen, QBrush, QColor
        anchor = QGraphicsEllipseItem(-0.5, -0.5, 1, 1)
        anchor.setPen(QPen(QColor(0, 0, 0, 0)))
        anchor.setBrush(QBrush(QColor(0, 0, 0, 0)))
        anchor.setPos(x, y)
        anchor.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        anchor.setZValue(60)
        self._scene.addItem(anchor)
        label = QGraphicsSimpleTextItem(text, anchor)   # child: constant offset
        label.setBrush(QBrush(color))
        label.setPen(QPen(QColor(0, 0, 0), 0.5))
        label.setPos(dx, dy)

    def _toggle_ocr(self, on):
        self._show_ocr = bool(on)
        self.pushButton_toggle_ocr.setText("Hide OCR" if on else "Show OCR")
        self._render_current(preserve_view=True)

    def _draw_ocr_anchors(self, r):
        """Debug overlay: draw every accepted OCR number at its read position."""
        from PyQt5.QtWidgets import QGraphicsEllipseItem, QGraphicsItem
        from PyQt5.QtGui import QColor, QPen, QBrush
        col = QColor(255, 0, 200)
        for a in (r or {}).get("anchors", []):
            dot = QGraphicsEllipseItem(-4, -4, 8, 8)
            dot.setBrush(QBrush(col))
            dot.setPen(QPen(QColor(0, 0, 0), 1))
            dot.setPos(a["x"], a["y"])
            dot.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            dot.setZValue(70)
            self._scene.addItem(dot)
            self._add_label(f"{a['value']:g}", a["x"], a["y"], col, 8, -6)

    def eventFilter(self, obj, event):
        """Mouse-wheel zoom on the image view."""
        if (getattr(self, "_pix_item", None) is not None
                and obj is self.graphicsView_display.viewport()
                and event.type() == QEvent.Wheel):
            factor = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
            self.graphicsView_display.scale(factor, factor)
            return True
        return super().eventFilter(obj, event)

    def _show_result(self, r):
        def _set(w, v):
            if hasattr(self, w):
                getattr(self, w).setText("" if v is None else str(v))
        _set("lineEdit_d", "" if r.get("d") is None else f"{r['d']:.2f}")
        _set("lineEdit_last_number", "" if r.get("last_number") is None else r["last_number"])
        _set("lineEdit_state", r["state"])

    # ------------------------------------------------------------ measurement
    def _measure(self, orig_path, mask_path):
        """Return {height, lowest_number, surface_y, state} for one image."""
        out = {"d": None, "zero_y": None, "surface_y": None, "last_number": None,
               "gauge_x": None, "anchors": [], "state": "na"}
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            out["state"] = "no-mask"
            return out
        H, W = m.shape
        b = (m > 127).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
        if n <= 1:
            out["state"] = "no-gauge"
            return out
        # Largest component = the gauge; ignore specks below the area floor.
        areas = stats[1:, cv2.CC_STAT_AREA]
        gi = 1 + int(np.argmax(areas))
        if stats[gi, cv2.CC_STAT_AREA] < _MIN_GAUGE_FRAC * H * W:
            out["state"] = "no-gauge"
            return out

        mask_g = (lab == gi)
        rows = np.where(mask_g.any(axis=1))[0]
        surface_y = int(rows.max())          # bottom edge = lowest uncovered point
        out["surface_y"] = surface_y

        # Read the scale from THIS frame via OCR (self-registering, movement-proof).
        # self.anchors (JSON) is only a silent optional fallback if OCR fails.
        anchors = self._read_scale_from_gauge(orig_path, mask_g) or self.anchors
        if len(anchors) < 2:
            out["state"] = "ocr-failed"
            return out

        xs_all = np.where(mask_g)[1]
        out["gauge_x"] = float((int(xs_all.min()) + int(xs_all.max())) / 2)
        out["last_number"] = max(anchors, key=lambda a: a["y"])["value"]
        out["anchors"] = anchors
        out.update(self._compute_d(anchors, surface_y))
        return out

    def _compute_d(self, anchors, surface_y):
        """Unsigned distance (gauge units) from the 0 mark down to the staff
        bottom. Units-per-pixel is fit from ABOVE-zero numbers only (the clean
        ascending scale); the below-zero reprints (90,85,...) are excluded. Zero
        is located by an OCR'd 0 if present, else by extrapolating the scale to
        value 0."""
        pts = [(a["y"], a["value"]) for a in anchors]
        a, b = self._robust_line(pts)
        if a is None or abs(a) < 1e-9:
            return {"d": None, "zero_y": None, "state": "no-scale"}
        # Trust an OCR'd 0 only if it agrees with the fitted scale; a "10"/"20"
        # misread as "0" lands above the true mark, so we catch it and
        # extrapolate the true zero from the consistent above-zero numbers.
        y_zero = float(-b / a)                       # scale-consistent zero
        zero = next((q for q in anchors if abs(q["value"]) < 1e-6), None)
        if zero is not None and abs(a * zero["y"] + b) <= self._LINE_INLIER_TOL:
            y_zero = float(zero["y"])                # OCR 0 is consistent — use it
        above = [(y, v) for (y, v) in pts if y <= y_zero]   # above zero in image
        aa, _bb = self._robust_line(above)
        upp = abs(aa) if aa is not None else abs(a)         # units per pixel
        d = abs((surface_y - y_zero) * upp)
        return {"d": float(d), "zero_y": y_zero, "state": "ok"}

    # RANSAC inlier threshold (gauge units). Below-zero reprints sit tens of
    # units off the above-zero line; adjacent marks are ~5 apart, so ~2.5 cleanly
    # separates them. Tuned for this 5-unit gauge; revisit for finer graduations.
    _LINE_INLIER_TOL = 2.5

    @classmethod
    def _robust_line(cls, pts):
        """Dominant line value = a*y + b via RANSAC over all point pairs, so the
        above-zero scale wins even when below-zero reprints are a large fraction.
        Returns (a, b) or (None, None)."""
        import itertools
        if len(pts) < 2:
            return None, None
        ys = np.array([p[0] for p in pts], dtype=float)
        vs = np.array([p[1] for p in pts], dtype=float)
        if len(pts) == 2:
            a, b = np.polyfit(ys, vs, 1)
            return float(a), float(b)
        best_in, best = -1, (None, None)
        for i, j in itertools.combinations(range(len(pts)), 2):
            if ys[i] == ys[j]:
                continue
            a = (vs[j] - vs[i]) / (ys[j] - ys[i])
            b = vs[i] - a * ys[i]
            inl = int((np.abs(a * ys + b - vs) <= cls._LINE_INLIER_TOL).sum())
            if inl > best_in:
                best_in, best = inl, (a, b)
        a, b = best
        if a is None:
            return None, None
        keep = np.abs(a * ys + b - vs) <= cls._LINE_INLIER_TOL
        if int(keep.sum()) >= 2:
            a, b = np.polyfit(ys[keep], vs[keep], 1)   # refine on inliers
        return float(a), float(b)

    def _read_scale_from_gauge(self, orig_path, mask_g):
        """Read the printed numbers on the gauge with EasyOCR and return per-frame
        anchors [{x,y,value}] registered to THIS image (no external calibration).
        A band around the gauge mask is extracted and upscaled, then OCR'd for
        digits; each recognized number's vertical center becomes an anchor.
        Returns None if fewer than two distinct numbers are read confidently."""
        try:
            reader = _get_easyocr_reader()
        except Exception as e:
            print(f"[gauge OCR] EasyOCR unavailable ({e}); no reading.")
            return None
        img = cv2.imread(orig_path)
        if img is None:
            return None
        ys, xs = np.where(mask_g)
        if xs.size == 0:
            return None
        Himg, Wimg = img.shape[:2]
        # Band a bit wider than the mask, since printed digits sit outside the
        # segmented core (the caveat you agreed on).
        x0 = max(0, int(xs.min()) - _OCR_BAND_PAD)
        x1 = min(Wimg, int(xs.max()) + _OCR_BAND_PAD)
        y0 = max(0, int(ys.min())); y1 = min(Himg, int(ys.max()))
        band = img[y0:y1, x0:x1]
        if band.size == 0:
            return None
        # Upscale narrow bands — OCR is much better on larger glyphs.
        scale = max(1, int(round(320.0 / max(1, band.shape[1]))))
        if scale > 1:
            band = cv2.resize(band, (band.shape[1] * scale, band.shape[0] * scale),
                              interpolation=cv2.INTER_CUBIC)
        try:
            results = reader.readtext(band, detail=1, paragraph=False,
                                      allowlist="0123456789-")
        except Exception as e:
            print(f"[gauge OCR] readtext failed ({e}).")
            return None
        gx = float((int(xs.min()) + int(xs.max())) / 2)
        anchors = []
        for bbox, text, conf in results:
            val = self._parse_number(text)
            if val is None or conf < _OCR_MIN_CONF:
                continue
            if not (_OCR_VALUE_MIN <= val <= _OCR_VALUE_MAX):
                continue          # drop implausible reads (merged digits, ticks)
            cy = sum(pt[1] for pt in bbox) / 4.0 / scale   # back to band coords
            anchors.append({"x": gx, "y": float(y0 + cy), "value": float(val)})
        if len({a["value"] for a in anchors}) < 2:
            return None
        return anchors

    @staticmethod
    def _parse_number(text):
        """Parse an OCR token to an int (keeps a leading minus). None if no digits."""
        s = str(text).strip()
        neg = s.startswith("-")
        digits = "".join(ch for ch in s if ch.isdigit())
        if not digits:
            return None
        try:
            v = int(digits)
            return -v if neg else v
        except ValueError:
            return None

    @staticmethod
    def _interp_value(y, anchors):
        pts = sorted(((a["y"], a["value"]) for a in anchors), key=lambda t: t[0])
        if len(pts) < 2:
            return None
        ys = [p[0] for p in pts]
        if y <= ys[0]:
            (y0, v0), (y1, v1) = pts[0], pts[1]
        elif y >= ys[-1]:
            (y0, v0), (y1, v1) = pts[-2], pts[-1]
        else:
            (y0, v0), (y1, v1) = pts[0], pts[1]
            for i in range(len(pts) - 1):
                if pts[i][0] <= y <= pts[i + 1][0]:
                    (y0, v0), (y1, v1) = pts[i], pts[i + 1]
                    break
        if y1 == y0:
            return v0
        return v0 + (v1 - v0) * (y - y0) / (y1 - y0)

    # -------------------------------------------------------------- calibration
    def _calib_path(self):
        return os.path.join(self.folder, CALIB_NAME) if self.folder else None

    def _load_calibration(self):
        self.anchors = []
        path = self._calib_path()
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    self.anchors = json.load(f).get("anchors", [])
            except Exception as e:
                QMessageBox.warning(self, "Calibration", f"Could not read {CALIB_NAME}:\n{e}")

    # ------------------------------------------------------------------ export
    def export_measurements(self):
        if not self._triples:
            QMessageBox.information(self, "Export", "Load a predictions folder first.")
            return
        rows = []
        for stem, orig, mask, overlay in self._triples:
            r = self._measure(orig, mask)
            rows.append({
                "image": os.path.basename(orig),
                "timestamp": self._timestamp_from_name(stem),
                "d": None if r.get("d") is None else round(r["d"], 3),
                "last_number": r.get("last_number"),
                "zero_y": r.get("zero_y"),
                "surface_y": r.get("surface_y"),
                "state": r["state"],
            })
        df = pd.DataFrame(rows, columns=["image", "timestamp", "d",
                                         "last_number", "zero_y", "surface_y", "state"])
        prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(self.folder, f"{prefix}_gauge_measurements.csv")
        try:
            df.to_csv(out_path, index=False)
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", str(e))
            return
        ok = sum(1 for r in rows if r["state"] == "ok")
        QMessageBox.information(
            self, "Export complete",
            f"{len(rows)} images, {ok} with a reading.\n\nSaved:\n{out_path}")

    @staticmethod
    def _timestamp_from_name(stem):
        """NEON encodes time as ..._YYYY_MM_DD_HHMMSS. Returns ISO or ''."""
        m = re.search(r"(\d{4})_(\d{2})_(\d{2})_(\d{2})(\d{2})(\d{2})", stem)
        if not m:
            return ""
        y, mo, d, hh, mm, ss = m.groups()
        try:
            return datetime(int(y), int(mo), int(d), int(hh), int(mm), int(ss)).isoformat()
        except ValueError:
            return ""


# --------------------------------------------------------------- standalone run
def _standalone():
    """Run the tab by itself for testing (loads the .ui next to this file)."""
    import sys
    from PyQt5 import uic
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    ui_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "gauge_measurements_tab.ui")
    w = GaugeMeasurementsTab()
    uic.loadUi(ui_path, w)
    w.wire_connections()
    w.setWindowTitle("Extract Gauge Measurements (standalone)")
    w.resize(1100, 850)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    _standalone()


# ----------------------------------------------------------------------------
# Plugin manifest — lets the ML dialog load this file as a tab when it is
# placed in the application's plugins folder (app_identity.PLUGINS_DIR) (alongside gauge_measurements_tab.ui).
# ----------------------------------------------------------------------------
PLUGIN = {
    "title": "Extract Gauge Measurements",
    "class": "GaugeMeasurementsTab",
    "ui": "gauge_measurements_tab.ui",
    "post": ["wire_connections"],
    "plugin_lib": "1.0",
    "api_version": 1,
}

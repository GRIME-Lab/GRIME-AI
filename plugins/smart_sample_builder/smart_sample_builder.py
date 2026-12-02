#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# smart_sample_builder.py
#
# Plugin: Smart Sample Builder (proof of concept, phase 1: USGS).
#
# Give a location (lat, lon, a HIVIS camera ID, or a USGS site); the builder finds the HIVIS
# cameras and USGS sensor series near it, measures their coverage, suggests a time window and
# alignment tolerances, and packages one self-contained Smart Sample: images, sensor readings,
# each image matched to the readings, ground truth labels, quality flags, manifests
# (Croissant, RO-Crate or both), provenance and a fitness report.
#
#   Find Data        cameras and sensor series near the location     (Data Found tab)
#   Check Coverage   image lists and readings, coverage, suggestions  (Coverage, Suggestions tabs)
#   Build Sample     download, quality check, align, package          (Sample Contents tab)
#
# The pipeline is in smart_sample_core.py and has no Qt. Sensors are found with the Camera Sensor
# Links plugin's search, so that plugin must be installed. Readings come from the USGS Water
# Data APIs through the dataretrieval package.

import re
from datetime import date, datetime, time, timedelta
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QDate, QTime, QRectF, QSize
from PyQt5.QtGui import QFont, QPainter, QColor, QPen
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QPushButton, QPlainTextEdit,
                             QFileDialog, QMessageBox, QTabWidget, QLineEdit, QFormLayout, QDoubleSpinBox,
                             QSpinBox, QCheckBox, QComboBox, QDateEdit, QTimeEdit, QSplitter, QTableWidget,
                             QTableWidgetItem, QHeaderView, QSizePolicy, QAbstractItemView, QTreeWidget,
                             QTreeWidgetItem, QScrollArea, QProgressBar)

from appcore.plugins import plugin_settings, plugins_folder

import smart_sample_alignment as alignment
import smart_sample_core as builder_core
from smart_sample_core import FORMATS, FORMAT_BOTH, Cancelled
from smart_sample_common import KIND_CAMERA, KIND_SENSOR, seconds_text, utc_text
from smart_sample_usgs import load_usgs_key

PLUGIN = {
    "title":       "Smart Sample Builder",
    "class":       "SmartSampleBuilderTab",
    "description": "Build a Smart Sample (images, sensors, ground truth, manifests) for a location",
    "surface":     "tools",
    "size":        [1450, 900],
    "plugin_lib":  "1.0",
    "api_version": 2,
}

# Tuning values and remembered choices. Every one can be changed in the settings file.
DEFAULTS = {
    "location_text":              "",
    "radius_km":                  1.0,        # cameras and sensors within this straight-line distance
    "river_km":                   1.0,        # stream gages within this distance up or down the river
    "include_hidden_cameras":     False,
    "use_time_range":             False,      # off: the analysis period is the cameras' whole image record
    "range_start":                "",
    "range_end":                  "",
    "image_all_day":              True,
    "image_start_time":           "10:00:00", # local daily image window, when not all day
    "image_end_time":             "14:00:00",
    "coverage_threshold_percent": 80.0,       # starting value; see the architecture document's open decisions
    "tolerance_fraction":         0.5,        # suggested tolerance = this x a series' reporting interval
    "gap_factor":                 2.0,        # gap rule when USGS gives no data_gap_interval
    "alignment_method":           alignment.METHOD_NEAREST,
    "window_minutes":             30.0,       # width of the Window average window
    "run_quality":                True,
    "quality_check":              {},         # ImageQualityAnalyzer settings; empty = its own defaults
    "manifest_format":            FORMAT_BOTH,
    "creator_name":               "",
    "creator_is_person":          True,
    "publisher_name":             "University of Nebraska-Lincoln",   # organization publishing the samples
    "publisher_url":              "https://www.unl.edu",
    "output_folder":              "",
    # ground truth rules
    "ground_truth_approval_values": ["Approved"],   # approval statuses that make a reading ground truth
    "computed_parameter_codes":   ["00060"],  # parameters USGS computes from other measurements (discharge)
    # manifest text
    "license_url":                "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
    "license_name":               "USGS-authored or produced data and information are in the public domain",
    "license_text":               ("USGS images and data are in the public domain. See "
                                   "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits"),
    "sample_url":                 "",
    "keywords":                   ["Smart Sample", "time-lapse imagery", "USGS HIVIS", "hydrology",
                                   "ground truth", "AI-ready"],
    # sources
    "nims_url":                   "https://api.waterdata.usgs.gov/nims/v0",
    "image_folder_field":         "overlayDir",   # camera list field naming the image folder (overlayDir, smallDir)
    "first_image_list_keys":      5,
    "s3_page_keys":               1000,
    "readings_chunk_days":        365,
    "request_timeout_s":          120,
    "retries":                    2,
    "retry_wait_s":               3.0,
    # window
    "left_panel_width":           400,
    "status_lines":               3,
    "header_color":               "#cfe2f3",
    "header_border_color":        "#4682b4",
    "step_done_color":            "#2e8b57",  # a finished step's button becomes a ghost button in this green
    "coverage_met_color":         "#3b7dd8",
    "coverage_unmet_color":       "#eeeeee",
    "coverage_row_height":        16,
    "coverage_label_max_fraction": 0.45,
    "your_value_column_width":    150,        # Suggestions tab: room to type an override
    "why_column_width":           150,     # stream labels take at most this share of the coverage view
}

DISTANCE_RANGE_KM = (0.01, 1000.0)
PERCENT_RANGE = (1.0, 100.0)
FRACTION_RANGE = (0.01, 10.0)
WINDOW_MINUTES_RANGE = (1.0, 1440.0)
DATE_FORMAT = "yyyy-MM-dd"
TIME_FORMAT = "HH:mm"

FOUND_COLUMNS = ["Camera / Site / Series", "ID", "Distance (km)", "How Found", "First (UTC)", "Last (UTC)",
                 "In Geoconnex"]
SUGGESTION_COLUMNS = ["Item", "Suggested", "Reason", "Decision", "Your Value", "Why"]
COVERAGE_COLUMNS = ["Stream", "Interval", "Days Meeting Threshold", "First", "Last", "Gaps"]
DECISION_ACCEPT = "Accept"
DECISION_OVERRIDE = "Override"

STYLE = """
QWidget { color: black; }
QGroupBox { border: 1px solid #b0b0b0; border-radius: 8px; margin-top: 10px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit, QTimeEdit, QPlainTextEdit, QTableWidget, QTreeWidget,
QPushButton { border: 1px solid #b0b0b0; border-radius: 6px; padding: 3px; }
QPushButton:hover { background: #e8eef7; }
"""


# ======================================================================================================================
# Workers
# ======================================================================================================================
class StepWorker(QThread):
    """Runs one builder step off the GUI thread."""
    status = pyqtSignal(str)
    progress = pyqtSignal(int, int)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, step):
        super().__init__()
        self._step = step
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def is_cancelled(self):
        return self._cancel

    def run(self):
        try:
            self.done.emit(self._step(self))
        except Cancelled:
            self.failed.emit("Cancelled.")
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.failed.emit(f"{type(e).__name__}: {e}")


# ======================================================================================================================
# Coverage view
# ======================================================================================================================
class CoverageView(QWidget):
    """One row of days per stream: filled where the stream meets the coverage threshold. The window outlined."""

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self._s = settings
        self._result = None
        self._window = None
        self.setMinimumHeight(60)

    def set_result(self, result, window):
        self._result, self._window = result, window
        rows = len(result.streams) if result else 0
        self.setMinimumHeight(40 + rows * (int(self._s["coverage_row_height"]) + 6))
        self.update()

    def sizeHint(self):
        return QSize(800, self.minimumHeight())

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.white)
        r = self._result
        if not r or not r.days:
            p.setPen(Qt.black)
            p.drawText(self.rect(), Qt.AlignCenter, "Check Coverage to see each stream's coverage by day.")
            return
        widest = max(p.fontMetrics().horizontalAdvance(c.stream.label) for c in r.streams) + 12
        lw = min(widest, int(self.width() * float(self._s["coverage_label_max_fraction"])))
        rh = int(self._s["coverage_row_height"])
        top, gap, right = 24, 6, 12
        plot_w = max(50, self.width() - lw - right)
        cw = plot_w / len(r.days)
        met_c, unmet_c = QColor(self._s["coverage_met_color"]), QColor(self._s["coverage_unmet_color"])
        p.setPen(Qt.black)
        p.drawText(lw, 16, str(r.days[0]))
        p.drawText(QRectF(lw, 2, plot_w, 18), Qt.AlignRight, str(r.days[-1]))
        for i, c in enumerate(r.streams):
            y = top + i * (rh + gap)
            p.setPen(Qt.black)
            p.drawText(QRectF(0, y, lw - 8, rh), Qt.AlignVCenter | Qt.AlignLeft,
                       p.fontMetrics().elidedText(c.stream.label, Qt.ElideRight, lw - 8))
            p.fillRect(QRectF(lw, y, plot_w, rh), unmet_c)
            run = None
            for j, d in enumerate(r.days + [None]):
                ok = d is not None and c.met(d, r.threshold)
                if ok and run is None:
                    run = j
                if not ok and run is not None:
                    p.fillRect(QRectF(lw + run * cw, y, (j - run) * cw, rh), met_c)
                    run = None
        if self._window and self._window[0] in r.days and self._window[1] in r.days:
            i0, i1 = r.days.index(self._window[0]), r.days.index(self._window[1])
            p.setPen(QPen(Qt.black, 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(lw + i0 * cw, top - 3, (i1 - i0 + 1) * cw, len(r.streams) * (rh + gap)))
        p.end()


# ======================================================================================================================
# Plugin widget
# ======================================================================================================================
class SmartSampleBuilderTab(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(STYLE)
        self._settings = plugin_settings(__file__, DEFAULTS)
        self._builder = None
        self._found = []
        self._analysis = None
        self._analysis_selection = None
        self._worker = None
        self._build_ui()

    # ------------------------------------------------------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------------------------------------------------------
    def _build_ui(self):
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._build_left_panel())
        splitter.addWidget(scroll)

        self._tabs = QTabWidget()
        self._found_tree = QTreeWidget()
        self._found_tree.setColumnCount(len(FOUND_COLUMNS))
        self._found_tree.setHeaderLabels(FOUND_COLUMNS)
        self._found_tree.setAlternatingRowColors(True)
        self._style_header(self._found_tree.header())
        self._found_tree.itemChanged.connect(self._on_found_checked)
        self._tabs.addTab(self._found_tree, "Data Found")

        cov_page = QWidget()
        cv = QVBoxLayout(cov_page)
        self._coverage_view = CoverageView(self._settings)
        cov_scroll = QScrollArea()
        cov_scroll.setWidgetResizable(True)
        cov_scroll.setWidget(self._coverage_view)
        cv.addWidget(cov_scroll, 2)
        self._coverage_table = self._make_table(COVERAGE_COLUMNS)
        cv.addWidget(self._coverage_table, 1)
        self._tabs.addTab(cov_page, "Coverage")

        self._suggest_table = self._make_table(SUGGESTION_COLUMNS)
        self._suggest_table.setEditTriggers(QAbstractItemView.AllEditTriggers)
        self._suggest_table.itemChanged.connect(lambda _i: self._refresh_contents())
        self._tabs.addTab(self._suggest_table, "Suggestions")

        self._contents_tree = QTreeWidget()
        self._contents_tree.setColumnCount(3)
        self._contents_tree.setHeaderLabels(["Folder / File", "Files", "Size"])
        self._style_header(self._contents_tree.header())
        self._tabs.addTab(self._contents_tree, "Sample Contents")

        splitter.addWidget(self._tabs)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([int(self._settings["left_panel_width"]), 1050])
        layout.addWidget(splitter, 1)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        status = QGroupBox("Status")
        sv = QVBoxLayout(status)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setFont(QFont("Courier", 8))
        self._log.setFixedHeight(int(self._log.fontMetrics().lineSpacing() * int(self._settings["status_lines"])
                                     + 3 * self._log.document().documentMargin()
                                     + 2 * self._log.frameWidth()))
        sv.addWidget(self._log)
        status.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        layout.addWidget(status)

    def _make_table(self, columns):
        t = QTableWidget(0, len(columns))
        t.setHorizontalHeaderLabels(columns)
        t.verticalHeader().setVisible(False)
        t.setAlternatingRowColors(True)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.horizontalHeader().setStretchLastSection(True)
        self._style_header(t.horizontalHeader())
        return t

    def _form(self, title):
        box = QGroupBox(title)
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)
        return box, form

    def _build_left_panel(self):
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 6, 0)
        s = self._settings

        box, form = self._form("Location")
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self._location_edit = QLineEdit()
        self._location_edit.setPlaceholderText("lat, lon  or  camera ID  or  USGS site")
        self._location_edit.setMinimumWidth(240)
        s.bind(self._location_edit, "location_text")
        form.addRow("Where:", self._location_edit)
        v.addWidget(box)

        box, form = self._form("Search")
        self._radius_spin = self._double_spin("radius_km", DISTANCE_RANGE_KM, " km", 2)
        self._radius_spin.setToolTip("Cameras and sensors within this straight-line distance")
        form.addRow("Within radius:", self._radius_spin)
        self._river_spin = self._double_spin("river_km", DISTANCE_RANGE_KM, " km", 2)
        self._river_spin.setToolTip("Stream gages within this distance up or down the river")
        form.addRow("Along river:", self._river_spin)
        hidden = QCheckBox("Include hidden cameras")
        s.bind(hidden, "include_hidden_cameras")
        form.addRow(hidden)
        v.addWidget(box)

        box, form = self._form("Time range")
        self._range_chk = QCheckBox("Limit to these dates")
        self._range_chk.setToolTip("Off: the whole image record of the selected cameras is analysed")
        s.bind(self._range_chk, "use_time_range")
        form.addRow(self._range_chk)
        self._start_date, self._end_date = QDateEdit(), QDateEdit()
        for edit, key, fallback in ((self._start_date, "range_start", date.today() - timedelta(days=365)),
                                    (self._end_date, "range_end", date.today())):
            edit.setCalendarPopup(True)
            edit.setDisplayFormat(DATE_FORMAT)
            d = date.fromisoformat(s[key]) if s[key] else fallback
            edit.setDate(QDate(d.year, d.month, d.day))
            edit.dateChanged.connect(lambda qd, k=key: self._save(k, qd.toString(DATE_FORMAT)))
        form.addRow("Start:", self._start_date)
        form.addRow("End:", self._end_date)
        self._range_chk.toggled.connect(self._on_range_toggled)
        self._on_range_toggled(self._range_chk.isChecked())
        v.addWidget(box)

        box, form = self._form("Images (local time)")
        self._all_day_chk = QCheckBox("All day")
        s.bind(self._all_day_chk, "image_all_day")
        form.addRow(self._all_day_chk)
        self._start_time, self._end_time = QTimeEdit(), QTimeEdit()
        for edit, key in ((self._start_time, "image_start_time"), (self._end_time, "image_end_time")):
            edit.setDisplayFormat(TIME_FORMAT)
            t = time.fromisoformat(s[key])
            edit.setTime(QTime(t.hour, t.minute, t.second))
            edit.timeChanged.connect(lambda qt, k=key: self._save(k, qt.toString("HH:mm:ss")))
        form.addRow("From:", self._start_time)
        form.addRow("To:", self._end_time)
        self._all_day_chk.toggled.connect(self._on_all_day_toggled)
        self._on_all_day_toggled(self._all_day_chk.isChecked())
        v.addWidget(box)

        box, form = self._form("Coverage")
        self._threshold_spin = self._double_spin("coverage_threshold_percent", PERCENT_RANGE, " %", 1)
        self._threshold_spin.setToolTip("A day counts when a stream has at least this share of its expected "
                                        "images or readings")
        form.addRow("Threshold:", self._threshold_spin)
        self._tol_spin = self._double_spin("tolerance_fraction", FRACTION_RANGE, " x interval", 2)
        self._tol_spin.setToolTip("Suggested tolerance as a fraction of each series' reporting interval")
        form.addRow("Tolerance:", self._tol_spin)
        v.addWidget(box)

        box, form = self._form("Alignment")
        self._method_combo = QComboBox()
        self._method_combo.addItems(alignment.METHODS)
        self._method_combo.setCurrentText(s["alignment_method"])
        self._method_combo.currentTextChanged.connect(lambda t: self._save("alignment_method", t))
        self._method_combo.setToolTip("Only Nearest reading keeps a value as it was measured, so only it can "
                                      "give ground truth")
        form.addRow("Method:", self._method_combo)
        self._window_spin = self._double_spin("window_minutes", WINDOW_MINUTES_RANGE, " min", 0)
        self._window_spin.setToolTip("Window average: width of the window centred on each image")
        form.addRow("Window:", self._window_spin)
        v.addWidget(box)

        box, form = self._form("Sample")
        self._qc_chk = QCheckBox("Quality-check images")
        s.bind(self._qc_chk, "run_quality")
        form.addRow(self._qc_chk)
        self._format_combo = QComboBox()
        self._format_combo.addItems(FORMATS)
        self._format_combo.setCurrentText(s["manifest_format"])
        self._format_combo.currentTextChanged.connect(lambda t: self._save("manifest_format", t))
        form.addRow("Manifest:", self._format_combo)
        self._creator_edit = QLineEdit()
        self._creator_edit.setPlaceholderText("Your name")
        s.bind(self._creator_edit, "creator_name")
        form.addRow("Built by:", self._creator_edit)
        v.addWidget(box)

        out = QGroupBox("Output folder")
        orow = QHBoxLayout(out)
        self._folder_lbl = QLabel(s["output_folder"] or "No folder selected")
        self._folder_lbl.setWordWrap(True)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        orow.addWidget(self._folder_lbl, 1)
        orow.addWidget(browse)
        v.addWidget(out)

        self._find_btn = QPushButton("Find Data")
        self._find_btn.clicked.connect(self._find)
        self._coverage_btn = QPushButton("Check Coverage")
        self._coverage_btn.setEnabled(False)
        self._coverage_btn.clicked.connect(self._check_coverage)
        self._build_btn = QPushButton("Build Sample")
        self._build_btn.setEnabled(False)
        self._build_btn.clicked.connect(self._build)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._cancel)
        self._steps = [self._find_btn, self._coverage_btn, self._build_btn]
        for b in (self._find_btn, self._coverage_btn, self._build_btn, self._cancel_btn):
            v.addWidget(b)
        v.addStretch()
        return panel

    def _double_spin(self, key, rng, suffix, decimals):
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(*rng)
        spin.setSuffix(suffix)
        self._settings.bind(spin, key)
        return spin

    def _style_header(self, hdr):
        hdr.setStyleSheet(
            f"QHeaderView::section {{ background-color: {self._settings['header_color']}; color: #000000;"
            f" font-weight: bold; padding: 4px; border: none;"
            f" border-right: 1px solid {self._settings['header_border_color']};"
            f" border-bottom: 1px solid {self._settings['header_border_color']}; }}")

    def _mark_done(self, button, done):
        """A finished step's button turns into a green ghost button; an unfinished one keeps the normal look."""
        c = self._settings["step_done_color"]
        button.setStyleSheet(f"QPushButton {{ background-color: transparent; color: {c}; border: 1px solid {c}; "
                             f"border-radius: 6px; padding: 3px; font-weight: bold; }}"
                             f"QPushButton:hover {{ background-color: {c}; color: white; }}" if done else "")

    def _reset_steps_from(self, button):
        """Mark this step and every step after it as not done."""
        for b in self._steps[self._steps.index(button):]:
            self._mark_done(b, False)

    def _save(self, key, value):
        self._settings[key] = value
        self._settings.save()

    def _on_range_toggled(self, on):
        self._start_date.setEnabled(on)
        self._end_date.setEnabled(on)

    def _on_all_day_toggled(self, on):
        self._start_time.setEnabled(not on)
        self._end_time.setEnabled(not on)

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Output folder", self._settings["output_folder"]
                                                  or str(Path(plugins_folder()).parent))
        if folder:
            self._save("output_folder", folder)
            self._folder_lbl.setText(folder)

    # ------------------------------------------------------------------------------------------------------------------
    # Running steps
    # ------------------------------------------------------------------------------------------------------------------
    def _busy(self, on):
        self._find_btn.setEnabled(not on)
        self._coverage_btn.setEnabled(not on and bool(self._found))
        self._build_btn.setEnabled(not on and self._analysis is not None)
        self._cancel_btn.setEnabled(on)
        self._progress.setVisible(on)
        self._progress.setValue(0)

    def _start(self, step, done):
        worker = StepWorker(step)
        worker.status.connect(self._log.appendPlainText)
        worker.progress.connect(lambda d, t: self._progress.setValue(int(d * 100 / t) if t else 0))
        worker.done.connect(lambda result: (self._busy(False), done(result)))
        worker.failed.connect(lambda msg: (self._busy(False), self._log.appendPlainText(f"Stopped: {msg}")))
        self._worker = worker
        self._busy(True)
        worker.start()

    def _cancel(self):
        if self._worker is not None and self._worker.isRunning():
            self._log.appendPlainText("Cancelling after the current request…")
            self._worker.cancel()

    def _new_builder(self, worker):
        key = load_usgs_key()
        if not key:
            worker.status.emit("No USGS API key stored; using the lower anonymous rate limit.")
        return builder_core.SmartSampleBuilder(dict(self._settings), key, worker.status.emit, worker.progress.emit,
                                               worker.is_cancelled)

    # ---- Find --------------------------------------------------------------------------------------------------------
    def _find(self):
        text = self._location_edit.text().strip()
        if not text:
            QMessageBox.warning(self, PLUGIN["title"], "Enter a location: lat, lon, a HIVIS camera ID or a USGS site.")
            return
        self._analysis = None
        self._clear_results()
        self._reset_steps_from(self._find_btn)

        def step(worker):
            builder = self._new_builder(worker)
            builder.find(text)
            return builder
        self._start(step, self._on_found)

    def _on_found(self, builder):
        self._mark_done(self._find_btn, True)
        self._builder = builder
        self._found = builder.found
        self._fill_found_tree()
        self._busy(False)
        n_cam = sum(1 for c in self._found if c.kind == KIND_CAMERA)
        if not n_cam:
            self._log.appendPlainText("No camera within the radius; widen it, or choose another location.")
        else:
            self._log.appendPlainText("Uncheck anything to leave out, then Check Coverage.")

    def _fill_found_tree(self):
        tree = self._found_tree
        tree.blockSignals(True)
        tree.clear()
        cams = QTreeWidgetItem(["Cameras"])
        sens = QTreeWidgetItem(["Sensor series"])
        for item in (cams, sens):
            f = item.font(0)
            f.setBold(True)
            item.setFont(0, f)
        sites = {}
        for c in self._found:
            row = [c.label, c.id, f"{c.distance_km:.3f}" if c.distance_km is not None else "", c.how_found,
                   utc_text(c.first_utc), utc_text(c.last_utc),
                   "Yes" if c.geoconnex_uri else ("Not checked" if c.details.get("in_geoconnex") is None
                                                  and c.kind == KIND_SENSOR else ("No" if c.kind == KIND_SENSOR else ""))]
            item = QTreeWidgetItem(row)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked)
            item.setData(0, Qt.UserRole, c.key)
            if c.kind == KIND_CAMERA:
                cams.addChild(item)
            else:
                parent = sites.get(c.site_id)
                if parent is None:
                    parent = QTreeWidgetItem([c.site_id, "", f"{c.distance_km:.3f}" if c.distance_km is not None
                                              else "", c.how_found, "", "", ""])
                    sites[c.site_id] = parent
                    sens.addChild(parent)
                parent.addChild(item)
        tree.addTopLevelItem(cams)
        tree.addTopLevelItem(sens)
        tree.expandAll()
        for col in range(tree.columnCount()):
            tree.resizeColumnToContents(col)
        tree.blockSignals(False)
        self._tabs.setCurrentWidget(tree)

    def _selected(self):
        keys = set()

        def walk(item):
            k = item.data(0, Qt.UserRole)
            if k and item.checkState(0) == Qt.Checked:
                keys.add(k)
            for i in range(item.childCount()):
                walk(item.child(i))
        for i in range(self._found_tree.topLevelItemCount()):
            walk(self._found_tree.topLevelItem(i))
        return [c for c in self._found if c.key in keys]

    def _on_found_checked(self, _item, _col):
        if self._analysis is not None and {c.key for c in self._selected()} != self._analysis_selection:
            self._analysis = None
            self._build_btn.setEnabled(False)
            self._reset_steps_from(self._coverage_btn)
            self._log.appendPlainText("Selection changed; Check Coverage again before building.")

    # ---- Coverage ----------------------------------------------------------------------------------------------------
    def _user_range(self):
        if not self._range_chk.isChecked():
            return None
        a, b = self._start_date.date().toPyDate(), self._end_date.date().toPyDate()
        return (a, b) if a <= b else (b, a)

    def _check_coverage(self):
        selected = self._selected()
        if not any(c.kind == KIND_CAMERA for c in selected):
            QMessageBox.warning(self, PLUGIN["title"], "Check at least one camera; a Smart Sample is built around "
                                                      "its images.")
            return
        rng = self._user_range()
        builder = self._builder
        builder.s.update(dict(self._settings))       # threshold, tolerance, image window as now set

        def step(worker):
            builder.status, builder.progress, builder.cancelled = (worker.status.emit, worker.progress.emit,
                                                                   worker.is_cancelled)
            builder.cameras.status = builder.sensors.status = worker.status.emit
            return builder.check_coverage(selected, rng)
        self._pending_selection = {c.key for c in selected}
        self._start(step, self._on_coverage)

    def _on_coverage(self, result):
        self._mark_done(self._coverage_btn, True)
        self._reset_steps_from(self._build_btn)
        self._analysis = result
        self._analysis_selection = self._pending_selection
        self._fill_coverage(result)
        self._fill_suggestions(result)
        self._refresh_contents()
        self._busy(False)
        self._tabs.setCurrentWidget(self._suggest_table)
        self._log.appendPlainText("Accept or override each suggestion, then Build Sample.")

    def _fill_coverage(self, result):
        self._coverage_view.set_result(result, result.window)
        t = self._coverage_table
        t.setRowCount(len(result.streams))
        for r, c in enumerate(result.streams):
            first = utc_text(c.first) if hasattr(c.first, "hour") else (str(c.first) if c.first else "")
            last = utc_text(c.last) if hasattr(c.last, "hour") else (str(c.last) if c.last else "")
            vals = [c.stream.label, seconds_text(c.interval_s) if c.interval_s else
                    ("1 day" if c.stream.kind == "daily" else ""),
                    f"{c.days_met(result.days, result.threshold)} of {len(result.days)}", first, last, len(c.gaps)]
            for col, v in enumerate(vals):
                t.setItem(r, col, QTableWidgetItem(str(v)))
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def _fill_suggestions(self, result):
        t = self._suggest_table
        t.blockSignals(True)
        t.setRowCount(len(result.suggestions))
        for r, sug in enumerate(result.suggestions):
            for col, v in enumerate((sug["item"], sug["suggested_text"], sug["reason"])):
                item = QTableWidgetItem(v)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if col == 0:
                    item.setData(Qt.UserRole, sug)
                t.setItem(r, col, item)
            combo = QComboBox()
            combo.addItems([DECISION_ACCEPT, DECISION_OVERRIDE])
            if sug["suggested"] is None:
                combo.setCurrentText(DECISION_OVERRIDE)
            combo.currentTextChanged.connect(lambda _t: self._refresh_contents())
            t.setCellWidget(r, 3, combo)
            your = QTableWidgetItem("")
            if sug["id"] == "window":
                your.setToolTip("Used when Override is chosen (YYYY-MM-DD to YYYY-MM-DD)")
            elif sug["id"].startswith("include|"):
                your.setFlags(your.flags() & ~Qt.ItemIsEditable)
                your.setToolTip("Override keeps the stream; its values will all be missing")
            else:
                your.setToolTip("Used when Override is chosen (minutes)")
            t.setItem(r, 4, your)
            t.setItem(r, 5, QTableWidgetItem(""))
        t.setWordWrap(True)
        hdr = t.horizontalHeader()
        hdr.setStretchLastSection(False)
        for col, mode in enumerate((QHeaderView.Stretch, QHeaderView.ResizeToContents, QHeaderView.Stretch,
                                    QHeaderView.ResizeToContents, QHeaderView.Interactive, QHeaderView.Interactive)):
            hdr.setSectionResizeMode(col, mode)
        hdr.resizeSection(4, int(self._settings["your_value_column_width"]))
        hdr.resizeSection(5, int(self._settings["why_column_width"]))
        t.resizeRowsToContents()
        t.blockSignals(False)

    # ---- Choices -----------------------------------------------------------------------------------------------------
    def _choices(self, strict):
        """The user's decisions; with strict, raises ValueError on an override that cannot be read."""
        t = self._suggest_table
        window, tolerances, decisions, left_out = None, {}, [], set()
        for r in range(t.rowCount()):
            sug = t.item(r, 0).data(Qt.UserRole)
            decision = t.cellWidget(r, 3).currentText()
            your = (t.item(r, 4).text() if t.item(r, 4) else "").strip()
            why = (t.item(r, 5).text() if t.item(r, 5) else "").strip()
            if sug["id"] == "window":
                if decision == DECISION_ACCEPT and sug["suggested"]:
                    value = tuple(date.fromisoformat(x) for x in sug["suggested"])
                else:
                    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})\s*(?:to|/|,)\s*(\d{4}-\d{2}-\d{2})", your)
                    if not m:
                        if strict:
                            raise ValueError("Time window: enter 'YYYY-MM-DD to YYYY-MM-DD' in Your Value.")
                        continue
                    a, b = date.fromisoformat(m.group(1)), date.fromisoformat(m.group(2))
                    value = (a, b) if a <= b else (b, a)
                window = value
                used = f"{value[0]} to {value[1]}"
            elif sug["id"].startswith("include|"):
                if decision == DECISION_ACCEPT:
                    left_out.add(sug["id"].split("|", 1)[1])
                used = "Left out" if decision == DECISION_ACCEPT else "Kept"
            else:
                key = sug["id"].split("|", 1)[1]
                if decision == DECISION_ACCEPT and sug["suggested"] is not None:
                    value = float(sug["suggested"])
                else:
                    try:
                        value = float(your) * 60.0
                        if value <= 0:
                            raise ValueError
                    except ValueError:
                        if strict:
                            raise ValueError(f"{sug['item']}: enter a positive number of minutes in Your Value.")
                        continue
                tolerances[key] = value
                used = seconds_text(value)
            decisions.append({"Item": sug["item"], "Suggested": sug["suggested_text"], "Reason": sug["reason"],
                              "Decision": "Accepted" if decision == DECISION_ACCEPT else "Overridden",
                              "Used": used, "Why": why})
        return window, tolerances, decisions, left_out

    def _refresh_contents(self):
        tree = self._contents_tree
        tree.clear()
        if self._analysis is None or self._builder is None:
            return
        window, _tol, _dec, left_out = self._choices(strict=False)
        if not window:
            tree.addTopLevelItem(QTreeWidgetItem(["Choose a time window on the Suggestions tab", "", ""]))
            return
        selected = [c for c in self._found if c.key in (self._analysis_selection or set()) and c.key not in left_out]
        for c in selected:
            if c.kind == KIND_CAMERA:
                imgs = self._builder.images_in_window(c, window)
                size = sum(i["size"] for i in imgs)
                tree.addTopLevelItem(QTreeWidgetItem([f"images/{c.id}/", f"{len(imgs):,}",
                                                      f"{size / 1e6:,.1f} MB"]))
        n_series = sum(1 for c in selected if c.kind == KIND_SENSOR)
        for name, files in (("sensors/", n_series), ("ground_truth/sensors/", "up to " + str(n_series)),
                            ("aligned/Image_Sensor_Table.csv", 1), ("aligned/Series_Key.csv", 1),
                            ("derived/quality_flags/", "per camera" if self._qc_chk.isChecked() else 0),
                            ("Fitness_Report.html", 1), ("README.txt", 1), ("Provenance.json", 1), ("raw/", "")):
            tree.addTopLevelItem(QTreeWidgetItem([name, str(files), ""]))
        fmt = self._format_combo.currentText()
        if fmt in (builder_core.FORMAT_BOTH, builder_core.FORMAT_CROISSANT):
            tree.addTopLevelItem(QTreeWidgetItem(["croissant.json", "1", ""]))
        if fmt in (builder_core.FORMAT_BOTH, builder_core.FORMAT_RO_CRATE):
            tree.addTopLevelItem(QTreeWidgetItem(["ro-crate-metadata.json", "1", ""]))
        for col in range(3):
            tree.resizeColumnToContents(col)

    # ---- Build -------------------------------------------------------------------------------------------------------
    def _build(self):
        if self._analysis is None:
            return
        try:
            window, tolerances, decisions, left_out = self._choices(strict=True)
        except ValueError as e:
            QMessageBox.warning(self, PLUGIN["title"], str(e))
            self._tabs.setCurrentWidget(self._suggest_table)
            return
        if not window:
            QMessageBox.warning(self, PLUGIN["title"], "Choose a time window on the Suggestions tab.")
            return
        folder = self._settings["output_folder"]
        if not folder:
            self._browse()
            folder = self._settings["output_folder"]
            if not folder:
                return
        selected = [c for c in self._found if c.key in self._analysis_selection and c.key not in left_out]
        n, size = self._builder.estimate(selected, window)
        if QMessageBox.question(self, PLUGIN["title"], f"Download {n:,} images ({size / 1e6:,.1f} MB) and build "
                                f"the sample in\n{folder}?") != QMessageBox.Yes:
            return
        choices = {"window": window, "decisions": decisions, "tolerances": tolerances,
                   "method": self._method_combo.currentText(), "window_s": self._window_spin.value() * 60.0,
                   "run_quality": self._qc_chk.isChecked(), "format": self._format_combo.currentText()}
        builder = self._builder
        builder.s.update(dict(self._settings))

        def step(worker):
            builder.status, builder.progress, builder.cancelled = (worker.status.emit, worker.progress.emit,
                                                                   worker.is_cancelled)
            builder.cameras.status = builder.sensors.status = worker.status.emit
            return builder.build(selected, choices, folder)
        self._start(step, self._on_built)

    def _on_built(self, folder):
        self._mark_done(self._build_btn, True)
        self._busy(False)
        self._log.appendPlainText(f"Smart Sample written to {folder}. Open Fitness_Report.html first.")

    def _clear_results(self):
        self._found_tree.clear()
        self._coverage_table.setRowCount(0)
        self._coverage_view.set_result(None, None)
        self._suggest_table.setRowCount(0)
        self._contents_tree.clear()

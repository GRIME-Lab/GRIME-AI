#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/roi_analyzer_tab.py: the ROI Analyzer tab. The images folder (typed, browsed or
saved), image and mask pairs in the filmstrip, thumbnails loaded in batches, analyzing a pair (the metrics shown
follow the feature options, the zoomable image and its Display choice, the tinted mask overlay, the color swatches),
the feature options, and exporting ROI features to CSV and Excel with optional NWIS sensor correlation and the sensor
analysis report.

Runs offscreen in a temporary GRIME-AI folder with the real ROI analyzer on small generated image and mask pairs. The
progress wheel, message boxes, file pickers, the sensor correlator and the option dialogs are stand-ins.
"""
import os
import types

import cv2
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets, uic  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.roi_analyzer_tab as rt  # noqa: E402
from GRIME_AI.dialogs.ML_image_processing import roi_feature_extraction as rfe  # noqa: E402
from GRIME_AI.utils.resource_utils import ui_path  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Wheel:
    made = []

    def __init__(self, title="", total=0, on_close=None):
        self.title, self.total, self.on_close, self.values, self.closed = title, total, on_close, [], False
        self.flags = QtCore.Qt.Window
        Wheel.made.append(self)

    def windowFlags(self):
        return self.flags

    def setWindowFlags(self, f):
        self.flags = f

    def show(self):
        pass

    def setValue(self, v):
        self.values.append(v)
        if getattr(self, "close_at", None) == v:
            self.on_close()

    def close(self):
        self.closed = True


def pair_folder(folder, names=("site_2024-06-01T12-00-00Z", "site_2024-06-02T12-00-00Z"), overlay=False):
    """JPG images with a PNG mask each; the masked half is blue, the rest is a brown/green texture."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(3)
    for name in names:
        img = rng.integers(60, 200, (24, 32, 3), dtype=np.uint8)
        img[:, :16] = (200, 80, 30)
        cv2.imwrite(os.path.join(folder, name + ".jpg"), img)
        mask = np.zeros((24, 32), np.uint8)
        mask[:, :16] = 255
        cv2.imwrite(os.path.join(folder, name + "_mask.png"), mask)
        if overlay:
            cv2.imwrite(os.path.join(folder, name + "_overlay.png"), img)
    return str(folder)


@pytest.fixture
def make_tab(qapp, user_root, monkeypatch):
    prompts = Prompts(monkeypatch)
    monkeypatch.setattr(rt, "QProgressWheel", Wheel)
    Wheel.made = []
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    from GRIME_AI import JSON_Editor
    (settings / JSON_Editor.APP_CONFIG_FILENAME).write_text("{}")
    made = []

    def make(saved_folder=None, sensor=False):
        if saved_folder:
            JSON_Editor.JsonEditor().update_json_entry("ROI_Analyzer_Images_Folder", saved_folder)
        s = rfe.load_settings()
        s["sensor"]["enabled"] = sensor
        rfe.save_settings(s)
        tab = rt.ROIAnalyzerTab()
        uic.loadUi(ui_path("ML_image_processing/roi_analyzer_tab.ui"), tab)
        tab.configure_filmstrip()
        tab.wire_connections()
        tab.prompts = prompts
        made.append(tab)
        return tab

    yield make
    for tab in made:
        tab.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def open_folder(tab, folder):
    tab.lineEdit_ROI_images_folder.setText(folder)
    tab._on_roi_images_folder_changed()


def change_settings(**changes):
    s = rfe.load_settings()
    for path, value in changes.items():
        node = s
        keys = path.split("__")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
    rfe.save_settings(s)


# ----------------------------------------------------------------------------------------------------------------------
# Folder and filmstrip
# ----------------------------------------------------------------------------------------------------------------------
def test_opens_with_saved_folder_and_sensor_setting(make_tab, tmp_path):
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab(saved_folder=folder, sensor=True)
    assert tab.lineEdit_ROI_images_folder.text() == folder
    assert tab.checkBox_correlate_sensor_data.isChecked() and tab.pushButton_sensor_options.isEnabled()
    assert tab.listWidget_filmstrip.height() == tab.listWidget_filmstrip.iconSize().height() + 16


def test_sensor_checkbox_saves_the_shared_setting(make_tab, monkeypatch, capsys):
    tab = make_tab()
    assert not tab.pushButton_sensor_options.isEnabled()
    tab.checkBox_correlate_sensor_data.setChecked(True)
    assert rfe.load_settings()["sensor"]["enabled"] is True and tab.pushButton_sensor_options.isEnabled()
    monkeypatch.setattr(rt, "save_settings", lambda s: (_ for _ in ()).throw(OSError("locked")))
    tab.checkBox_correlate_sensor_data.setChecked(False)
    assert "Could not save the sensor setting: locked" in capsys.readouterr().out


def test_folder_fills_the_filmstrip(make_tab, tmp_path):
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    open_folder(tab, folder)
    lw = tab.listWidget_filmstrip
    assert [lw.item(i).text() for i in range(lw.count())] == ["1", "2"] and lw.currentRow() == 0
    assert lw.item(1).toolTip() == "#2 - site_2024-06-02T12-00-00Z.jpg"
    from GRIME_AI.JSON_Editor import JsonEditor
    assert JsonEditor().getValue("ROI_Analyzer_Images_Folder") == folder
    tab._loadNextBatch(tab._loadToken)
    assert not lw.item(0).icon().isNull()


def test_folder_without_pairs_or_missing(make_tab, tmp_path):
    tab = make_tab()
    open_folder(tab, str(tmp_path / "missing"))
    (tmp_path / "empty").mkdir()
    open_folder(tab, str(tmp_path / "empty"))
    assert tab.listWidget_filmstrip.count() == 0 and tab._pairs == []


def test_browse(make_tab, tmp_path):
    tab = make_tab()
    tab.prompts.folder = ""
    tab.pushButton_browse_ROI_images_folder.click()
    assert tab.lineEdit_ROI_images_folder.text() == ""
    tab.prompts.folder = pair_folder(tmp_path / "imgs")
    tab.pushButton_browse_ROI_images_folder.click()
    assert tab.listWidget_filmstrip.count() == 2


def test_thumbnails_load_in_batches(make_tab, tmp_path):
    names = [f"img{i}" for i in range(3)]
    folder = pair_folder(tmp_path / "imgs", names=names)
    os.remove(os.path.join(folder, "img1.jpg"))
    (tmp_path / "imgs" / "img2.jpg").write_bytes(b"not an image")
    tab = make_tab()
    tab._batchSize = 1
    tab.populate_filmstrip([os.path.join(folder, n + ".jpg") for n in names])
    stale = tab._loadToken
    tab.populate_filmstrip([os.path.join(folder, n + ".jpg") for n in names])
    tab._loadNextBatch(stale)
    assert len(tab._pendingThumbnails) == 3
    for _ in range(3):
        tab._loadNextBatch(tab._loadToken)
    lw = tab.listWidget_filmstrip
    assert [lw.item(i).icon().isNull() for i in range(3)] == [False, True, True] and tab._pendingThumbnails == []


# ----------------------------------------------------------------------------------------------------------------------
# Analyzing a pair
# ----------------------------------------------------------------------------------------------------------------------
def metric_texts(tab):
    return {k: f.text() for k, f in tab.metric_fields.items()}


def test_analyze_fills_metrics_and_images(make_tab, tmp_path):
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    tab.lineEdit_ROI_images_folder.setText(folder)
    tab.resize(900, 700)
    tab.show()
    tab.pushButton_analyze.click()
    texts = metric_texts(tab)
    assert list(texts) == ["ROI Intensity", "ROI Entropy", "ROI Edge Strength", "Mean GLI", "Mean GCC",
                           "GLCM Contrast", "GLCM Homogeneity", "GLCM Correlation"]
    assert all(texts.values()) and tab.metric_charts == {}
    assert sorted(tab._views) == ["original", "overlay", "segmented"] and tab.image_view.has_image()
    assert tab._capture_date is not None and tab.listWidget_filmstrip.count() == 2
    swatch = tab.label_swatches.pixmap()
    assert swatch is not None and swatch.width() == tab.label_swatches.width() and swatch.height() == 40
    tab.hide()


def test_metrics_follow_the_feature_options(make_tab, tmp_path):
    change_settings(texture__glcm__enabled=False)
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    tab.lineEdit_ROI_images_folder.setText(folder)
    tab.analyze_roi()
    assert list(metric_texts(tab)) == ["ROI Intensity", "ROI Entropy", "ROI Edge Strength", "Mean GLI", "Mean GCC"]
    for method in ("glcm", "gabor", "lbp", "wavelet", "fourier"):
        change_settings(**{f"texture__{method}__enabled": True})
    change_settings(texture__fourier__rings=8)
    tab.on_filmstrip_item_clicked(tab.listWidget_filmstrip.item(0))
    texts = metric_texts(tab)
    assert {"GLCM Contrast", "Gabor f=0.1 Mean", "Gabor f=0.3 Var", "Wavelet L2 cD Var"} <= set(texts)
    assert all(texts.values())
    lbp, fourier = tab.metric_charts["LBP"], tab.metric_charts["Fourier"]
    assert lbp.names[0] == "LBP Bin 0" and len(lbp.values) == 10 and not lbp.log_scale
    assert fourier.names[-1] == "Fourier Ring 8" and len(fourier.values) == 8 and fourier.log_scale


def test_texture_failure_leaves_fields_empty(make_tab, tmp_path, monkeypatch, capsys):
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    monkeypatch.setattr(rt, "texture_features", lambda *a: (_ for _ in ()).throw(ValueError("empty")))
    tab.lineEdit_ROI_images_folder.setText(folder)
    tab.analyze_roi()
    texts = metric_texts(tab)
    assert texts["GLCM Contrast"] == "" and texts["ROI Intensity"] != ""
    assert "Texture features failed: empty" in capsys.readouterr().out


def test_display_choice_keeps_zoom(make_tab, tmp_path):
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    tab.resize(900, 700)
    tab.show()
    tab.lineEdit_ROI_images_folder.setText(folder)
    tab.analyze_roi()
    assert tab.selected_view() == "segmented"
    tab.image_view.zoom_by(2.0)
    scale = tab.image_view.zoom_factor()
    tab.radioButton_view_overlay.setChecked(True)
    assert tab.selected_view() == "overlay" and tab.image_view.zoom_factor() == scale
    tab.radioButton_view_original.setChecked(True)
    assert tab.selected_view() == "original" and tab.image_view.zoom_factor() == scale
    tab.listWidget_filmstrip.itemClicked.emit(tab.listWidget_filmstrip.item(1))
    assert tab.image_view.zoom_factor() == scale and tab.image_view.is_zoomed()
    tab.hide()


def test_overlay_is_tinted_inside_the_mask_only():
    rgb = np.full((4, 6, 3), 100, np.uint8)
    mask = np.zeros((4, 6), np.uint8)
    mask[:, :3] = 255
    out = rt.tint_mask(rgb, mask)
    assert (out[:, 3:] == 100).all() and not (out[:, :3] == 100).all()
    assert tuple(out[0, 0]) == tuple(((1 - rt.OVERLAY_TINT_WEIGHT) * 100
                                      + rt.OVERLAY_TINT_WEIGHT * np.array(rt.OVERLAY_TINT_RGB)).astype(np.uint8))
    assert (rgb == 100).all()


@pytest.mark.parametrize("folder, title, text", [("", "ROI Analyzer", "Please specify a folder path."),
                                                 ("empty", "ROI Analyzer", "No image/mask pairs found.")])
def test_analyze_messages(make_tab, tmp_path, folder, title, text):
    (tmp_path / "empty").mkdir()
    tab = make_tab()
    tab.lineEdit_ROI_images_folder.setText(str(tmp_path / folder) if folder else "")
    tab.analyze_roi()
    assert tab.prompts.shown == [("warning", title, text)]


def test_analysis_failure_is_reported(make_tab, tmp_path, monkeypatch):
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    broken = types.SimpleNamespace(run_analysis=lambda: (_ for _ in ()).throw(ValueError("bad mask")))
    monkeypatch.setattr(tab, "_new_analyzer", lambda *a: broken)
    tab.lineEdit_ROI_images_folder.setText(folder)
    tab.analyze_roi()
    open_folder(tab, folder)
    tab.on_filmstrip_item_clicked(tab.listWidget_filmstrip.item(1))
    assert [s[2] for s in tab.prompts.shown] == ["Could not analyze this image:\nbad mask"] * 2


def test_filmstrip_click_and_first_show(make_tab, tmp_path):
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    open_folder(tab, folder)
    assert tab._analyzer is None
    tab.show()
    assert tab._analyzer is not None and tab._analyzer.image_filename.endswith("01T12-00-00Z.jpg")
    tab.listWidget_filmstrip.itemClicked.emit(tab.listWidget_filmstrip.item(1))
    assert tab._analyzer.image_filename.endswith("02T12-00-00Z.jpg")
    tab.resize(600, 500)
    tab.hide()


def test_feature_options_reanalyze_shown_image(make_tab, tmp_path, monkeypatch):
    from GRIME_AI.dialogs.ML_image_processing import FeatureExtractionOptionsDlg as fe
    answer = {"ok": 0}
    monkeypatch.setattr(fe.FeatureExtractionOptionsDlg, "exec_", lambda self: answer["ok"])
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    open_folder(tab, folder)
    tab.pushButton_feature_options.click()
    assert tab._analyzer is None
    answer["ok"] = 1
    tab.pushButton_feature_options.click()
    assert tab._analyzer is not None
    tab.listWidget_filmstrip.setCurrentRow(-1)
    tab.pushButton_feature_options.click()


def test_sensor_options_open_with_the_images_folder(make_tab, monkeypatch):
    from GRIME_AI.dialogs.ML_image_processing import SensorDataOptionsDlg as sd
    opened = []
    monkeypatch.setattr(sd.SensorDataOptionsDlg, "exec_", lambda self: opened.append(self._images_folder) or 0)
    tab = make_tab(sensor=True)
    tab.lineEdit_ROI_images_folder.setText(" /data/images ")
    tab.pushButton_sensor_options.click()
    assert opened == ["/data/images"]


def test_swatches_without_analysis(make_tab):
    tab = make_tab()
    tab._set_swatch_pixmap()
    tab._refresh_image()
    tab.reject()
    assert tab.label_swatches.pixmap() is None or tab.label_swatches.pixmap().isNull()


# ----------------------------------------------------------------------------------------------------------------------
# Exporting ROI features
# ----------------------------------------------------------------------------------------------------------------------
def outputs(folder):
    corr = os.path.join(folder, "correlation")
    return sorted(os.listdir(corr)) if os.path.isdir(corr) else []


def test_export_writes_csv_and_excel(make_tab, tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "run_prefix", lambda: "20260101_120000")
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    open_folder(tab, folder)
    tab.pushButton_extract_ROI_features.click()
    assert outputs(folder) == ["20260101_120000_roi_metrics.csv", "20260101_120000_roi_metrics.xlsx"]
    df = pd.read_csv(os.path.join(folder, "correlation", "20260101_120000_roi_metrics.csv"))
    assert len(df) == 2 and list(df["Status"]) == ["OK", "OK"] and tab.roi_metrics_df is not None
    kind, title, text = tab.prompts.shown[-1]
    assert title == "Export Complete" and "No sensor data correlated" in text and "could not be analyzed" not in text
    wheel = Wheel.made[-1]
    assert wheel.total == 2 and wheel.values == [0, 1] and wheel.closed
    assert wheel.flags & QtCore.Qt.WindowStaysOnTopHint


def test_export_counts_failed_images(make_tab, tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "run_prefix", lambda: "20260101_120000")
    change_settings(output__excel=False)
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    open_folder(tab, folder)
    os.remove(os.path.join(folder, "site_2024-06-02T12-00-00Z_mask.png"))
    tab.extract_ROI_features()
    assert outputs(folder) == ["20260101_120000_roi_metrics.csv"]
    text = tab.prompts.shown[-1][2]
    assert "(XLSX skipped or write failed)" in text and "1 image(s) could not be analyzed" in text


def test_export_messages_and_cancel(make_tab, tmp_path):
    """A cancelled export says how many images were exported (it said only "Export Complete")."""
    tab = make_tab()
    tab.extract_ROI_features()
    tab.lineEdit_ROI_images_folder.setText(str(tmp_path / "new"))
    tab.extract_ROI_features()
    assert [s[1] for s in tab.prompts.shown] == ["No Output Folder", "No Image Pairs"]
    folder = pair_folder(tmp_path / "imgs", names=["a", "b", "c"])
    open_folder(tab, folder)
    Wheel.close_at = 1
    try:
        tab.extract_ROI_features()
    finally:
        Wheel.close_at = None
    assert len(tab.roi_metrics_df) == 2                      # the image in progress when the wheel closed finishes
    assert "Cancelled: 2 of 3 image(s) exported." in tab.prompts.shown[-1][2]


def test_export_write_failures(make_tab, tmp_path, monkeypatch, capsys):
    folder = pair_folder(tmp_path / "imgs")
    tab = make_tab()
    open_folder(tab, folder)
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(rt, "write_xlsx", lambda *a: (_ for _ in ()).throw(ImportError("openpyxl")))
    tab.extract_ROI_features()
    assert "Error writing CSV" in capsys.readouterr().out
    assert [s[1] for s in tab.prompts.shown] == ["XLSX Export Skipped", "Export Complete"]
    assert "(CSV write failed)" in tab.prompts.shown[-1][2]
    monkeypatch.setattr(rt, "write_xlsx", lambda *a: (_ for _ in ()).throw(ValueError("bad")))
    tab.extract_ROI_features()
    assert "Error writing XLSX" in capsys.readouterr().out


class Correlator:
    fail = None
    calls = []

    def sensor_values_for_images(self, paths, sensor_file, tolerance_minutes=None):
        Correlator.calls.append((len(paths), sensor_file, tolerance_minutes))
        if Correlator.fail:
            raise ValueError(Correlator.fail)
        return pd.DataFrame({"Discharge": [1.5] * len(paths)})


class Report:
    calls = []
    fail = None

    def write_report(self, df, path, png_dir=None):
        if Report.fail:
            raise RuntimeError(Report.fail)
        Report.calls.append((list(df.columns)[-1], os.path.basename(path), os.path.basename(png_dir)))


@pytest.fixture
def sensor_stubs(monkeypatch):
    import GRIME_AI.SensorImageCorrelator as sic
    import GRIME_AI.SensorROIAnalysis as sra
    monkeypatch.setattr(sic, "SensorImageCorrelator", Correlator)
    monkeypatch.setattr(sra, "SensorROIAnalysis", Report)
    monkeypatch.setattr(rt, "run_prefix", lambda: "20260101_120000")
    Correlator.fail, Correlator.calls, Report.calls, Report.fail = None, [], [], None


def sensor_site(tmp_path):
    folder = pair_folder(tmp_path / "site" / "images")
    (tmp_path / "site" / "data").mkdir()
    (tmp_path / "site" / "data" / "nwis.csv").write_text("x")
    return folder


def test_export_with_sensor_data(make_tab, tmp_path, sensor_stubs):
    folder = sensor_site(tmp_path)
    change_settings(sensor__tolerance_minutes=10)
    tab = make_tab(sensor=True)
    change_settings(sensor__tolerance_minutes=10)
    open_folder(tab, folder)
    tab.extract_ROI_features()
    assert Correlator.calls == [(2, str(tmp_path / "site" / "data" / "nwis.csv"), 10)]
    assert Report.calls == [("Discharge", "20260101_120000_sensor_analysis.xlsx", "20260101_120000_figures")]
    df = pd.read_csv(os.path.join(folder, "correlation", "20260101_120000_roi_metrics.csv"))
    assert list(df["Discharge"]) == [1.5, 1.5]
    text = tab.prompts.shown[-1][2]
    assert "Sensor data correlated from:" in text and "Sensor analysis report:" in text


def test_sensor_failures_still_export(make_tab, tmp_path, sensor_stubs, capsys):
    folder = sensor_site(tmp_path)
    tab = make_tab(sensor=True)
    open_folder(tab, folder)
    Report.fail = "no charts"
    tab.extract_ROI_features()
    assert "Error writing sensor analysis report: no charts" in capsys.readouterr().out
    Correlator.fail = "no overlap"
    tab.extract_ROI_features()
    assert ("warning", "Sensor Correlation") == tab.prompts.shown[-2][:2]
    assert "No sensor data correlated" in tab.prompts.shown[-1][2]


def test_sensor_file_not_found_skips_correlation(make_tab, tmp_path, sensor_stubs, capsys):
    folder = pair_folder(tmp_path / "site" / "images")
    tab = make_tab(sensor=True)
    open_folder(tab, folder)
    tab.prompts.folder = ""
    tab.extract_ROI_features()
    assert Correlator.calls == [] and "Sensor correlation skipped" in capsys.readouterr().out


# ----------------------------------------------------------------------------------------------------------------------
# Choosing the sensor file
# ----------------------------------------------------------------------------------------------------------------------
def sensor_settings(**sensor):
    s = rfe.merged_settings()
    s["sensor"].update(sensor)
    return s


def test_sensor_file_set_by_hand(make_tab, tmp_path):
    tab = make_tab()
    f = tmp_path / "nwis.csv"
    f.write_text("x")
    assert tab._resolve_sensor_file(str(tmp_path), sensor_settings(auto_detect=False, sensor_file=str(f))) == str(f)
    tab.prompts.open_path = "/chosen.csv"
    assert tab._resolve_sensor_file(str(tmp_path), sensor_settings(auto_detect=False, sensor_file="/gone.csv")) == \
        "/chosen.csv"
    tab.prompts.open_path = ""
    assert tab._resolve_sensor_file(str(tmp_path), sensor_settings(auto_detect=False)) is None


def test_sensor_file_found_beside_images(make_tab, tmp_path, monkeypatch):
    tab = make_tab()
    images = tmp_path / "site" / "images"
    images.mkdir(parents=True)
    data = tmp_path / "site" / "data"
    data.mkdir()
    (data / "a.csv").write_text("x")
    assert tab._resolve_sensor_file(str(images), sensor_settings()) == str(data / "a.csv")
    (data / "b.csv").write_text("x")
    from GRIME_AI.dialogs.ML_image_processing import SensorDataOptionsDlg as sd
    monkeypatch.setattr(sd.SensorFileChooserDlg, "exec_", lambda self: 1)
    monkeypatch.setattr(sd.SensorFileChooserDlg, "selected_file", lambda self: str(data / "b.csv"))
    assert tab._resolve_sensor_file(str(images), sensor_settings()) == str(data / "b.csv")
    monkeypatch.setattr(sd.SensorFileChooserDlg, "exec_", lambda self: 0)
    assert tab._resolve_sensor_file(str(images), sensor_settings()) is None


def test_sensor_folder_chosen_when_none_beside_images(make_tab, tmp_path):
    tab = make_tab()
    other = tmp_path / "elsewhere"
    other.mkdir()
    tab.prompts.folder = str(other)
    assert tab._resolve_sensor_file(str(tmp_path / "images"), sensor_settings()) is None
    assert tab.prompts.titles() == ["Sensor Data"]
    (other / "z.csv").write_text("x")
    assert tab._resolve_sensor_file(str(tmp_path / "images"), sensor_settings()) == str(other / "z.csv")

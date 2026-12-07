#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/color_segmentation/ColorSegmentationDlg.py: the Color Segmentation dialog. Add ROI (name, clusters,
shape), the ROI shape buttons, Build Feature File enabled only with a region selected, the texture options, the
greenness and other buttons' signals, the developer-only test button, each dialog keeping its own ROI parameters,
and the control states saved on close and restored next time.

Runs offscreen in a temporary GRIME-AI folder; theme changes are not followed.
"""
import json

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

import GRIME_AI.dialogs.color_segmentation.ColorSegmentationDlg as cs  # noqa: E402
from GRIME_AI.app_identity import APP_CONFIG_FILENAME  # noqa: E402
from GRIME_AI.utils import theme  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(user_root):
    path = user_root / "Settings" / APP_CONFIG_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    return path


@pytest.fixture
def make_dlg(qapp, settings, monkeypatch):
    monkeypatch.setattr(theme, "on_change", lambda *a, **k: None)
    monkeypatch.setattr("getpass.getuser", lambda: "someone")
    made = []

    def make():
        d = cs.ColorSegmentationDlg()
        made.append(d)
        return d

    yield make
    for d in made:
        d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def record(signal):
    got = []
    signal.connect(lambda *a: got.append(a))
    return got


def test_add_roi_sends_name_clusters_and_shape(make_dlg):
    d = make_dlg()
    got = record(d.addROI_Signal)
    d.lineEdit_roiName.setText("Water")
    d.spinBoxColorClusters.setValue(6)
    d.radioButton_ROIShapePolygon.click()
    d.pushButtonAddROI.click()
    p = got[-1][0]
    assert (p.strROIName, p.numColorClusters, p.roiShape, p.bDisplayROIs, p.bDisplayROIColors) == \
        ("Water", 6, 1, True, True)


def test_each_dialog_has_its_own_roi_parameters(make_dlg):
    a, b = make_dlg(), make_dlg()
    assert a.returnROIParameters is not b.returnROIParameters
    a.lineEdit_roiName.setText("Sky")
    a.addROI()
    assert b.returnROIParameters.strROIName == "" and cs.roiParameters().strROIName == ""


def test_shape_buttons(make_dlg):
    d = make_dlg()
    got = record(d.roiShapeChanged_signal)
    assert d.get_roi_shape() == 0
    d.radioButton_ROIShapeFreeForm.click()
    d.radioButton_ROIShapePolygon.click()
    d.radioButton_ROIShapeRectangle.click()
    assert [g[0] for g in got] == [2, 1, 0]
    d._on_shape_changed(False)
    assert len(got) == 3


def test_build_needs_a_region(make_dlg):
    d = make_dlg()
    d.checkBoxScalarRegion_WholeImage.setChecked(False)
    d.checkBoxScalarRegion_ROI.setChecked(False)
    assert not d.pushButton_Dlg_BuildFeatureFile.isEnabled()
    assert "Region Select" in d.pushButton_Dlg_BuildFeatureFile.toolTip()
    d.checkBoxScalarRegion_ROI.setChecked(True)
    assert d.pushButton_Dlg_BuildFeatureFile.isEnabled() and d.pushButton_Dlg_BuildFeatureFile.toolTip() == ""


def test_texture_options(make_dlg):
    d = make_dlg()
    for name in ("GLCM", "Gabor", "LBP", "Wavelet", "Fourier"):
        getattr(d, "checkBox_Texture_" + name).setChecked(False)
    assert d.get_texture_options() == {"glcm": False, "gabor": False, "lbp": False, "wavelet": False,
                                       "fourier": False, "enabled": False}
    d.checkBox_Texture_LBP.setChecked(True)
    opts = d.get_texture_options()
    assert opts["lbp"] and opts["enabled"]


def test_buttons_send_their_signals(make_dlg):
    d = make_dlg()
    d.checkBoxScalarRegion_WholeImage.setChecked(True)
    sigs = {n: record(getattr(d, n)) for n in ("deleteAllROI_Signal", "buildFeatureFile_Signal",
                                                "exportROIMasks_Signal", "importROIMasks_Signal",
                                                "greenness_index_signal", "close_signal",
                                                "colorSegmentation_Signal")}
    d.pushButton_deleteAllROIs.click()
    d.pushButton_Dlg_BuildFeatureFile.click()
    d.pushButton_ExportROIMasks.click()
    d.pushButton_ImportROIMasks.click()
    for name in ("GCC", "GLI", "ExG", "RGI", "NDVI"):
        getattr(d, "checkBox_" + name).click()
    d.closeClicked()
    d.colorSegmentationClicked()
    assert {n: len(g) for n, g in sigs.items()} == {
        "deleteAllROI_Signal": 1, "buildFeatureFile_Signal": 1, "exportROIMasks_Signal": 1,
        "importROIMasks_Signal": 1, "greenness_index_signal": 5, "close_signal": 1, "colorSegmentation_Signal": 1}


def test_cluster_change_refreshes_rois(make_dlg):
    d = make_dlg()
    got = record(d.refresh_rois_signal)
    d.spinBoxColorClusters.setValue(d.spinBoxColorClusters.value() + 1)
    assert got[-1][0].numColorClusters == d.get_num_color_clusters()
    d.disable_spinbox_color_clusters(True)
    assert not d.spinBoxColorClusters.isEnabled()
    d.disable_spinbox_color_clusters(False)
    assert d.spinBoxColorClusters.isEnabled()


def test_test_button_hidden_for_other_users(make_dlg):
    d = make_dlg()
    assert not d.pushButton_Dlg_TEST.isEnabled()


def test_test_button_for_developers(make_dlg, monkeypatch):
    monkeypatch.setattr("getpass.getuser", lambda: "johns")
    d = make_dlg()
    got = record(d.universalTestButton_Signal)
    d.pushButton_Dlg_TEST.click()
    assert got == [(1,)]


def test_settings_saved_on_close_and_restored(make_dlg, settings):
    d = make_dlg()
    d.spinBoxColorClusters.setValue(7)
    d.radioButton_ROIShapeFreeForm.click()
    d.checkBox_Texture_Gabor.setChecked(True)
    d.checkBox_NDVI.setChecked(True)
    d.checkBox_Intensity.setChecked(False)
    got = record(d.close_signal)
    d.show()
    d.close()
    assert got == [()]
    saved = json.loads(settings.read_text())
    assert saved["ColorSeg_NumClusters"] == 7 and saved["ColorSeg_Shape_FreeForm"] is True
    assert saved["ColorSeg_Texture_Gabor"] and saved["ColorSeg_NDVI"] and saved["ColorSeg_Intensity"] is False
    e = make_dlg()
    assert e.spinBoxColorClusters.value() == 7 and e.get_roi_shape() == 2
    assert e.checkBox_Texture_Gabor.isChecked() and not e.checkBox_Intensity.isChecked()


def test_every_control_but_the_roi_name_is_saved(make_dlg, settings):
    d = make_dlg()
    d.lineEdit_roiName.setText("Water")
    states = {"checkBoxColor_HSV": True, "checkBoxDisplayROIs": False, "checkBoxCalcColors": True,
              "checkBoxScalarRegion_WholeImage": False, "checkBoxScalarRegion_ROI": True}
    for name, value in states.items():
        getattr(d, name).setChecked(value)
    d._save_settings()
    saved = json.loads(settings.read_text())
    assert (saved["ColorSeg_HSV"], saved["ColorSeg_DisplayROIs"], saved["ColorSeg_CalcColors"],
            saved["ColorSeg_Region_WholeImage"], saved["ColorSeg_Region_ROI"]) == (True, False, True, False, True)
    assert not any("roiName" in k or v == "Water" for k, v in saved.items())
    e = make_dlg()
    assert {name: getattr(e, name).isChecked() for name in states} == states
    assert e.lineEdit_roiName.text() == "" and e.pushButton_Dlg_BuildFeatureFile.isEnabled()
    for name in states:
        getattr(e, name).setChecked(not states[name])
    e._save_settings()
    f = make_dlg()
    assert {name: getattr(f, name).isChecked() for name in states} == {n: not v for n, v in states.items()}
    for name in ("checkBoxScalarRegion_WholeImage", "checkBoxScalarRegion_ROI"):
        getattr(f, name).setChecked(False)
    f._save_settings()
    assert not make_dlg().pushButton_Dlg_BuildFeatureFile.isEnabled()  # no region restored: Build stays off


def test_bad_saved_values_are_skipped(make_dlg, settings):
    settings.write_text(json.dumps({"ColorSeg_NumClusters": "lots", "ColorSeg_GCC": True}))
    d = make_dlg()
    assert d.checkBox_GCC.isChecked()


def test_settings_unavailable(make_dlg, monkeypatch):
    def broken(*a, **k):
        raise OSError("no settings")
    monkeypatch.setattr(cs, "JsonEditor", broken)
    d = make_dlg()
    d._save_settings()
    assert d.get_roi_shape() == 0


def test_save_skips_a_failing_entry(make_dlg, settings, monkeypatch):
    d = make_dlg()
    calls = []

    def update(self, key, value):
        calls.append(key)
        raise ValueError("bad entry")
    monkeypatch.setattr(cs.JsonEditor, "update_json_entry", update)
    d._save_settings()
    assert len(calls) == len(d._SETTINGS)

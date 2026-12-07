#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/triage/TriageOptionsDlg.py: the triage options dialog. The blur and brightness sliders with their text
fields (ranges, clamping, Too dark below Too bright), the saved calibration, color imbalance and exposure settings
(restored and saved), the focus region checkbox (enabled, mismatch warning, saved checked or not), applying a
calibration, the reference image, and the values the main window reads.

Runs offscreen in a temporary GRIME-AI folder. Message boxes and file pickers are replaced with set answers; the
calibration dialog is a stand-in.
"""
import json

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.triage.TriageOptionsDlg as to  # noqa: E402
from GRIME_AI.app_identity import APP_CONFIG_FILENAME  # noqa: E402

ROI = [0.1, 0.2, 0.3, 0.4]


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def config(user_root):
    return json.loads((user_root / "Settings" / APP_CONFIG_FILENAME).read_text())


@pytest.fixture
def make_dlg(qapp, user_root, monkeypatch):
    prompts = Prompts(monkeypatch)
    (user_root / "Settings").mkdir(parents=True, exist_ok=True)
    made = []

    def make(triage=None, folder="", write=True):
        if write:
            (user_root / "Settings" / APP_CONFIG_FILENAME).write_text(
                json.dumps({"other": 1, **({"triage": triage} if triage is not None else {})}))
        d = to.TriageOptionsDlg(folder=folder)
        d.prompts = prompts
        made.append(d)
        return d

    yield make
    for d in made:
        d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_defaults_and_ranges(make_dlg):
    d = make_dlg()
    assert (d.sliderLaplacian.minimum(), d.sliderLaplacian.maximum()) == (0, 5000)
    assert (d.sliderBrightnessMax.minimum(), d.sliderBrightnessMax.maximum()) == (0, 255)
    assert d.lineEdit_lap_value.text() == str(d.sliderLaplacian.value())
    assert d.getLaplacianThreshold() == float(d.sliderLaplacian.value())
    assert "Too bright" in d.labelTooBright.text() and "&#9632;" in d.labelTooDark.text()
    assert d.getFocusROI() is None


def test_laplacian_controls_follow_checkbox(make_dlg):
    d = make_dlg()
    d.checkBox_UseLaplacian.setChecked(False)
    assert not d.sliderLaplacian.isEnabled() and not d.lineEdit_lap_value.isEnabled()
    d.checkBox_UseLaplacian.setChecked(True)
    assert d.doubleSpinBoxLaplacianThreshold.isEnabled() and d.getUseLaplacian()


def test_text_fields_set_sliders(make_dlg):
    d = make_dlg()
    d.lineEdit_lap_value.setText("9999")
    d._on_lap_edit_finished()
    assert d.sliderLaplacian.value() == 5000 and d.getLaplacianThreshold() == 5000.0
    d.lineEdit_lap_value.setText("")
    d._on_lap_edit_finished()
    assert d.lineEdit_lap_value.text() == "5000"
    d.lineEdit_bmax_value.setText("200")
    d._on_bmax_edit_finished()
    d.lineEdit_bmin_value.setText("30")
    d._on_bmin_edit_finished()
    assert (d.getBrightnessMin(), d.getBrightnessMax()) == (30.0, 200.0)
    for edit, finish in ((d.lineEdit_bmin_value, d._on_bmin_edit_finished),
                         (d.lineEdit_bmax_value, d._on_bmax_edit_finished)):
        edit.setText("x")
        finish()
    assert (d.lineEdit_bmin_value.text(), d.lineEdit_bmax_value.text()) == ("30", "200")


def test_too_dark_stays_below_too_bright(make_dlg):
    d = make_dlg()
    d.sliderBrightnessMax.setValue(100)
    d.sliderBrightnessMin.setValue(150)
    assert d.sliderBrightnessMin.value() == 99 and d.lineEdit_bmin_value.text() == "99"
    d.sliderBrightnessMax.setValue(50)
    assert d.sliderBrightnessMax.value() == 100 and d.lineEdit_bmax_value.text() == "100"


def test_saved_settings_restored_without_saving(make_dlg, user_root):
    triage = {"laplacian_threshold": 321.6, "brightness_min": 250, "brightness_max": 20, "focus_roi": ROI,
              "use_focus_roi": True, "use_color_imbalance": True, "color_imbalance_threshold": 0.42,
              "use_overexposure": True, "overexposure_limit": 0.07}
    d = make_dlg(triage)
    assert d.sliderLaplacian.value() == 322
    assert (d.sliderBrightnessMin.value(), d.sliderBrightnessMax.value()) == (250, 20)   # restored as saved
    assert d.checkBox_UseFocusROI.isEnabled() and d.checkBox_UseFocusROI.isChecked()
    assert d.getUseColorImbalance() and d.getColorImbalanceThreshold() == pytest.approx(0.42)
    assert d.getUseOverexposure() and d.getOverexposureLimit() == pytest.approx(0.07)
    assert config(user_root)["triage"]["overexposure_limit"] == 0.07 and config(user_root)["other"] == 1


def test_no_saved_settings(make_dlg, user_root):
    d = make_dlg(write=False)
    assert d.getFftCalibration() is None and d._read_focus_roi_from_config() is None
    d2 = make_dlg({})
    assert not d2.checkBox_UseFocusROI.isChecked()
    (user_root / "Settings" / APP_CONFIG_FILENAME).write_text("{bad")
    d3 = make_dlg(write=False)
    assert d3.getFftCalibration() is None and d3._read_focus_roi_from_config() is None


def test_unreadable_saved_value_is_reported(make_dlg, capsys):
    d = make_dlg({"laplacian_threshold": "high"})
    assert "Could not load calibration" in capsys.readouterr().out and d._loading_config is False


def test_color_imbalance_and_exposure_saved(make_dlg, user_root):
    d = make_dlg({})
    d.checkBox_UseColorImbalance.setChecked(True)
    d.doubleSpinBox_ColorImbalanceThreshold.setValue(55.0)
    d.checkBox_UseOverexposure.setChecked(True)
    d.doubleSpinBox_OverexposureLimit.setValue(12.0)
    t = config(user_root)["triage"]
    assert t["use_color_imbalance"] is True and t["color_imbalance_threshold"] == pytest.approx(0.55)
    assert t["use_overexposure"] is True and t["overexposure_limit"] == pytest.approx(0.12)
    assert d.doubleSpinBox_ColorImbalanceThreshold.isEnabled() and d.doubleSpinBox_OverexposureLimit.isEnabled()


def test_settings_that_cannot_be_saved(make_dlg, user_root, monkeypatch, capsys):
    d = make_dlg({})
    monkeypatch.setattr(d, "_get_settings_folder", lambda: str(user_root / "missing"))
    d.checkBox_UseColorImbalance.toggle()
    d.checkBox_UseOverexposure.toggle()
    out = capsys.readouterr().out
    assert "Could not save color imbalance settings" in out and "Could not save triage settings" in out


@pytest.mark.parametrize("folder, warned", [("/data/site_a", False), ("/data/site_b", True)])
def test_focus_region_folder_check(make_dlg, folder, warned):
    d = make_dlg({"focus_roi": ROI, "calibration_folder": "/data/site_a"}, folder=folder)
    d.checkBox_UseFocusROI.setChecked(True)
    assert (d.prompts.titles() == ["Focus Region Mismatch"]) is warned
    d.checkBox_UseFocusROI.setChecked(False)


def test_focus_region_check_without_saved_folder(make_dlg, user_root):
    d = make_dlg({"focus_roi": ROI})
    d.checkBox_UseFocusROI.setChecked(True)
    (user_root / "Settings" / APP_CONFIG_FILENAME).unlink()
    d.checkBox_UseFocusROI.setChecked(False)
    d.checkBox_UseFocusROI.setChecked(True)
    assert d.prompts.shown == []


def test_focus_region_checkbox_state_is_saved(make_dlg, user_root):
    """Unchecking Use Focus Region is saved (only the checked state was saved, so it came back checked)."""
    d = make_dlg({"focus_roi": ROI, "use_focus_roi": True})
    assert d.getFocusROI() == ROI and config(user_root)["triage"]["use_focus_roi"] is True
    d.checkBox_UseFocusROI.setChecked(False)
    assert d.getFocusROI() is None and config(user_root)["triage"]["use_focus_roi"] is False
    assert not make_dlg(write=False).checkBox_UseFocusROI.isChecked()


def test_focus_region_disabled_without_a_region(make_dlg):
    d = make_dlg({"use_focus_roi": True, "focus_roi": [0.1, 0.2]})
    assert not d.checkBox_UseFocusROI.isEnabled() and not d.checkBox_UseFocusROI.isChecked()


def test_calibration_dialog(make_dlg, user_root, monkeypatch):
    opened = []

    class Calibrate(QtCore.QObject):
        calibration_applied = QtCore.pyqtSignal(object)

        def __init__(self, parent=None, triage_folder=""):
            super().__init__()
            opened.append(triage_folder)

        def exec_(self):
            path = user_root / "Settings" / APP_CONFIG_FILENAME
            cfg = json.loads(path.read_text())
            cfg.setdefault("triage", {})["focus_roi"] = ROI
            path.write_text(json.dumps(cfg))
            import types
            self.calibration_applied.emit(types.SimpleNamespace(laplacian_threshold=420.4, brightness_min=180.0,
                                                                brightness_max=30.0))
            return 1
    monkeypatch.setattr(to, "TriageCalibrateDlg", Calibrate)
    d = make_dlg({}, folder="/data/site")
    d.sliderBrightnessMax.setValue(100)
    d.pushButton_Calibrate.click()
    assert opened == ["/data/site"] and d.sliderLaplacian.value() == 420
    assert (d.sliderBrightnessMin.value(), d.sliderBrightnessMax.value()) == (180, 30)
    assert d.checkBox_UseFocusROI.isEnabled()


def test_reference_image_and_getters(make_dlg):
    d = make_dlg()
    d.prompts.open_path = ""
    d.pushButton_SelectReferenceImage.click()
    assert d.getReferenceImageFilename() == ""
    d.prompts.open_path = "/data/ref.jpg"
    d.pushButton_SelectReferenceImage.click()
    assert d.getReferenceImageFilename() == "/data/ref.jpg" and d.lineEdit_ReferenceImagePath.text() == "/data/ref.jpg"
    d.checkBoxTriageImagesReport.setChecked(True)
    d.checkBoxTriageImagesMove.setChecked(False)
    d.checkBox_UseFftBlur.setChecked(True)
    d.checkBox_TriageImages_SavePolylines.setChecked(True)
    d.checkBox_TriageImages_CorrectAlignment.setChecked(False)
    d.doubleSpinBox_TriageOptions_RotationThreshold.setValue(1.5)
    assert (d.getCreateReport(), d.getMoveImages(), d.getUseFftBlur(), d.getSavePolylines(),
            d.getCorrectAlignment(), d.getRotationThreshold()) == (True, False, True, True, False, 1.5)


def test_fft_calibration(make_dlg):
    assert make_dlg({"fft_calibration": {"overlap": False}}).getFftCalibration() == {"overlap": False}

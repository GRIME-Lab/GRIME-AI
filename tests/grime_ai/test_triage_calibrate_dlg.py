#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/triage/TriageCalibrateDlg.py: the triage calibration dialog. The focus region image browser, drawing and
clearing the focus region (saved and restored), the warning about overwriting a calibration, the folder checks
before a run, running the calibration in the background, showing and saving its results (blur, brightness, color
imbalance and FFT blur), Apply and Close, and Cancel while a calibration is running.

Runs offscreen in a temporary GRIME-AI folder. Message boxes and file pickers are replaced with set answers; the
calibrator is a stand-in returning set results.
"""
import json

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.triage.TriageCalibrateDlg as tc  # noqa: E402
from GRIME_AI.app_identity import APP_CONFIG_FILENAME  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def images(folder, names=("b.jpg", "a.png", "c.tif", "notes.txt")):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        if n.endswith(".txt"):
            (folder / n).write_text("x")
        else:
            cv2.imwrite(str(folder / n), np.full((30, 40, 3), 100, np.uint8))
    return str(folder)


def config(user_root):
    path = user_root / "Settings" / APP_CONFIG_FILENAME
    return json.loads(path.read_text()) if path.exists() else {}


def write_config(user_root, data):
    (user_root / "Settings").mkdir(parents=True, exist_ok=True)
    (user_root / "Settings" / APP_CONFIG_FILENAME).write_text(json.dumps(data))


class Result(tc.CalibrationResult):
    def __init__(self, **kw):
        super().__init__()
        self.success, self.laplacian_threshold, self.brightness_min, self.brightness_max = True, 210.0, 35.5, 220.25
        self.n_good, self.n_blurry, self.n_exposure, self.blur_f1 = 10, 4, 3, 0.875
        self.fft_calibration, self.fft_note = {"overlap": False, "roi": None}, "Too few blurry images."
        for k, v in kw.items():
            setattr(self, k, v)


class Calibrator:
    result = None
    calls = []
    fail = None

    def __init__(self, resize_percent=50.0):
        pass

    def calibrate(self, **kw):
        Calibrator.calls.append(kw)
        kw["progress_callback"]("Half way", 50)
        if Calibrator.fail:
            raise ValueError(Calibrator.fail)
        return Calibrator.result


@pytest.fixture
def make_dlg(qapp, user_root, monkeypatch):
    prompts = Prompts(monkeypatch)
    monkeypatch.setattr(tc, "TriageCalibrator", Calibrator)
    Calibrator.result, Calibrator.calls, Calibrator.fail = Result(), [], None
    (user_root / "Settings").mkdir(parents=True, exist_ok=True)
    made = []

    def make(folder=""):
        d = tc.TriageCalibrateDlg(triage_folder=folder)
        d.prompts = prompts
        made.append(d)
        return d

    yield make
    for d in made:
        if d._worker is not None:
            d._worker.wait()
        d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def run(dlg):
    """Run the calibration and deliver the worker's signals."""
    dlg.pushButton_RunCalibration.click()
    if dlg._worker is not None:
        dlg._worker.wait()
    for _ in range(3):
        QtWidgets.QApplication.processEvents()


def fill(dlg, tmp_path, blurry=True, exposure=True, color=False):
    dlg.lineEdit_GoodFolder.setText(images(tmp_path / "good"))
    if blurry:
        dlg.lineEdit_BlurryFolder.setText(images(tmp_path / "blurry"))
    if exposure:
        dlg.lineEdit_ExposureFolder.setText(images(tmp_path / "exposure"))
    if color:
        dlg.lineEdit_ColorImbalanceFolder.setText(images(tmp_path / "color"))


# ----------------------------------------------------------------------------------------------------------------------
# Focus region panel
# ----------------------------------------------------------------------------------------------------------------------
def test_without_triage_folder(make_dlg, tmp_path):
    assert make_dlg().label_FocusImage.text() == "No triage folder selected"
    (tmp_path / "empty").mkdir()
    assert make_dlg(str(tmp_path / "empty")).label_FocusImage.text() == "No images found in triage folder"


def test_browse_images(make_dlg, tmp_path):
    d = make_dlg(images(tmp_path / "site"))
    assert d.label_FocusImageName.text() == "a.png" and d.label_ImageIndex.text() == "1 / 3"
    assert not d.pushButton_PrevImage.isEnabled() and d.pushButton_NextImage.isEnabled()
    d.pushButton_NextImage.click()
    d.pushButton_NextImage.click()
    d._next_image()
    assert d.label_ImageIndex.text() == "3 / 3" and not d.pushButton_NextImage.isEnabled()
    d.pushButton_PrevImage.click()
    d._prev_image()
    d._prev_image()
    assert d.label_ImageIndex.text() == "1 / 3"
    (tmp_path / "site" / "b.jpg").write_bytes(b"x")
    d._next_image()
    assert d.label_FocusImage.text() == "Could not load image"


def test_focus_region_saved_cleared_and_restored(make_dlg, tmp_path, user_root):
    folder = images(tmp_path / "site")
    d = make_dlg(folder)
    d.label_FocusImage.roiChanged.emit([0.1, 0.2, 0.3, 0.4])
    assert d.getFocusROI() == [0.1, 0.2, 0.3, 0.4] and d.pushButton_ClearROI.isEnabled()
    assert config(user_root)["triage"] == {"focus_roi": [0.1, 0.2, 0.3, 0.4], "calibration_folder": folder}
    d.prompts.answer = QtWidgets.QMessageBox.Yes
    d2 = make_dlg(folder)
    assert d2.getFocusROI() == [0.1, 0.2, 0.3, 0.4] and d2.label_FocusImage.normalizedRoi() is not None
    d2.pushButton_ClearROI.click()
    assert d2.getFocusROI() is None and config(user_root)["triage"]["focus_roi"] is None
    assert not d2.pushButton_ClearROI.isEnabled()


@pytest.mark.parametrize("answer, stays", [(QtWidgets.QMessageBox.Yes, True), (QtWidgets.QMessageBox.No, False)])
def test_overwrite_warning(make_dlg, user_root, answer, stays):
    write_config(user_root, {"triage": {"laplacian_threshold": 150}})
    import PyQt5.QtWidgets as qw
    shown = []
    real = qw.QMessageBox.warning
    qw.QMessageBox.warning = lambda *a, **k: shown.append(a[1]) or answer
    try:
        d = make_dlg()
    finally:
        qw.QMessageBox.warning = real
    d.show()
    QtWidgets.QApplication.processEvents()
    assert shown == ["Existing Calibration Found"] and d.isVisible() is stays
    d.hide()


def test_unreadable_settings_are_treated_as_empty(make_dlg, user_root, capsys):
    (user_root / "Settings" / APP_CONFIG_FILENAME).write_text("{bad")
    d = make_dlg()
    assert d._existing_calibration_found() is False and d.getFocusROI() is None
    assert d._read_color_imbalance_threshold_from_config() == 0.5


# ----------------------------------------------------------------------------------------------------------------------
# Folders and the Run button
# ----------------------------------------------------------------------------------------------------------------------
def test_run_button_needs_good_and_one_other_folder(make_dlg, tmp_path):
    d = make_dlg()
    assert not d.pushButton_RunCalibration.isEnabled()
    assert "Good images folder." in d.pushButton_RunCalibration.toolTip()
    d.prompts.folder = str(tmp_path)
    d.pushButton_BrowseGood.click()
    assert d.lineEdit_GoodFolder.text() == str(tmp_path) and not d.pushButton_RunCalibration.isEnabled()
    d.pushButton_BrowseExposure.click()
    assert d.pushButton_RunCalibration.isEnabled() and d.pushButton_RunCalibration.toolTip() == "Run the calibration."
    d.prompts.folder = ""
    d.pushButton_BrowseBlurry.click()
    d.pushButton_BrowseColorImbalance.click()
    assert d.lineEdit_BlurryFolder.text() == ""


def test_run_refused_for_bad_folders(make_dlg, tmp_path):
    d = make_dlg()
    (tmp_path / "empty").mkdir()
    d.lineEdit_GoodFolder.setText(str(tmp_path / "empty"))
    d.lineEdit_BlurryFolder.setText(str(tmp_path / "missing"))
    d.lineEdit_ColorImbalanceFolder.setText(images(tmp_path / "color"))
    d.pushButton_RunCalibration.click()
    kind, title, text = d.prompts.shown[-1]
    assert title == "Cannot Run Calibration" and "Good images: folder contains no images" in text
    assert "Blurry images: folder does not exist" in text and "Color imbalance" not in text
    assert Calibrator.calls == []


# ----------------------------------------------------------------------------------------------------------------------
# Running and results
# ----------------------------------------------------------------------------------------------------------------------
def test_calibration_results_shown_then_saved_on_apply(make_dlg, tmp_path, user_root):
    folder = images(tmp_path / "site")
    write_config(user_root, {"triage": {"fft_blur_threshold": 5, "fft_shift_radius": 30}, "other": 1})
    d = make_dlg(folder)
    d.label_FocusImage.roiChanged.emit([0.0, 0.0, 0.5, 0.5])
    fill(d, tmp_path)
    run(d)
    call = Calibrator.calls[0]
    assert call["good_folder"] == str(tmp_path / "good") and call["focus_roi"] == [0.0, 0.0, 0.5, 0.5]
    assert call["color_imbalance_folder"] == ""
    assert (d.lineEdit_ResultLaplacianThreshold.text(), d.lineEdit_ResultBrightnessMin.text(),
            d.lineEdit_ResultBrightnessMax.text(), d.lineEdit_ResultColorImbalance.text(),
            d.lineEdit_ResultFftBlur.text()) == ("210.0", "35.5", "220.2", "0.500", "Calibrated")
    assert d.labelStatus.text() == ("Done. Images: 10 good, 4 blurry, 3 exposure.  Blur F1: 0.875.\n"
                                    "FFT blur calibrated.")
    assert d.progressBar.value() == 50 and d.pushButton_ApplyAndClose.isEnabled()
    assert "laplacian_threshold" not in config(user_root)["triage"]          # nothing saved before Apply
    applied = []
    d.calibration_applied.connect(lambda r: applied.append((r, config(user_root))))
    d.pushButton_ApplyAndClose.click()
    (result, saved), = applied                                            # saved before the options dialog hears
    assert result is Calibrator.result and d.result() == QtWidgets.QDialog.Accepted
    assert saved["other"] == 1 and saved["triage"]["laplacian_threshold"] == 210.0
    assert saved["triage"]["fft_calibration"] == {"overlap": False, "roi": None}
    assert "fft_blur_threshold" not in saved["triage"] and "fft_shift_radius" not in saved["triage"]
    assert saved["triage"]["calibration_folder"] == folder


def test_calibration_not_saved_without_apply(make_dlg, tmp_path, user_root):
    write_config(user_root, {"triage": {"laplacian_threshold": 99.0}})
    d = make_dlg()
    fill(d, tmp_path)
    run(d)
    d.reject()
    assert config(user_root)["triage"]["laplacian_threshold"] == 99.0


@pytest.mark.parametrize("result, field, words", [
    (dict(n_blurry=0), "Not run", "Done. Images: 10 good, 0 blurry, 3 exposure."),
    (dict(fft_calibration=None), "Not calibrated", "\nToo few blurry images."),
    (dict(fft_calibration={"overlap": True}), "Overlap", "one fixed threshold halfway between them"),
])
def test_fft_blur_results(make_dlg, tmp_path, user_root, result, field, words):
    write_config(user_root, {"triage": {"fft_calibration": {"old": 1}}})
    Calibrator.result = Result(**result)
    d = make_dlg()
    d.prompts.answer = QtWidgets.QMessageBox.Yes
    fill(d, tmp_path)
    run(d)
    assert d.lineEdit_ResultFftBlur.text() == field and words in d.labelStatus.text()
    assert config(user_root)["triage"]["fft_calibration"] == {"old": 1}   # nothing saved before Apply
    d.pushButton_ApplyAndClose.click()
    kept = config(user_root)["triage"].get("fft_calibration")
    if result.get("fft_calibration", "x") is None:
        assert kept is None                               # blurry images given but not separable: old one dropped
    elif "n_blurry" in result:
        assert kept == {"overlap": False, "roi": None}


@pytest.mark.parametrize("answer, shown", [(QtWidgets.QMessageBox.Yes, "0.420"), (QtWidgets.QMessageBox.No, "0.300")])
def test_color_imbalance_threshold_choice(make_dlg, tmp_path, user_root, answer, shown):
    write_config(user_root, {"triage": {"color_imbalance_threshold": 0.3}})
    Calibrator.result = Result(n_color_imbalance=5, color_imbalance_threshold=0.42)
    d = make_dlg()
    fill(d, tmp_path, color=True)
    d.prompts.answer = answer
    run(d)
    assert d.lineEdit_ResultColorImbalance.text() == shown
    assert ("question", "Color Imbalance Threshold") == d.prompts.shown[-1][:2]
    assert "Computed color imbalance threshold: 0.420" in d.prompts.shown[-1][2]
    d.pushButton_ApplyAndClose.click()
    assert config(user_root)["triage"]["color_imbalance_threshold"] == float(shown)


def test_failed_calibration(make_dlg, tmp_path, user_root):
    Calibrator.result = Result(success=False, error_message="No images found in the Good folder.")
    d = make_dlg()
    fill(d, tmp_path)
    run(d)
    assert d.labelStatus.text() == "Error: No images found in the Good folder."
    assert d.prompts.shown[-1][:2] == ("critical", "Calibration Failed") and not d.pushButton_ApplyAndClose.isEnabled()
    assert "laplacian_threshold" not in config(user_root).get("triage", {})
    applied = []
    d.calibration_applied.connect(applied.append)
    d._apply_and_close()
    assert applied == []


def test_calibrator_error_is_reported(make_dlg, tmp_path):
    Calibrator.fail = "out of memory"
    d = make_dlg()
    fill(d, tmp_path)
    run(d)
    assert d.labelStatus.text() == "Error: ValueError: out of memory" and d.pushButton_RunCalibration.isEnabled()


def test_cancel_while_running_discards_the_result(make_dlg, tmp_path, user_root):
    """Cancel during a calibration discards its result (it was still shown, asked about and saved when the
    calibration finished, overwriting the saved calibration)."""
    import threading
    gate = threading.Event()

    class Slow(Calibrator):
        def calibrate(self, **kw):
            gate.wait(10)
            return Result()
    tc.TriageCalibrator = Slow
    try:
        d = make_dlg()
        fill(d, tmp_path)
        d.pushButton_RunCalibration.click()
        d.pushButton_Cancel.click()
        gate.set()
        d._worker.wait()
        for _ in range(3):
            QtWidgets.QApplication.processEvents()
    finally:
        tc.TriageCalibrator = Calibrator
    assert d.result() == QtWidgets.QDialog.Rejected and d.lineEdit_ResultLaplacianThreshold.text() == ""
    assert "laplacian_threshold" not in config(user_root).get("triage", {})


def test_settings_that_cannot_be_written(make_dlg, tmp_path, user_root, monkeypatch, capsys):
    d = make_dlg()
    monkeypatch.setattr(d, "_get_config_path", lambda: str(tmp_path / "missing" / "x.json"))
    d._save_to_config(Result())
    assert "Could not write config" in capsys.readouterr().out
    monkeypatch.setattr(d, "_load_config", lambda: (_ for _ in ()).throw(ValueError("bad")))
    d._save_to_config(Result())
    d._save_focus_roi_to_config()
    d._load_focus_roi_from_config()
    out = capsys.readouterr().out
    assert "Could not save calibration: bad" in out and "Could not save focus ROI: bad" in out
    assert "Could not load focus ROI: bad" in out and d._existing_calibration_found() is False
    assert d._read_color_imbalance_threshold_from_config() == 0.5


def test_dialog_deleted_while_calibration_runs(make_dlg, tmp_path, user_root):
    """Deleting the dialog while a calibration runs leaves the thread running to its end (the thread was deleted
    with the dialog, which ends the application: closing Triage Options deletes this dialog)."""
    import gc
    import threading
    gate = threading.Event()

    class Slow(Calibrator):
        def calibrate(self, **kw):
            gate.wait(10)
            return Result()
    tc.TriageCalibrator = Slow
    try:
        d = tc.TriageCalibrateDlg()
        fill(d, tmp_path)
        d.pushButton_RunCalibration.click()
        d.pushButton_Cancel.click()
        d.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        del d
        gc.collect()
        assert len(tc._RUNNING_WORKERS) == 1
        gate.set()
        for _ in range(50):
            for w in list(tc._RUNNING_WORKERS):
                w.wait()
            QtWidgets.QApplication.processEvents()
            if not tc._RUNNING_WORKERS:
                break
    finally:
        tc.TriageCalibrator = Calibrator
    assert not tc._RUNNING_WORKERS and "laplacian_threshold" not in config(user_root).get("triage", {})

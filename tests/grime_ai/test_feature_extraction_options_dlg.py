#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/FeatureExtractionOptionsDlg.py: the Feature Extraction Options dialog shared by the
ROI Analyzer and Segment Images tabs. Loading the saved options, which fields are enabled for each method and texture,
Restore Defaults, Help for the open tab, checking the Gabor frequencies, and saving with OK.

Runs offscreen in a temporary GRIME-AI folder. Message boxes are replaced with set answers.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.FeatureExtractionOptionsDlg as fe  # noqa: E402
from GRIME_AI.dialogs.ML_image_processing import roi_feature_extraction as rfe  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def dialog(qapp, user_root, monkeypatch):
    (user_root / "Settings").mkdir(parents=True, exist_ok=True)
    prompts = Prompts(monkeypatch)
    made = []

    def make(**changes):
        s = rfe.merged_settings()
        for path, value in changes.items():
            node = s
            keys = path.split("__")
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
        rfe.save_settings(s)
        d = fe.FeatureExtractionOptionsDlg()
        d.prompts = prompts
        made.append(d)
        return d

    yield make
    for d in made:
        d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_loads_saved_options(dialog):
    d = dialog(clustering__method="gmm", clustering__gmm_clusters=5, texture__gabor__enabled=True,
               texture__gabor__frequencies=[0.2, 0.4], texture__wavelet__wavelet="bior1.3", output__excel=False)
    assert d.radio_gmm.isChecked() and d.spin_gmm.value() == 5 and d.spin_gmm.isEnabled()
    assert not d.spin_kmeans.isEnabled() and not d.check_auto.isEnabled()
    assert d.edit_gabor_freqs.text() == "0.2, 0.4" and d.edit_gabor_freqs.isEnabled()
    assert d.combo_wavelet.currentText() == "bior1.3" and not d.combo_wavelet.isEnabled()
    assert not d.check_excel.isChecked() and [d.tabs.tabText(i) for i in range(3)] == ["Color Clusters", "Texture",
                                                                                      "Output"]


def test_mean_shift_fields(dialog):
    d = dialog(clustering__method="meanshift", clustering__meanshift_auto=True)
    assert d.spin_kmeans.isEnabled() and d.check_auto.isEnabled() and d.spin_quantile.isEnabled()
    assert not d.spin_bandwidth.isEnabled()
    d.check_auto.setChecked(False)
    assert d.spin_bandwidth.isEnabled() and not d.spin_quantile.isEnabled()
    d.radio_kmeans.setChecked(True)
    assert not d.check_auto.isEnabled() and not d.spin_bandwidth.isEnabled()


def test_texture_fields_follow_checkboxes(dialog):
    d = dialog()
    for check, fields in ((d.check_lbp, (d.spin_lbp_points, d.spin_lbp_radius)),
                          (d.check_fourier, (d.spin_fourier_rings,)), (d.check_glcm, (d.spin_glcm_distance,))):
        check.setChecked(True)
        assert all(f.isEnabled() for f in fields)
        check.setChecked(False)
        assert not any(f.isEnabled() for f in fields)


def test_ok_saves_options(dialog):
    d = dialog()
    d.radio_meanshift.setChecked(True)
    d.check_auto.setChecked(False)
    d.spin_bandwidth.setValue(22.5)
    d.check_lbp.setChecked(True)
    d.spin_lbp_points.setValue(12)
    d.check_wavelet.setChecked(True)
    d.combo_wavelet.setCurrentText("haar")
    d.check_excel.setChecked(False)
    d.pushButton_ok.click()
    s = rfe.load_settings()
    assert s["clustering"]["method"] == "meanshift" and s["clustering"]["meanshift_bandwidth"] == 22.5
    assert s["texture"]["lbp"] == {"enabled": True, "points": 12, "radius": 1.0}
    assert s["texture"]["wavelet"]["wavelet"] == "haar" and s["output"]["excel"] is False
    assert d.result() == QtWidgets.QDialog.Accepted


@pytest.mark.parametrize("text", ["", "0.1, x", "0, 0.2", "0.6"])
def test_bad_gabor_frequencies_are_refused(dialog, text):
    d = dialog()
    d.check_gabor.setChecked(True)
    d.edit_gabor_freqs.setText(text)
    d.pushButton_ok.click()
    assert d.prompts.titles() == ["Gabor Frequencies"] and d.tabs.currentIndex() == 1
    assert d.result() != QtWidgets.QDialog.Accepted


def test_gabor_frequencies_with_semicolons(dialog):
    d = dialog()
    d.check_gabor.setChecked(True)
    d.edit_gabor_freqs.setText("0.05; 0.5")
    d.pushButton_ok.click()
    assert rfe.load_settings()["texture"]["gabor"] == {"enabled": True, "frequencies": [0.05, 0.5]}
    d2 = dialog()
    d2.edit_gabor_freqs.setText("junk")
    assert d2.get_settings()["texture"]["gabor"]["frequencies"] == []


def test_save_failure_is_reported(dialog, monkeypatch):
    d = dialog()
    monkeypatch.setattr(fe, "save_settings", lambda s: (_ for _ in ()).throw(OSError("read-only")))
    d.pushButton_ok.click()
    assert d.prompts.shown[-1][:2] == ("critical", "Feature Extraction Options") and "read-only" in d.prompts.shown[-1][2]


def test_restore_defaults_and_help(dialog):
    d = dialog(clustering__method="gmm", texture__glcm__enabled=False)
    d.pushButton_defaults.click()
    assert d.radio_kmeans.isChecked() and d.check_glcm.isChecked()
    assert rfe.load_settings()["clustering"]["method"] == "gmm"           # nothing saved until OK
    d.tabs.setCurrentIndex(2)
    d.pushButton_help.click()
    assert d.prompts.shown[-1][1] == "Help: Output" and "Status column" in d.prompts.shown[-1][2]
    d.pushButton_cancel.click()
    assert d.result() == QtWidgets.QDialog.Rejected

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/training_params_panel.py: the Advanced / Guided training parameters. Guided widgets
that mirror the Advanced ones both ways, the accordion, section summaries, the Guided enable rules, the two-column
Advanced form, and installing the panel in the Train Model tab.

Runs offscreen. The panel is checked both on plain widgets and installed in a real Train Model tab in a temporary
GRIME-AI folder.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.training_params_panel as tp  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def tab(qapp, user_root, monkeypatch):
    from GRIME_AI.utils import theme
    from GRIME_AI.ml_core import device_utils
    import GRIME_AI.dialogs.ML_image_processing.training_tab as tt
    Prompts(monkeypatch)
    monkeypatch.setattr(theme, "on_change", lambda *a, **k: None)
    monkeypatch.setattr(device_utils, "gpu_available", lambda: True)
    monkeypatch.setattr(device_utils, "gpu_name", lambda: "Test GPU")
    t = tt.TrainingTab()
    yield t
    t.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def spin(lo=0, hi=100, value=5):
    w = QtWidgets.QSpinBox()
    w.setRange(lo, hi)
    w.setValue(value)
    return w


@pytest.mark.parametrize("make, change, read", [
    (lambda: spin(), lambda w: w.setValue(9), lambda w: w.value()),
    (lambda: _double(), lambda w: w.setValue(0.25), lambda w: w.value()),
    (lambda: _combo(), lambda w: w.setCurrentIndex(2), lambda w: w.currentIndex()),
    (lambda: QtWidgets.QCheckBox(), lambda w: w.setChecked(True), lambda w: w.isChecked()),
    (lambda: QtWidgets.QLineEdit("a"), lambda w: w.setText("b"), lambda w: w.text()),
])
def test_mirror_both_ways(qapp, make, change, read):
    adv = make()
    adv.setToolTip("tip")
    m = tp._Mirror(adv)
    changed = []
    m.changed.connect(lambda: changed.append(True))
    assert read(m.clone) == read(adv) and m.clone.toolTip() == "tip"
    change(m.clone)
    assert read(adv) == read(m.clone) and len(changed) == 1
    adv2 = make()
    change(adv2)
    tp._Mirror._set(adv, tp._Mirror._get(make()))
    assert read(m.clone) == read(adv)


def _double():
    w = QtWidgets.QDoubleSpinBox()
    w.setDecimals(3)
    w.setRange(0.0, 1.0)
    w.setSingleStep(0.05)
    return w


def _combo():
    w = QtWidgets.QComboBox()
    w.addItems(["a", "b", "c"])
    return w


def test_guided_edit_reaches_advanced_handlers(qapp):
    """A Guided edit runs the Advanced widget's own handlers (they were blocked, so e.g. the Advanced scheduler fields
    stayed disabled after turning the scheduler on in Guided)."""
    adv = QtWidgets.QCheckBox()
    seen = []
    adv.toggled.connect(seen.append)
    m = tp._Mirror(adv)
    m.clone.setChecked(True)
    assert adv.isChecked() and seen == [True]


def test_unsupported_widget(qapp):
    with pytest.raises(TypeError, match="Unsupported widget type"):
        tp._Mirror(QtWidgets.QLabel())


def test_accordion_opens_one_section_at_a_time(qapp):
    acc = tp.Accordion()
    a = acc.add_section("A", QtWidgets.QLabel("a"))
    b = acc.add_section("B", QtWidgets.QLabel("b"))
    a.toggle.setChecked(True)
    assert not a.content.isHidden() and a.toggle.arrowType() == QtCore.Qt.DownArrow
    b.toggle.setChecked(True)
    assert not a.toggle.isChecked() and a.content.isHidden() and not b.content.isHidden()
    b.set_summary("3 epochs")
    assert b.summary.text() == "3 epochs"


def test_reflow_only_form_layouts(qapp):
    box = QtWidgets.QGroupBox()
    QtWidgets.QVBoxLayout(box)
    tp._reflow_two_columns(box)
    assert isinstance(box.layout(), QtWidgets.QVBoxLayout)
    box2 = QtWidgets.QGroupBox()
    form = QtWidgets.QFormLayout(box2)
    for i in range(3):
        form.addRow(f"L{i}", QtWidgets.QLineEdit())
    tp._reflow_two_columns(box2)
    grid = box2.layout()
    assert isinstance(grid, QtWidgets.QGridLayout)
    assert grid.itemAtPosition(0, 3).widget().text() == "L1" and grid.itemAtPosition(1, 0).widget().text() == "L2"


def test_install_needs_a_layout_slot(qapp):
    fake = type("Tab", (), {})()
    fake.groupBox_trainingParameters = QtWidgets.QGroupBox()
    fake._find_container_layout_and_index = lambda w: (None, -1)
    with pytest.raises(RuntimeError, match="Could not locate layout slot"):
        tp.install_guided_panel(fake)


def test_installed_panel(tab):
    g = tab.guided_params_panel
    common = {"lineEdit_siteName", "spinBox_epochs", "spinBox_batchSize", "lineEdit_learningRates",
              "doubleSpinBox_weightDecay", "checkBox_lrScheduler", "doubleSpinBox_lrSchedulerFactor",
              "spinBox_lrSchedulerPatience", "lineEdit_lrSchedulerMinLR", "checkBox_earlyStopping",
              "spinBox_patience", "comboBox_validationOverlayMode",
              "spinBox_validationOverlayInterval", "spinBox_validationOverlaySamples",
              "spinBox_maxBestCheckpoints"}
    blob = {"spinBox_blobFilterRadius", "radioButton_blobRadiusManual", "radioButton_blobRadiusComputed"}
    segformer = {"comboBox_backboneSize", "spinBox_segformerInputSize", "comboBox_lossFunction", "checkBox_useLoRA",
                 "spinBox_loraRank", "spinBox_loraAlpha", "doubleSpinBox_loraDropout"}
    cascade = {"spinBox_cascadePositivePoints", "spinBox_cascadeNegativeBalance", "doubleSpinBox_cascadeEdgeDistance",
               "doubleSpinBox_cascadePointSpacing", "doubleSpinBox_cascadeMinRegion", "spinBox_cascadeMinOverlap",
               "doubleSpinBox_cascadeFlagIoU", "doubleSpinBox_cascadeDegradeAmount", "spinBox_cascadeDropChance"}
    yolo = {"comboBox_yoloWeights"}
    augmentation = {"checkBox_useAugmentation", "spinBox_augmentationPercent", "checkBox_augHorizontalFlip",
                    "checkBox_augVerticalFlip", "doubleSpinBox_augRotation", "spinBox_augBrightness",
                    "spinBox_augContrast"}
    assert set(g._mirrors) == common | blob | segformer | cascade | yolo | augmentation
    size = g._mirrors["spinBox_segformerInputSize"].clone
    adv = tab.spinBox_segformerInputSize
    assert (size.singleStep(), size.suffix(), size.minimum(), size.maximum()) == (
        adv.singleStep(), adv.suffix(), adv.minimum(), adv.maximum())
    assert g.sec_basics.toggle.isChecked() and "GPU: Test GPU" in " ".join(
        lbl.text() for lbl in g.findChildren(QtWidgets.QLabel))
    blob = tab.groupBox_blobFilter
    assert blob.parent() is not None and tab.findChild(QtWidgets.QGroupBox, "groupBox_trainingParametersWrapper")


def test_guided_edits_update_advanced_and_summaries(tab):
    g = tab.guided_params_panel
    m = g._mirrors
    m["lineEdit_siteName"].clone.setText("Hermann")
    m["spinBox_epochs"].clone.setValue(11)
    assert tab.lineEdit_siteName.text() == "Hermann" and tab.spinBox_epochs.value() == 11
    assert g.sec_basics.summary.text().startswith("Hermann · 11 epochs")
    m["checkBox_lrScheduler"].clone.setChecked(False)
    assert not tab.checkBox_lrScheduler.isChecked() and not tab.spinBox_lrSchedulerPatience.isEnabled()
    assert not m["spinBox_lrSchedulerPatience"].clone.isEnabled() and "scheduler off" in g.sec_sched.summary.text()
    m["checkBox_lrScheduler"].clone.setChecked(True)
    assert tab.spinBox_lrSchedulerPatience.isEnabled()
    m["checkBox_earlyStopping"].clone.setChecked(False)
    assert not m["spinBox_patience"].clone.isEnabled() and "no early stop" in g.sec_sched.summary.text()
    m["comboBox_validationOverlayMode"].clone.setCurrentIndex(2)
    assert tab.spinBox_validationOverlayInterval.isEnabled()
    assert m["spinBox_validationOverlayInterval"].clone.isEnabled() is (
        "every n" in tab.comboBox_validationOverlayMode.currentText().lower())


def test_advanced_edits_update_guided(tab):
    m = tab.guided_params_panel._mirrors
    tab.doubleSpinBox_weightDecay.setValue(0.03)
    tab.lineEdit_learningRates.setText("0.001")
    assert m["doubleSpinBox_weightDecay"].clone.value() == pytest.approx(0.03)
    assert "lr 0.001" in tab.guided_params_panel.sec_opt.summary.text()


def test_summary_errors_are_ignored(tab, monkeypatch):
    g = tab.guided_params_panel
    g.tab = object()
    g._refresh_summaries()


def test_no_gpu_row(qapp, monkeypatch):
    from GRIME_AI.ml_core import device_utils
    monkeypatch.setattr(device_utils, "gpu_available", lambda: (_ for _ in ()).throw(RuntimeError("driver")))
    row = tp.GuidedTrainingParamsPanel._gpu_status_row(None)
    assert "none detected" in row.findChildren(QtWidgets.QLabel)[0].text()

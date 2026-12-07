#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/ML_ImageProcessingDlg.py: the ML Image Processing dialog. Its tabs (a missing or
broken tab is skipped), tab plugins, the train and segment signals, opening with missing or damaged settings, the
settings collected from the tabs, the values the main window reads, keys that must not close it, and the combined
COCO file.

Runs offscreen in a temporary GRIME-AI folder. Message boxes and file pickers are replaced with set answers.
"""
import json
import os
import sys
import types

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("torch")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

# The dialog switches matplotlib to the Qt5Agg backend on import; the test run keeps its headless one.
import matplotlib  # noqa: E402
_use = matplotlib.use
matplotlib.use = lambda *a, **k: None
try:
    import GRIME_AI.dialogs.ML_image_processing.ML_ImageProcessingDlg as md  # noqa: E402
finally:
    matplotlib.use = _use
from GRIME_AI.dialogs.ML_image_processing.model_config_manager import ModelConfigManager  # noqa: E402

TABS = ["Train Model", "Segment Images", "ROI Analyzer", "COCO 1.0 Generator", "Annotation Analyzer", "COCO Viewer"]


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def make_dialog(qapp, user_root, monkeypatch):
    from GRIME_AI.utils import theme
    from GRIME_AI.ml_core import device_utils
    import GRIME_AI.plugins as plugins
    prompts = Prompts(monkeypatch)
    monkeypatch.setattr(theme, "on_change", lambda *a, **k: None)
    monkeypatch.setattr(device_utils, "gpu_available", lambda: True)
    monkeypatch.setattr(device_utils, "gpu_name", lambda: "Test GPU")
    monkeypatch.setattr(plugins, "discover", lambda surface=None: [])
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    from GRIME_AI import JSON_Editor
    (settings / JSON_Editor.APP_CONFIG_FILENAME).write_text("{}")
    made = []

    def make(config_text=None):
        if config_text is not None:
            (settings / "site_config.json").write_text(config_text)
        dlg = md.ML_ImageProcessingDlg()
        dlg.prompts = prompts
        made.append(dlg)
        return dlg

    yield make
    for dlg in made:
        dlg.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def tab_titles(dlg):
    return [dlg.tabWidget.tabText(i) for i in range(dlg.tabWidget.count())]


def saved(user_root):
    return json.loads((user_root / "Settings" / "site_config.json").read_text())


def test_opens_with_every_tab(make_dialog):
    dlg = make_dialog()
    assert tab_titles(dlg) == TABS
    assert dlg.training_tab is not None and dlg.segment_tab is not None and dlg.roi_tab.listWidget_filmstrip is not None
    assert dlg.width() >= dlg.minimumWidth()


@pytest.mark.parametrize("text", [None, "", "{bad", "{}", "[1, 2]"])
def test_missing_or_damaged_settings_open_from_the_template(make_dialog, user_root, text):
    """Missing, empty, damaged or empty-object settings open from the template (an empty object made the dialog
    collect values from attributes it does not have, and it failed to open)."""
    path = user_root / "Settings" / "site_config.json"
    if text is None and path.exists():
        path.unlink()
    dlg = make_dialog(text)
    assert dlg.site_config == ModelConfigManager.create_template()
    assert saved(user_root)["load_model"]["MODEL_CFG"] == ModelConfigManager.create_template()["load_model"]["MODEL_CFG"]


def test_saved_settings_are_kept(make_dialog, user_root):
    cfg = ModelConfigManager.create_template()
    cfg["siteName"] = "Hermann"
    dlg = make_dialog(json.dumps(cfg))
    assert dlg.site_config["siteName"] == "Hermann" and dlg.training_tab.lineEdit_siteName.text() == "Hermann"


def test_signals_are_forwarded(make_dialog):
    dlg = make_dialog()
    seen = []
    dlg.ml_train_signal.connect(lambda: seen.append("train"))
    dlg.ml_segment_signal.connect(lambda: seen.append("segment"))
    dlg.training_tab.ml_train_signal.emit()
    dlg.segment_tab.ml_segment_signal.emit()
    assert seen == ["train", "segment"]


def test_values_collected_from_the_tabs(make_dialog, tmp_path, user_root):
    """The dialog's settings come from its tabs (they were read from attributes the dialog does not have, which
    raised; accept() and the main window's get_values() call failed)."""
    dlg = make_dialog()
    dlg.training_tab.lineEdit_siteName.setText("Hermann")
    dlg.training_tab.lineEdit_model_training_images_path.setText(str(tmp_path))
    dlg.training_tab.spinBox_epochs.setValue(7)
    dlg.segment_tab.lineEdit_output_folder.setText("/out")
    dlg.segment_tab.radioButton_segment_model_segformer.setChecked(True)
    v = dlg.get_values()
    assert v["siteName"] == "Hermann" and v["number_of_epochs"] == 7 and v["folder_path"] == str(tmp_path)
    assert v["load_model"]["MODEL"] == "segformer" and v["load_model"]["output_folder"] == "/out"
    assert dlg.get_values({"extra": 1})["extra"] == 1
    dlg.accept()
    assert saved(user_root)["siteName"] == "Hermann" and dlg.result() == QtWidgets.QDialog.Accepted


def test_values_without_tabs(make_dialog):
    dlg = make_dialog()
    dlg.training_tab = dlg.segment_tab = None
    assert dlg.get_values({"a": 1}) == {"a": 1}


def test_values_read_by_the_main_window(make_dialog):
    dlg = make_dialog()
    seg = dlg.segment_tab
    seg.checkBox_copyOriginalModelImage.setChecked(False)
    seg.checkBox_save_predicted_masks.setChecked(True)
    seg.checkBox_save_probability_maps.setChecked(False)
    seg.checkBox_save_diagnostic_panels.setChecked(True)
    seg.checkBox_use_tta.setChecked(True)
    assert (dlg.get_copy_original_image(), dlg.get_saved_masks(), dlg.get_save_probability_maps(),
            dlg.get_save_diagnostic_panels()) == (False, True, False, True)
    assert dlg.get_use_tta() is False                                   # TTA is SegFormer only
    seg.radioButton_segment_model_segformer.setChecked(True)
    assert dlg.get_use_tta() is True and dlg.get_selected_segment_model() == "segformer"
    seg.selected_label_categories = [{"id": 2, "name": "Water"}]
    assert dlg.get_selected_label_categories() == [{"id": 2, "name": "Water"}]
    assert dlg.get_selected_training_model() == "sam2" and dlg.get_selected_training_labels() == []
    del seg.checkBox_use_tta
    assert dlg.get_use_tta() is False


def test_escape_and_enter_do_not_close(make_dialog):
    dlg = make_dialog()
    dlg.show()
    for key in (QtCore.Qt.Key_Escape, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
        event = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, QtCore.Qt.NoModifier)
        dlg.keyPressEvent(event)
        assert event.isAccepted() and dlg.isVisible()
    dlg.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_A, QtCore.Qt.NoModifier))
    dlg.buttonBox_close.rejected.emit()
    assert not dlg.isVisible() and dlg.result() == QtWidgets.QDialog.Rejected


# ----------------------------------------------------------------------------------------------------------------------
# Tabs that cannot load, and plugins
# ----------------------------------------------------------------------------------------------------------------------
def test_missing_or_broken_tabs_are_skipped(make_dialog, monkeypatch, capsys):
    dlg = make_dialog()
    before = dlg.tabWidget.count()
    assert dlg._add_tab_safe("Gone", "GRIME_AI.dialogs.ML_image_processing.no_such_tab", "X") is None
    assert dlg._add_tab_safe("No UI", md.__package__ + ".roi_analyzer_tab", "ROIAnalyzerTab",
                             ui_rel="ML_image_processing/missing.ui") is None
    assert dlg._add_tab_safe("Bad class", md.__package__ + ".roi_analyzer_tab", "NoSuchClass") is None
    out = capsys.readouterr().out
    assert "'Gone' tab skipped (module not found)" in out and "'No UI' tab skipped (UI file not found)" in out
    assert "'Bad class' tab unavailable: AttributeError" in out and dlg.tabWidget.count() == before


@pytest.fixture
def restore_modules():
    """Put sys.modules back as it was, so later tests patch the same module objects the code uses."""
    before = dict(sys.modules)
    yield
    for name in [m for m in sys.modules if m not in before]:
        del sys.modules[name]
    sys.modules.update(before)


def test_dev_reload_reimports_the_tab(make_dialog, monkeypatch, capsys, restore_modules):
    from GRIME_AI.app_identity import APP_ID
    dlg = make_dialog()
    monkeypatch.setenv(f"{APP_ID}_DEV_RELOAD", "1")
    name = md.__package__ + ".mask_viewer"
    old = sys.modules[name]
    tab = dlg._add_tab_safe("Viewer again", name, "CocoViewerTab")
    assert tab is not None and sys.modules[name] is not old and "dev reload" in capsys.readouterr().out
    assert sys.modules[md.__package__ + ".model_config_manager"] is not None


def test_plugins(make_dialog, monkeypatch, capsys):
    import GRIME_AI.plugins as plugins
    good = types.SimpleNamespace(title="Water Level")
    bad = types.SimpleNamespace(title="Broken")

    def load(info, parent=None):
        if info is bad:
            raise ImportError("missing dependency")
        return QtWidgets.QWidget(parent)
    monkeypatch.setattr(plugins, "discover", lambda surface=None: [good, bad])
    monkeypatch.setattr(plugins, "load_widget", load)
    dlg = make_dialog()
    assert tab_titles(dlg)[-1] == "* Water Level"
    assert "plugin 'Broken' unavailable: ImportError: missing dependency" in capsys.readouterr().out


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_load_config_from_json(make_dialog, tmp_path, capsys, monkeypatch):
    dlg = make_dialog()
    assert dlg.load_config_from_json(str(tmp_path / "none.json")) == {}
    (tmp_path / "bad.json").write_text("{bad")
    assert dlg.load_config_from_json(str(tmp_path / "bad.json")) == {}
    (tmp_path / "ok.json").write_text('{"a": 1}')
    assert dlg.load_config_from_json(str(tmp_path / "ok.json")) == {"a": 1}
    # A read error other than bad JSON (the same on every platform).
    monkeypatch.setattr(md, "open", lambda *a, **k: (_ for _ in ()).throw(PermissionError("locked")), raising=False)
    assert dlg.load_config_from_json(str(tmp_path / "ok.json")) == {}
    assert "Unexpected error loading config" in capsys.readouterr().out


def test_find_coco_products(make_dialog, tmp_path):
    dlg = make_dialog()
    (tmp_path / "a" / "COCO Products").mkdir(parents=True)
    (tmp_path / "b" / "c" / "COCO Products").mkdir(parents=True)
    assert sorted(os.path.relpath(p, tmp_path) for p in dlg.find_coco_products(str(tmp_path))) == [
        os.path.join("a", "COCO Products"), os.path.join("b", "c", "COCO Products")]
    assert dlg.find_coco_products(str(tmp_path / "a" / "COCO Products")) == []


def test_combined_coco_file(make_dialog, tmp_path):
    import cv2
    import numpy as np
    dlg = make_dialog()
    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((20, 30, 3), np.uint8))
    pts = [QtCore.QPointF(0, 0), QtCore.QPointF(10, 0), QtCore.QPointF(10, 10), QtCore.QPointF(0, 10)]
    dlg.annotation_store = {str(tmp_path / "a.jpg"): [{"points": pts, "label": {"id": 2, "name": "Water"}}],
                            str(tmp_path / "gone.jpg"): [{"points": pts, "label": {"id": 2, "name": "Water"}}],
                            str(tmp_path / "empty.jpg"): []}
    dlg.save_coco_for_all_images(str(tmp_path))
    coco = json.loads((tmp_path / "annotations" / "coco_all.json").read_text())
    assert coco["images"] == [{"id": 1, "file_name": "a.jpg", "width": 30, "height": 20}]
    ann = coco["annotations"][0]
    assert ann["bbox"] == [0, 0, 10, 10] and ann["area"] == 100.0 and ann["segmentation"] == [[0, 0, 10, 0, 10, 10, 0,
                                                                                              10]]
    assert coco["categories"] == [{"id": 2, "name": "Water", "supercategory": ""}]

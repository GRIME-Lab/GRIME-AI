#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/training_tab.py: the Train Model tab. Checking COCO training folders, scanning the
training images root, moving folders between Available and Selected (buttons, double-click, drag and drop, Reset),
the label consistency check and its colors, the Train button checks, saving the settings, the model-dependent
controls (LoRA, augmentation, YOLO weights), training splits, hold-out seasons, validation overlays, the LR scheduler,
the blob filter radius and the model name.

Runs offscreen in a temporary GRIME-AI folder. Message boxes and file pickers are replaced with set answers. Training
folders are small generated COCO folders.
"""
import json
import math
import os
import types

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts, make_coco_folder  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.training_tab as tt  # noqa: E402
from GRIME_AI.dialogs.ML_image_processing.model_config_manager import ModelConfigManager  # noqa: E402

WATER, SOIL = {"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def sites(tmp_path):
    """Training root: two matching sites, one missing a category, one with an ID conflict, one with a missing image."""
    root = tmp_path / "training"
    make_coco_folder(root / "Hermann" / "2023", cats=(WATER, SOIL))
    make_coco_folder(root / "Hermann" / "2024", cats=(WATER, SOIL))
    make_coco_folder(root / "Platte", cats=(WATER,))
    make_coco_folder(root / "Pecos", cats=({"id": 3, "name": "Water"}, SOIL))
    make_coco_folder(root / "Broken", images=("a.jpg", "gone.jpg"), on_disk=("a.jpg",))
    return root


@pytest.fixture
def make_tab(qapp, user_root, monkeypatch):
    from GRIME_AI.utils import theme
    from GRIME_AI.ml_core import device_utils
    prompts = Prompts(monkeypatch)
    monkeypatch.setattr(theme, "on_change", lambda *a, **k: None)
    gpu = {"ok": True}
    monkeypatch.setattr(device_utils, "gpu_available", lambda: gpu["ok"])
    monkeypatch.setattr(device_utils, "gpu_name", lambda: "Test GPU")
    made = []

    def make(config=None, has_gpu=True):
        gpu["ok"] = has_gpu
        settings = user_root / "Settings"
        settings.mkdir(parents=True, exist_ok=True)
        from GRIME_AI import JSON_Editor
        app_config = settings / JSON_Editor.APP_CONFIG_FILENAME
        if not app_config.exists():
            app_config.write_text("{}")
        if config is not None:
            full = ModelConfigManager.create_template()
            full.update(config)
            (settings / "site_config.json").write_text(json.dumps(full))
        tab = tt.TrainingTab()
        tab.prompts = prompts
        made.append(tab)
        return tab

    yield make
    for tab in made:
        tab.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def tree_names(tree):
    root = tree.invisibleRootItem()
    return [root.child(i).text(0) for i in range(root.childCount())]


def select(tree, *names):
    tree.clearSelection()
    root = tree.invisibleRootItem()
    for i in range(root.childCount()):
        if root.child(i).text(0).lstrip("★ ") in names:
            root.child(i).setSelected(True)


def open_root(tab, root):
    tab.lineEdit_model_training_images_path.setText(str(root))
    tab.populate_available_folders()


def choose(tab, root, *names):
    """Scan root and move the named folders to Selected, in order."""
    open_root(tab, root)
    for name in names:
        select(tab.listWidget_availableFolders, name)
        tab.pushButton_moveRight.click()


def saved_config(user_root):
    return json.loads((user_root / "Settings" / "site_config.json").read_text())


def ready_to_train(tab, root, *names):
    choose(tab, root, *names)
    tab.lineEdit_siteName.setText("Hermann")
    tab.comboBox_train_label_selection.setCurrentIndex(0)


H23, H24 = os.path.join("Hermann", "2023"), os.path.join("Hermann", "2024")


# ----------------------------------------------------------------------------------------------------------------------
# Checking a training folder
# ----------------------------------------------------------------------------------------------------------------------
def test_check_folder_valid(tmp_path):
    folder = make_coco_folder(tmp_path / "a", images=("a.jpg", "b.png"))
    ok, missing, json_path, orphans, unannotated = tt._check_folder(tmp_path / "a")
    assert ok and missing == [] and orphans == [] and unannotated == []
    assert str(json_path) == os.path.join(folder, "instances_default.json")


def test_check_folder_problems(tmp_path):
    make_coco_folder(tmp_path / "a", images=("a.jpg", "gone.jpg"), on_disk=("a.jpg", "extra.jpg"), orphan=True)
    ok, missing, _, orphans, unannotated = tt._check_folder(tmp_path / "a")
    assert not ok and missing == ["gone.jpg"] and orphans == ["annotation id=7"] and unannotated == ["extra.jpg"]


@pytest.mark.parametrize("content, message", [
    ("{not json", "Cannot parse"),
    (json.dumps({"images": {"a": 1}}), "'images' key missing or not a list"),
    (json.dumps({"images": [{"id": 1}]}), "Missing 'file_name'"),
    (json.dumps({"images": [3]}), "Unsupported image entry type"),
])
def test_check_folder_bad_json(tmp_path, content, message):
    (tmp_path / "instances_default.json").write_text(content)
    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((4, 4, 3), np.uint8))
    ok, missing, _, _, _ = tt._check_folder(tmp_path)
    assert not ok and message in missing[0]


def test_check_folder_plain_names_and_empty_folder(tmp_path):
    (tmp_path / "instances_default.json").write_text(json.dumps({"images": ["a.jpg"]}))
    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((4, 4, 3), np.uint8))
    assert tt._check_folder(tmp_path)[0] is True
    (tmp_path / "empty").mkdir()
    assert tt._check_folder(tmp_path / "empty") == (False, [], None, [], [])


def test_png_training_folder_is_valid(tmp_path):
    """A COCO folder of PNG images is a training set (it was skipped: only .jpg and .jpeg were counted)."""
    make_coco_folder(tmp_path / "a", images=("a.png", "b.png"))
    assert tt._check_folder(tmp_path / "a")[0] is True


def test_system_folders_are_not_scanned(tmp_path):
    """System folders are skipped by name, ignoring case; a user folder whose name only contains one is scanned."""
    for name in ("Windows", "ProgramData", "anaconda3", "windows_cam", os.path.join("site", "Windows")):
        (tmp_path / name).mkdir(parents=True)
    found = sorted(os.path.relpath(p, tmp_path) for p in tt._iter_dirs(tmp_path))
    assert found == ["site", "windows_cam"]
    assert list(tt._iter_dirs(tmp_path / "missing")) == []
    assert tt._is_skipped_folder(os.path.join("C:", "ProgramData", "x")) and not tt._is_skipped_folder("windows_cam")


# ----------------------------------------------------------------------------------------------------------------------
# Opening the tab
# ----------------------------------------------------------------------------------------------------------------------
def test_tab_loads_saved_settings(make_tab, tmp_path):
    cfg = {"siteName": "Hermann", "learningRates": [0.001, 0.0005], "weight_decay": 0.02, "number_of_epochs": 12,
           "batch_size": 4, "max_best_checkpoints": 2, "validation_overlay_mode": "interval",
           "validation_overlay_interval": 3, "validation_overlay_samples": 6, "early_stopping": True, "patience": 7,
           "lr_scheduler_enabled": False, "lr_scheduler_min_lr": 1e-6, "backbone_size": "b2", "segformer_input_size": 768,
           "loss_function": "nonsense", "use_lora": True, "lora_rank": 8, "lora_bias": "lora_only",
           "lora_target_modules": ["query", "value"], "val_split": 0.3, "train_split": 0.5, "split_linked": False,
           "holdout_seasons": ["Fall", "Winter"], "load_model": {"MODEL": "segformer"},
           "train_model": {"TRAINING_CATEGORIES": ["1 - Water"]}}
    tab = make_tab(cfg)
    assert tab.lineEdit_siteName.text() == "Hermann" and tab.lineEdit_learningRates.text() == "0.001,0.0005"
    assert (tab.spinBox_epochs.value(), tab.spinBox_batchSize.value(), tab.spinBox_patience.value()) == (12, 4, 7)
    assert tab._overlay_mode_from_ui() == "interval" and tab.spinBox_validationOverlayInterval.isEnabled()
    assert not tab.checkBox_lrScheduler.isChecked() and not tab.spinBox_lrSchedulerPatience.isEnabled()
    assert tab.comboBox_backboneSize.currentText() == "b2" and tab.comboBox_lossFunction.currentIndex() == 0
    assert tab.spinBox_segformerInputSize.value() == 768
    assert tab._lora_bias_from_ui() == "lora_only" and tab._lora_targets_from_ui() == ["query", "value"]
    assert (tab.spinBox_valSplit.value(), tab.spinBox_trainSplit.value(), tab._split_linked) == (30, 50, False)
    assert tab._get_holdout_seasons() == ["Winter", "Fall"]
    assert tab.selected_training_model == "segformer" and tab.groupBox_loraHyperparameters.isEnabled()
    assert tab.comboBox_train_label_selection.count() == 0          # Reset at startup: labels come from the folders


def test_old_sam3_setting_opens_as_sam2(make_tab):
    tab = make_tab({"load_model": {"MODEL": "sam3"}, "val_split": 0.25})
    assert tab.selected_training_model == "sam2" and tab.radioButton_train_model_SAM2.isChecked()
    assert (tab.spinBox_valSplit.value(), tab.spinBox_trainSplit.value()) == (25, 75)   # older configs: train = 100 - val


def test_no_gpu_disables_train(make_tab, sites):
    """Without a GPU the Train button stays disabled (it was enabled again as soon as the tab finished opening)."""
    tab = make_tab({}, has_gpu=False)
    assert not tab.pushButton_train.isEnabled() and "requires a GPU" in tab.pushButton_train.toolTip()
    ready_to_train(tab, sites, H23)
    assert not tab.pushButton_train.isEnabled() and "requires a GPU" in tab.pushButton_train.toolTip()
    assert "none detected" in " ".join(l.text() for l in tab.guided_params_panel.findChildren(QtWidgets.QLabel))


def test_guided_panel_installed(make_tab):
    tab = make_tab({"siteName": ""})
    tabs = tab.findChild(QtWidgets.QTabWidget, "tabWidget_trainingParameters")
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Advanced", "Guided"] and tabs.currentIndex() == 1
    assert tab._build_tag in tab.groupBox_trainingParameters.toolTip()
    assert make_tab({"siteName": "Hermann"}).findChild(
        QtWidgets.QTabWidget, "tabWidget_trainingParameters").currentIndex() == 0


# ----------------------------------------------------------------------------------------------------------------------
# Scanning the training images root
# ----------------------------------------------------------------------------------------------------------------------
def test_scan_lists_valid_folders_and_reports_problems(make_tab, sites):
    tab = make_tab({})
    open_root(tab, sites)
    assert tree_names(tab.listWidget_availableFolders) == [H23, H24, "Pecos", "Platte"]
    kind, title, text = tab.prompts.shown[-1]
    assert title == "Incomplete Training Sets" and "Broken" in text and "gone.jpg" in text
    first = tab.listWidget_availableFolders.invisibleRootItem().child(0)
    assert [first.child(i).text(0) for i in range(first.childCount())] == ["Image count: 2", "Image size: 32 x 24",
                                                                           "Water (ID=1)", "Soil (ID=2)"]


@pytest.mark.parametrize("images, text", [
    ([{"width": 960, "height": 624}] * 3, "Image size: 960 x 624"),
    ([{"width": 960, "height": 624}] * 3 + [{"width": 1280, "height": 720}],
     "Image sizes: 960 x 624 (3), 1280 x 720 (1)"),
    ([{"file_name": "a.jpg"}], ""),
    ([], ""),
])
def test_folder_image_size_text(images, text):
    """Each folder shows the image size(s) recorded in its annotation file, most common first."""
    assert tt.TrainingTab._image_size_text(images) == text


def test_scan_messages(make_tab, tmp_path):
    tab = make_tab({})
    open_root(tab, "")
    assert tab.prompts.shown == []
    open_root(tab, tmp_path / "nope")
    assert tab.prompts.titles() == ["Invalid Folder"]
    (tmp_path / "empty").mkdir()
    open_root(tab, tmp_path / "empty")
    assert tab.prompts.titles()[-1] == "No Valid Training Sets"


def test_system_root_is_refused_with_a_message(make_tab, tmp_path):
    (tmp_path / "Windows").mkdir()
    make_coco_folder(tmp_path / "Windows" / "site")
    tab = make_tab({})
    open_root(tab, tmp_path / "Windows")
    assert tab.prompts.titles() == ["Folder Not Scanned"] and tree_names(tab.listWidget_availableFolders) == []


@pytest.mark.parametrize("answer, kept", [(QtWidgets.QMessageBox.Yes, []), (QtWidgets.QMessageBox.No, ["Platte"])])
def test_changing_root_asks_about_selected_folders(make_tab, sites, tmp_path, answer, kept):
    tab = make_tab({})
    choose(tab, sites, "Platte")
    tab.prompts.answer = answer
    other = tmp_path / "other"
    make_coco_folder(other / "Elkhorn")
    open_root(tab, other)
    assert "Root Folder Changed" in tab.prompts.titles()
    assert [n.lstrip("★ ") for n in tree_names(tab.listWidget_selectedFolders)] == kept


def test_browse(make_tab, sites, user_root):
    tab = make_tab({})
    committed = []
    tab.trainingImagesCommitted_Signal.connect(committed.append)
    tab.prompts.folder = str(sites)
    tab.pushButton_browse_model_training_images_folder.click()
    assert tab.lineEdit_model_training_images_path.text() == os.path.normpath(str(sites))
    assert committed == [os.path.normpath(str(sites))] and len(tree_names(tab.listWidget_availableFolders)) == 4
    from GRIME_AI.JSON_Editor import JsonEditor
    assert JsonEditor().getValue("Model_Training_Images_Folder") == os.path.normpath(str(sites))


def test_cancelled_browse_keeps_the_folder(make_tab, sites):
    """Cancelling the folder picker changes nothing (it set the folder to "." and scanned the working folder)."""
    tab = make_tab({})
    open_root(tab, sites)
    committed = []
    tab.trainingImagesCommitted_Signal.connect(committed.append)
    tab.prompts.folder = ""
    tab.pushButton_browse_model_training_images_folder.click()
    assert tab.lineEdit_model_training_images_path.text() == str(sites) and committed == []


# ----------------------------------------------------------------------------------------------------------------------
# Moving folders
# ----------------------------------------------------------------------------------------------------------------------
def test_move_right_and_left(make_tab, sites):
    tab = make_tab({})
    choose(tab, sites, H23, "Platte")
    assert [n.lstrip("★ ") for n in tree_names(tab.listWidget_selectedFolders)] == [H23, "Platte"]
    assert tree_names(tab.listWidget_availableFolders) == [H24, "Pecos"]
    assert tab.transferred_items == {H23, "Platte"}
    assert [tab.comboBox_train_label_selection.itemText(i) for i in range(2)] == ["1 - Water", "2 - Soil"]
    select(tab.listWidget_selectedFolders, "Platte")
    tab.pushButton_moveLeft.click()
    assert tree_names(tab.listWidget_availableFolders) == [H24, "Pecos", "Platte"]
    assert tab.transferred_items == {H23}


def test_child_rows_do_not_move(make_tab, sites):
    tab = make_tab({})
    open_root(tab, sites)
    child = tab.listWidget_availableFolders.invisibleRootItem().child(0).child(0)
    tab.handle_left_item_doubleclick(child, 0)
    child.setSelected(True)
    tab.pushButton_moveRight.click()
    assert tree_names(tab.listWidget_selectedFolders) == []


def test_double_click_moves_folders(make_tab, sites):
    tab = make_tab({})
    open_root(tab, sites)
    item = tab.listWidget_availableFolders.invisibleRootItem().child(3)
    tab.listWidget_availableFolders.itemDoubleClicked.emit(item, 0)
    assert [n.lstrip("★ ") for n in tree_names(tab.listWidget_selectedFolders)] == ["Platte"]
    back = tab.listWidget_selectedFolders.invisibleRootItem().child(0)
    tab.handle_right_item_doubleclick(back.child(0), 0)
    assert tab.transferred_items == {"Platte"}
    tab.listWidget_selectedFolders.itemDoubleClicked.emit(back, 0)
    assert tree_names(tab.listWidget_selectedFolders) == [] and "Platte" in tree_names(tab.listWidget_availableFolders)


def test_each_move_checks_the_selection_once(make_tab, sites):
    """One click shows the folder warning once (the move buttons were connected twice, so it showed twice)."""
    tab = make_tab({})
    make_coco_folder(sites / "Late", images=("a.jpg",))
    choose(tab, sites, "Late")
    os.remove(sites / "Late" / "a.jpg")
    tab.prompts.shown.clear()
    select(tab.listWidget_availableFolders, "Platte")
    tab.pushButton_moveRight.click()
    assert tab.prompts.titles() == ["JSON / Image Mismatch in Selected Folders"]
    tab.prompts.shown.clear()
    select(tab.listWidget_selectedFolders, "Platte")
    tab.pushButton_moveLeft.click()
    assert tab.prompts.titles() == ["JSON / Image Mismatch in Selected Folders"]


def test_reset_returns_selected_folders(make_tab, sites):
    """Reset moves the selected folders back to Available (it also emptied Available, so the root had to be
    scanned again)."""
    tab = make_tab({})
    choose(tab, sites, "Platte", "Pecos")
    tab.pushButton_reset.click()
    assert tree_names(tab.listWidget_selectedFolders) == [] and tab.transferred_items == set()
    assert tree_names(tab.listWidget_availableFolders) == [H23, H24, "Pecos", "Platte"]
    assert tab.comboBox_train_label_selection.count() == 0


def test_drag_and_drop(make_tab, sites):
    """Dropping folders on Selected moves them (it raised AttributeError: the tree's parent is the group box)."""
    tab = make_tab({})
    open_root(tab, sites)
    avail = tab.listWidget_availableFolders
    first = avail.invisibleRootItem().child(0)
    dragged = avail.mimeData([first, first.child(1), avail.invisibleRootItem().child(3)])
    assert dragged.text() == "\n".join([H23, "Platte"])
    mime = QtCore.QMimeData()
    mime.setText(dragged.text())
    sel = tab.listWidget_selectedFolders
    event = QtGui.QDropEvent(QtCore.QPointF(5, 5), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton,
                             QtCore.Qt.NoModifier)
    sel.dropEvent(event)
    assert [n.lstrip("★ ") for n in tree_names(sel)] == [H23, "Platte"]
    assert tree_names(avail) == [H24, "Pecos"] and tab.transferred_items == {H23, "Platte"}
    no_text = QtCore.QMimeData()
    empty = QtGui.QDropEvent(QtCore.QPointF(5, 5), QtCore.Qt.CopyAction, no_text, QtCore.Qt.LeftButton,
                             QtCore.Qt.NoModifier)
    sel.dropEvent(empty)
    assert not empty.isAccepted()


def test_drop_through_the_event_filter(make_tab, sites):
    tab = make_tab({})
    open_root(tab, sites)
    sel = tab.listWidget_selectedFolders
    mime = QtCore.QMimeData()
    mime.setText("Pecos\n")
    enter = QtGui.QDragEnterEvent(QtCore.QPoint(5, 5), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton,
                                  QtCore.Qt.NoModifier)
    assert tab.eventFilter(sel, enter) is True
    drop = QtGui.QDropEvent(QtCore.QPointF(5, 5), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton,
                            QtCore.Qt.NoModifier)
    assert tab.eventFilter(sel, drop) is True
    assert [n.lstrip("★ ") for n in tree_names(sel)] == ["Pecos"]
    assert tab.eventFilter(tab.lineEdit_siteName, QtCore.QEvent(QtCore.QEvent.FocusIn)) is False


def test_tree_mouse_press_and_title_labels(make_tab, sites, qapp):
    tab = make_tab({})
    open_root(tab, sites)
    avail = tab.listWidget_availableFolders
    avail.expandAll()
    avail.resize(300, 300)
    child = avail.invisibleRootItem().child(0).child(0)
    for item, drag in ((child, False), (avail.invisibleRootItem().child(0), True)):
        pos = avail.visualItemRect(item).center()
        avail.mousePressEvent(QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, QtCore.QPointF(pos),
                                                QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))
        assert avail.dragEnabled() is drag
    titles = [l.text() for l in tab.findChildren(QtWidgets.QLabel)]
    assert "Available Image Folders" in titles and "Selected Image Folders" in titles


def test_clickable_label_toggles_the_tree(qapp):
    tree = QtWidgets.QTreeWidget()
    item = QtWidgets.QTreeWidgetItem(tree, ["a"])
    QtWidgets.QTreeWidgetItem(item, ["b"])
    label = tt.ClickableLabel("Folders", tree)
    assert label.text().endswith("▶") and label.toolTip() == "Expand all"
    press = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, QtCore.QPointF(1, 1), QtCore.Qt.LeftButton,
                              QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    label.mousePressEvent(press)
    assert item.isExpanded() and label.text().endswith("▼")
    label.mousePressEvent(press)
    assert not item.isExpanded() and label.toolTip() == "Expand all"


# ----------------------------------------------------------------------------------------------------------------------
# Label consistency
# ----------------------------------------------------------------------------------------------------------------------
def test_consistency_states_and_colors(make_tab, sites):
    tab = make_tab({})
    make_coco_folder(sites / "Gone")
    choose(tab, sites, H23, H24, "Platte", "Pecos", "Gone")
    with open(sites / "Gone" / "instances_default.json", "w") as f:
        f.write("{bad")
    state = tab._check_label_consistency()
    assert state == {H23: "gold", H24: "ok", "Platte": "yellow", "Pecos": "red", "Gone": "unreadable"}
    tab._apply_folder_colors(state)
    sel = tab.listWidget_selectedFolders.invisibleRootItem()
    assert sel.child(0).text(0) == "★ " + H23
    colors = [sel.child(i).foreground(0).color() for i in range(5)]
    assert colors[0] == colors[1] == QtGui.QColor("black") and colors[3] == colors[4] == QtGui.QColor("red")
    assert colors[2] == QtGui.QColor(180, 120, 0)
    pecos = sel.child(3)
    water = [pecos.child(i) for i in range(pecos.childCount()) if pecos.child(i).text(0).startswith("Water")][0]
    assert water.foreground(0).color() == QtGui.QColor("red") and pecos.isExpanded()


def test_unreadable_gold_marks_every_folder(make_tab, sites):
    tab = make_tab({})
    choose(tab, sites, "Platte", "Pecos")
    os.remove(sites / "Platte" / "instances_default.json")
    assert tab._check_label_consistency() == {"Platte": "unreadable", "Pecos": "unreadable"}
    assert make_tab({})._check_label_consistency() == {}


@pytest.mark.parametrize("names, ok, title, words", [
    ((), True, "Validate Labels", "No folders are selected."),
    ((H23, H24), True, "Validate Labels — All Clear", "All annotation files are valid."),
    ((H23, "Platte"), True, "Validate Labels — Issues Found", "Missing categories (training allowed)"),
    ((H23, "Pecos"), False, "Validate Labels — Issues Found", "Label ID conflicts (training blocked)"),
])
def test_validate_button(make_tab, sites, names, ok, title, words):
    tab = make_tab({})
    choose(tab, sites, *names)
    tab.prompts.shown.clear()
    assert tab.validate_label_consistency() is ok
    assert tab.prompts.shown[-1][1] == title and words in tab.prompts.shown[-1][2]


def test_unreadable_folder_in_validation_message(make_tab, sites):
    tab = make_tab({})
    choose(tab, sites, H23, "Platte")
    os.remove(sites / "Platte" / "instances_default.json")
    tab.prompts.shown.clear()
    assert tab.validate_label_consistency() is False
    assert "Annotation file missing or unreadable" in tab.prompts.shown[-1][2]


def test_unreadable_annotation_file_adds_no_labels(make_tab, sites):
    """A selected folder whose annotation file can no longer be read adds no labels (it raised in the Qt slot)."""
    tab = make_tab({})
    choose(tab, sites, "Platte")
    (sites / "Platte" / "instances_default.json").write_text("{bad")
    assert tab.load_labels_from_annotation(str(sites / "Platte")) == []
    select(tab.listWidget_availableFolders, "Pecos")
    tab.pushButton_moveRight.click()
    assert [tab.comboBox_train_label_selection.itemText(i) for i in range(2)] == ["2 - Soil", "3 - Water"]


# ----------------------------------------------------------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------------------------------------------------------
def test_train_checks_required_settings(make_tab):
    tab = make_tab({})
    tab.doubleSpinBox_weightDecay.setValue(0.0)
    tab.lineEdit_learningRates.setText("")
    tab.checkBox_earlyStopping.setChecked(True)
    tab.spinBox_patience.setValue(2)
    tab.checkBox_lrScheduler.setChecked(True)
    tab.spinBox_lrSchedulerPatience.setValue(3)
    tab.lineEdit_lrSchedulerMinLR.setText("0")
    tab.comboBox_validationOverlayMode.setCurrentIndex(2)
    tab.spinBox_validationOverlayInterval.setMinimum(0)
    tab.spinBox_validationOverlayInterval.setValue(0)
    msg = tab.validate_training_inputs()
    for part in ("Site name", "Model training images folder", "Selected training folders", "Train label selection",
                 "Learning rate(s)", "Weight decay", "Validation overlay interval",
                 "LR scheduler patience (must be less than Patience)", "Minimum LR (must be greater than 0)"):
        assert part in msg
    tab.updateTrainButtonState()
    assert tab.pushButton_train.toolTip() == "Complete required fields before training."
    tab.pushButton_train.click()
    assert tab.prompts.shown[-1][1] == "Missing Parameters"


def test_yolo_needs_base_weights(make_tab, monkeypatch, tmp_path):
    assets = tmp_path / "ultralytics" / "assets"
    assets.mkdir(parents=True)
    spec = types.SimpleNamespace(origin=str(tmp_path / "ultralytics" / "__init__.py"))
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: spec if name == "ultralytics" else real(name, *a))
    tab = make_tab({})
    tab.radioButton_train_model_YOLO.setChecked(True)
    assert tab.comboBox_yoloWeights.currentText() == "No weights installed." and not tab.comboBox_yoloWeights.isEnabled()
    assert "YOLO base weights" in tab.validate_training_inputs()
    (assets / "yolo11n-seg.pt").write_bytes(b"w")
    (assets / "yolo11x-seg.pt").write_bytes(b"w")
    (assets / "yolo11n.pt").write_bytes(b"w")
    tab.pushButton_refreshYoloWeights.click()
    assert [tab.comboBox_yoloWeights.itemText(i) for i in range(tab.comboBox_yoloWeights.count())] == [
        "yolo11n-seg.pt", "yolo11x-seg.pt"]
    assert "YOLO base weights" not in tab.validate_training_inputs()
    assert not tab.groupBox_labelSelection.isVisibleTo(tab) and tab.comboBox_yoloWeights.isVisibleTo(tab)


def test_changing_yolo_weights_before_choosing_folders(make_tab, monkeypatch, tmp_path, user_root):
    """Changing the YOLO weights with no training label yet saves the settings (it raised ValueError in the slot)."""
    assets = tmp_path / "ultralytics" / "assets"
    assets.mkdir(parents=True)
    for name in ("yolo11n-seg.pt", "yolo11x-seg.pt"):
        (assets / name).write_bytes(b"w")
    spec = types.SimpleNamespace(origin=str(tmp_path / "ultralytics" / "__init__.py"))
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: spec if name == "ultralytics" else real(name, *a))
    tab = make_tab({})
    tab.radioButton_train_model_YOLO.setChecked(True)
    tab.comboBox_yoloWeights.setCurrentIndex(1)
    saved = saved_config(user_root)
    assert saved["yolo_base_weights"] == "yolo11x-seg.pt" and saved["train_model"]["TRAINING_CATEGORIES"] == []
    assert saved["load_model"]["MODEL"] == "yolo"


def test_yolo_without_ultralytics_reverts_to_sam2(make_tab, monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "ultralytics" else real(name, *a))
    tab = make_tab({})
    tab.radioButton_train_model_YOLO.setChecked(True)
    assert tab.prompts.titles()[-1] == "ultralytics Not Installed"
    assert tab.radioButton_train_model_SAM2.isChecked() and tab.selected_training_model == "sam2"
    assert tab.groupBox_labelSelection.isVisibleTo(tab)


@pytest.mark.parametrize("names, answer, trains", [
    ((H23, H24), None, True),
    ((H23, "Platte"), QtWidgets.QMessageBox.Yes, True),
    ((H23, "Platte"), QtWidgets.QMessageBox.Cancel, False),
    ((H23, "Pecos"), None, False),
])
def test_train(make_tab, sites, user_root, names, answer, trains):
    tab = make_tab({"siteName": "old"})
    ready_to_train(tab, sites, *names)
    started = []
    tab.ml_train_signal.connect(lambda: started.append(True))
    if answer is not None:
        tab.prompts.answer = answer
    tab.prompts.shown.clear()
    tab.pushButton_train.click()
    assert bool(started) is trains
    if answer is not None:
        assert tab.prompts.shown[0][1] == "Missing Categories — Continue?"
    if names[1] == "Pecos":
        assert tab.prompts.shown[-1][1] == "Annotation Errors — Training Blocked"
    backups = os.listdir(user_root / "Settings" / "site_config_backups") \
        if os.path.isdir(user_root / "Settings" / "site_config_backups") else []
    assert len(backups) == (1 if trains else 0)
    if trains:
        saved = saved_config(user_root)
        assert saved["siteName"] == "Hermann"
        assert saved["train_model"]["TRAINING_CATEGORIES"] == [{"label_id": "1", "label_name": "Water"}]
        assert saved["selected_folders"] == list(names)
        assert saved["Path"][0]["directoryPaths"]["annotations"] == [
            os.path.normpath(os.path.join(str(sites), n, "instances_default.json")) for n in names]


def test_collected_settings(make_tab, sites, tmp_path):
    tab = make_tab({})
    ready_to_train(tab, sites, H23)
    tab.lineEdit_learningRates.setText("0.001, x, 0.0002,")
    tab.checkBox_useLoRA.setChecked(True)
    tab.checkBox_loraKey.setChecked(False)
    tab.comboBox_loraBias.setCurrentIndex(1)
    v = tab._collect_ui_values()
    assert v["learningRates"] == [0.001, 0.0002] and v["optimizer"] == "AdamW" and v["lora_bias"] == "all"
    assert v["lora_target_modules"] == ["query", "value"] and v["use_lora"] is True
    assert v["selected_folders"] == [H23] and v["available_folders"] == [H24, "Pecos", "Platte"]
    assert v["load_model"]["MODEL"] == "sam2" and v["segmentation_images_path"] == str(sites)
    assert v["segformer_input_size"] == ModelConfigManager.get_default("segformer_input_size")
    tab.spinBox_segformerInputSize.setValue(640)
    assert tab._collect_ui_values()["segformer_input_size"] == 640
    tab.lineEdit_learningRates.setText("")
    assert tab._collect_ui_values()["learningRates"] == [0.0001]


def test_selected_training_label(make_tab):
    tab = make_tab({})
    for text, expected in (("", []), ("Water", []), ("2 - Soil", [{"label_id": "2", "label_name": "Soil"}]),
                           ("5 - Sand-bar", [{"label_id": "5", "label_name": "Sand-bar"}])):
        tab.comboBox_train_label_selection.clear()
        tab.comboBox_train_label_selection.addItem(text)
        assert tab.get_selected_training_labels() == expected
    tab.comboBox_train_label_selection.clear()
    tab.comboBox_train_label_selection.addItem("2 - Soil")
    tab.on_train_label_changed(0)
    assert tab.site_config["train_model"]["TRAINING_CATEGORIES"] == [{"label_id": "2", "label_name": "Soil"}]


# ----------------------------------------------------------------------------------------------------------------------
# Model-dependent controls, splits, seasons, overlays and the scheduler
# ----------------------------------------------------------------------------------------------------------------------
def test_lora_follows_the_model(make_tab):
    tab = make_tab({"use_lora": False})
    assert not tab.groupBox_loraHyperparameters.isEnabled()
    tab.radioButton_train_model_segformer.setChecked(True)
    assert tab.groupBox_loraHyperparameters.isEnabled()
    assert not tab.spinBox_loraRank.isEnabled()
    tab.checkBox_useLoRA.setChecked(True)
    assert tab.spinBox_loraRank.isEnabled() and tab.checkBox_loraValue.isEnabled()
    tab.radioButton_train_model_SAM2.setChecked(True)
    assert not tab.groupBox_loraHyperparameters.isEnabled() and tab.get_selected_training_model() == "sam2"


def test_linked_splits(make_tab):
    tab = make_tab({})
    tab.spinBox_valSplit.setValue(35)
    assert tab.spinBox_trainSplit.value() == 65
    tab.spinBox_trainSplit.setValue(90)
    assert tab.spinBox_valSplit.value() == 10


def test_unlinked_splits_are_capped(make_tab):
    tab = make_tab({})
    tab._btn_split_link.setChecked(False)
    assert "Unlinked" in tab._btn_split_link.toolTip()
    tab.spinBox_trainSplit.setValue(60)
    tab.spinBox_valSplit.setValue(20)
    assert (tab.spinBox_trainSplit.value(), tab.spinBox_valSplit.value()) == (60, 20)
    tab.spinBox_valSplit.setValue(55)
    assert tab.spinBox_valSplit.value() == 40 and tab.prompts.titles()[-1] == "Split exceeds 100%"
    tab.spinBox_trainSplit.setValue(80)
    assert tab.spinBox_trainSplit.value() == 60
    tab._btn_split_link.setChecked(True)
    assert tab.spinBox_valSplit.value() == 40 and "Linked" in tab._btn_split_link.toolTip()


def test_holdout_seasons(make_tab):
    tab = make_tab({})
    avail = tab.listWidget_availableSeasons
    assert [avail.item(i).text() for i in range(4)][0] == "Winter (Dec 1 - Feb 28)"
    tab._on_available_season_doubleclick(avail.item(3))
    tab._on_available_season_doubleclick(tab.listWidget_availableSeasons.item(0))
    assert tab._get_holdout_seasons() == ["Winter", "Fall"]
    tab._on_available_season_doubleclick(None)
    tab._on_holdout_season_doubleclick(tab.listWidget_holdoutSeasons.item(0))
    assert tab._get_holdout_seasons() == ["Fall"]
    tab._on_holdout_season_doubleclick(None)
    assert tt.TrainingTab._season_from_label("Fall (Sep 1 - Nov 30)") == "Fall"


def test_overlay_mode_and_scheduler(make_tab):
    tab = make_tab({})
    tab._set_overlay_mode_ui("EVERY")
    assert tab._overlay_mode_from_ui() == "every" and not tab.spinBox_validationOverlayInterval.isEnabled()
    tab._set_overlay_mode_ui("weird")
    assert tab._overlay_mode_from_ui() == "last"
    tab.comboBox_validationOverlayMode.setCurrentIndex(2)
    assert tab.label_validationOverlayInterval.isEnabled()
    tab.checkBox_lrScheduler.setChecked(False)
    assert not tab.lineEdit_lrSchedulerMinLR.isEnabled()
    tab.lineEdit_lrSchedulerMinLR.setText("tiny")
    assert tab._lr_min_from_ui() == ModelConfigManager.get_default("lr_scheduler_min_lr")


def test_reload_from_config(make_tab):
    tab = make_tab({})
    tab.initialize_dialog_from_config({"siteName": "Platte", "learningRates": [0.01, 0.02], "weight_decay": 0.05,
                                       "number_of_epochs": 3, "batch_size": 2, "early_stopping": True, "patience": 4,
                                       "Path": [{"siteName": "custom"}]})
    assert tab.lineEdit_siteName.text() == "Platte" and tab.lineEdit_learningRates.text() == "0.01, 0.02"
    assert tab.current_path == [{"siteName": "custom"}] and tab.get_training_images_root_folder() == ""


# ----------------------------------------------------------------------------------------------------------------------
# Model name and blob filter radius
# ----------------------------------------------------------------------------------------------------------------------
def test_model_name_saved_without_losing_other_settings(make_tab, user_root):
    tab = make_tab({"holdout_seasons": ["Fall"]})
    tab.lineEdit_siteName.setText("Elkhorn")
    tab.save_site_name_to_json()
    saved = saved_config(user_root)
    assert saved["siteName"] == "Elkhorn" and saved["holdout_seasons"] == ["Fall"]


def test_model_name_saved_when_settings_file_is_gone(make_tab, user_root):
    """The model name is saved even after site_config.json was deleted or damaged (it raised in the Qt slot)."""
    tab = make_tab({})
    os.remove(user_root / "Settings" / "site_config.json")
    tab.lineEdit_siteName.setText("Elkhorn")
    tab.save_site_name_to_json()
    assert saved_config(user_root)["siteName"] == "Elkhorn"
    (user_root / "Settings" / "site_config.json").write_text("{bad")
    tab.save_site_name_to_json()
    assert saved_config(user_root)["siteName"] == "Elkhorn"


def test_blob_radius_pixels_and_fraction(make_tab, tmp_path):
    tab = make_tab({})
    default = 50.0 / math.sqrt(2000 ** 2 + 1000 ** 2)
    assert tab._blob_pixels_to_fraction() == pytest.approx(default) and tab._blob_fraction_to_pixels(0.1) is None
    folder = tmp_path / "imgs" / "site"
    folder.mkdir(parents=True)
    (folder / "bad.jpg").write_bytes(b"x")
    cv2.imwrite(str(folder / "z.png"), np.zeros((30, 40, 3), np.uint8))
    tab.lineEdit_model_training_images_path.setText(str(tmp_path / "imgs"))
    tab.spinBox_blobFilterRadius.setValue(10)
    assert tab._get_reference_diagonal() == pytest.approx(50.0)
    assert tab._blob_pixels_to_fraction() == pytest.approx(0.2) and tab._blob_fraction_to_pixels(0.5) == 25.0


def test_saved_blob_radius_shown_in_pixels(make_tab, tmp_path):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "a.jpg"), np.zeros((60, 80, 3), np.uint8))
    tab = make_tab({"blob_filter_radius": 0.2, "segmentation_images_path": str(imgs)})
    assert tab.spinBox_blobFilterRadius.value() == 20


def test_blob_radius_after_training(make_tab):
    tab = make_tab({})
    calls = []
    trainer = types.SimpleNamespace(blob_filter_radius=0.05, suggested_blob_radius_result=None,
                                    _update_checkpoints_blob_radius=lambda f, **k: calls.append((f, k)))
    tab.prompt_blob_radius_update(trainer)
    assert calls == []
    trainer.suggested_blob_radius_result = {"fallback_fraction": 0.1, "diagonal_px": 200.0, "centroid_cov": [[1, 0],
                                                                                                         [0, 1]]}
    tab.prompt_blob_radius_update(trainer)
    assert calls[-1][0] == 0.1 and calls[-1][1]["blob_distribution"] is trainer.suggested_blob_radius_result
    assert tab.spinBox_blobFilterRadius.value() == 20 and trainer.blob_filter_radius == 0.1
    tab.radioButton_blobRadiusManual.setChecked(True)
    tab.prompt_blob_radius_update(trainer)
    assert calls[-1] == (pytest.approx(tab._blob_pixels_to_fraction()), {})

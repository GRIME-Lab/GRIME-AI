#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""utils/site_config_manager.py: the Site Config Editor window. Loading a config into the parameter widgets, grayed-out
settings, the root folder scan, moving folders between Available and Selected, canonical-dataset colors, the
training label list and its status line, Save / Save As checks, and opening the editor from the command line.

Runs offscreen. Message boxes and file pickers are replaced with set answers. Datasets are small generated
folders, each with an instances_default.json and the images it lists (sevmveblack PhenoCam category names).
"""
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402
from PyQt5.QtCore import Qt  # noqa: E402

import GRIME_AI.utils.site_config_manager as sm  # noqa: E402

CATS = [{"id": 1, "name": "Herbaceous"}, {"id": 2, "name": "Soil"}, {"id": 3, "name": "Infrastructure"}]
P2023 = os.path.join("Pecos", "2023")
P2024 = os.path.join("Pecos", "2024")


def make_dataset(folder, images=("a.jpg", "b.jpg"), cats=CATS, on_disk=None):
    folder.mkdir(parents=True, exist_ok=True)
    data = {"images": [{"id": i, "file_name": n} for i, n in enumerate(images, 1)],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1}], "categories": cats}
    (folder / "instances_default.json").write_text(json.dumps(data))
    for name in (images if on_disk is None else on_disk):
        (folder / name).write_bytes(b"x")
    return folder


@pytest.fixture
def sites(tmp_path):
    root = tmp_path / "sites"
    make_dataset(root / "Pecos" / "2023")
    make_dataset(root / "Pecos" / "2024", cats=CATS[:2])                                 # subset of canonical
    make_dataset(root / "Platte", cats=[{"id": 2, "name": "Herbaceous"}])                # id conflict
    make_dataset(root / "Broken", images=("a.jpg", "gone.jpg"), on_disk=("a.jpg",))      # missing image
    return root


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


class Prompts:
    """Set answers for message boxes and file pickers; every message shown is recorded."""

    def __init__(self, monkeypatch):
        self.answer = QtWidgets.QMessageBox.Yes
        self.open_path = ""
        self.save_path = ""
        self.folder = ""
        self.shown = []
        box = QtWidgets.QMessageBox
        for kind in ("information", "warning", "critical"):
            monkeypatch.setattr(box, kind, self._recorder(kind))
        monkeypatch.setattr(box, "question", self._question)
        dlg = QtWidgets.QFileDialog
        monkeypatch.setattr(dlg, "getOpenFileName", lambda *a, **k: (self.open_path, ""))
        monkeypatch.setattr(dlg, "getSaveFileName", lambda *a, **k: (self.save_path, ""))
        monkeypatch.setattr(dlg, "getExistingDirectory", lambda *a, **k: self.folder)

    def _recorder(self, kind):
        def record(_parent, title, text, *a, **k):
            self.shown.append((kind, title, text))
            return QtWidgets.QMessageBox.Ok
        return record

    def _question(self, _parent, title, text, *a, **k):
        self.shown.append(("question", title, text))
        return self.answer

    def titles(self):
        return [t for _, t, _ in self.shown]


@pytest.fixture
def prompts(monkeypatch):
    return Prompts(monkeypatch)


@pytest.fixture
def editor(qapp, user_root, prompts):
    made = []

    def make(path=None):
        dlg = sm._get_editor_class()(path=None if path is None else str(path))
        made.append(dlg)
        return dlg

    yield make
    for dlg in made:
        dlg.deleteLater()


def write_config(path, **cfg):
    path.write_text(json.dumps(cfg, indent=2))
    return path


def names(dlg, tree):
    return dlg._names_in(tree)


def top(tree, name):
    return next(it for it in tree.findItems("", Qt.MatchContains) if it.data(0, Qt.UserRole) == name)


def scanned(editor, sites):
    dlg = editor()
    dlg._root_edit.setText(str(sites))
    dlg._scan_root(force=True)
    return dlg


# ----------------------------------------------------------------------------------------------------------------------
# Opening and loading a config
# ----------------------------------------------------------------------------------------------------------------------
def test_editor_class_built_once():
    assert sm._get_editor_class() is sm._get_editor_class()


def test_opens_empty_without_a_config(editor, prompts):
    dlg = editor()
    assert dlg._path is None and dlg._path_label.text().startswith("No file loaded")
    assert set(dlg._widgets) == {key for _, key, _, _ in sm._PARAMS}
    assert dlg._avail_label.text().endswith("(0)") and dlg._sel_label.text().endswith("(0)")
    assert prompts.shown == []


def test_opens_settings_config_by_default(editor, user_root):
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    write_config(settings / "site_config.json", siteName="Hermann")
    dlg = editor()
    assert dlg._path == os.path.normpath(str(settings / "site_config.json"))
    assert dlg._widgets["siteName"].text() == "Hermann"


def test_load_fills_widgets(editor, tmp_path):
    path = write_config(tmp_path / "site_config.json", siteName="Hermann", learningRates=[0.003, 0.001],
                        weight_decay=0.05, number_of_epochs=40, early_stopping=False, train_split=0.75,
                        val_split=0.2, lr_scheduler_min_lr=1e-7, backbone_size="B3",
                        validation_overlay_mode="interval", lora_bias="no such value",
                        lora_target_modules=["Query", "value"], yolo_base_weights="yolov8n-seg.pt")
    dlg = editor(path)
    w = dlg._widgets
    assert dlg._path_label.text() == str(path)
    assert w["siteName"].text() == "Hermann" and w["learningRates"].text() == "0.003, 0.001"
    assert w["weight_decay"].value() == pytest.approx(0.05) and w["number_of_epochs"].value() == 40
    assert w["early_stopping"].isChecked() is False
    assert w["train_split"].value() == 75 and w["val_split"].value() == 20
    assert w["lr_scheduler_min_lr"].text() == "1e-07"
    assert w["backbone_size"].currentData() == "b3"
    assert w["validation_overlay_mode"].currentData() == "interval"
    assert w["lora_bias"].currentData() == "none"
    assert {k for k, b in w["lora_target_modules"]._boxes.items() if b.isChecked()} == {"query", "value"}
    assert w["yolo_base_weights"].text() == "yolov8n-seg.pt"


def test_missing_keys_show_app_defaults(editor, tmp_path):
    from GRIME_AI.dialogs.ML_image_processing.model_config_manager import ModelConfigManager
    dlg = editor(write_config(tmp_path / "site_config.json", siteName="Hermann"))
    expected = ModelConfigManager.get_default("batch_size")
    assert dlg._widgets["batch_size"].value() == int(expected)
    assert dlg._widgets["weight_decay"].value() == pytest.approx(ModelConfigManager.get_default("weight_decay"))


def test_missing_keys_without_app_defaults(editor, tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "_default", lambda key: None)
    dlg = editor(write_config(tmp_path / "site_config.json"))
    w = dlg._widgets
    assert w["batch_size"].value() == w["batch_size"].minimum() and w["siteName"].text() == ""
    assert w["train_split"].value() == 0 and w["lr_scheduler_min_lr"].text() == ""
    assert w["learningRates"].text() == "" and w["backbone_size"].currentData() == "b0"


def test_unreadable_config(editor, tmp_path, prompts):
    bad = tmp_path / "site_config.json"
    bad.write_text("{ not json")
    dlg = editor(bad)
    assert dlg._path is None and prompts.shown[0][:2] == ("critical", "Open")


def test_open_button(editor, tmp_path, prompts):
    dlg = editor()
    prompts.open_path = ""
    dlg._on_open()
    assert dlg._path is None
    prompts.open_path = str(write_config(tmp_path / "other.json", siteName="Platte"))
    dlg._on_open()
    assert dlg._path == prompts.open_path and dlg._widgets["siteName"].text() == "Platte"


# ----------------------------------------------------------------------------------------------------------------------
# Grayed-out settings
# ----------------------------------------------------------------------------------------------------------------------
def test_dependent_settings_gray_out(editor, tmp_path):
    dlg = editor(write_config(tmp_path / "c.json", validation_overlay_mode="last", lr_scheduler_enabled=False,
                              use_lora=False))
    w = dlg._widgets
    assert not w["validation_overlay_interval"].isEnabled() and not dlg._labels["lora_rank"].isEnabled()
    assert not w["lr_scheduler_factor"].isEnabled()
    w["validation_overlay_mode"].setCurrentIndex(2)
    w["lr_scheduler_enabled"].setChecked(True)
    w["use_lora"].setChecked(True)
    assert w["validation_overlay_interval"].isEnabled() and w["lr_scheduler_min_lr"].isEnabled()
    assert all(w[k].isEnabled() for k in sm._LORA_PARAM_KEYS)


def test_widget_ranges_follow_training_tab(editor):
    dlg = editor()
    for key, (lo, hi, decimals, _step) in sm._RANGES.items():
        w = dlg._widgets[key]
        assert (w.minimum(), w.maximum()) == (pytest.approx(lo), pytest.approx(hi))
        if decimals is not None:
            assert w.decimals() == decimals


# ----------------------------------------------------------------------------------------------------------------------
# Root folder scan
# ----------------------------------------------------------------------------------------------------------------------
def test_scan_lists_valid_folders_and_reports_incomplete(editor, sites, prompts):
    dlg = scanned(editor, sites)
    assert names(dlg, dlg._avail_tree) == sorted([P2023, P2024, "Platte"])
    assert dlg._avail_label.text().endswith("(3)") and dlg._root_edit.text() == os.path.normpath(str(sites))
    assert prompts.titles() == ["Incomplete Training Sets"] and "Broken" in prompts.shown[0][2]


def test_tree_rows_show_count_and_labels(editor, sites):
    dlg = scanned(editor, sites)
    item = top(dlg._avail_tree, P2024)
    assert [item.child(i).text(0) for i in range(item.childCount())] == [
        "Image count: 2", "Herbaceous (ID=1)", "Soil (ID=2)"]
    assert not item.isExpanded()


def test_scan_without_root(editor, prompts):
    dlg = editor()
    dlg._scan_root()
    assert prompts.titles() == ["Root Folder"]


def test_scan_missing_folder(editor, tmp_path, prompts):
    dlg = editor()
    dlg._root_edit.setText(str(tmp_path / "nope"))
    dlg._scan_root(force=True)
    assert prompts.titles() == ["Invalid Folder"] and dlg._last_scanned_root is None
    assert QtWidgets.QApplication.overrideCursor() is None


def test_scan_with_no_datasets(editor, tmp_path, prompts):
    (tmp_path / "empty").mkdir()
    dlg = editor()
    dlg._root_edit.setText(str(tmp_path / "empty"))
    dlg._scan_root()
    assert prompts.titles() == ["No Valid Training Sets"]


def test_rescan_keeps_selection(editor, sites, prompts):
    dlg = scanned(editor, sites)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, "Platte")])
    dlg._scan_root(force=True)
    assert names(dlg, dlg._sel_tree) == ["Platte"] and "Platte" not in names(dlg, dlg._avail_tree)


@pytest.mark.parametrize("answer, kept", [(QtWidgets.QMessageBox.Yes, []), (QtWidgets.QMessageBox.No, [P2023])])
def test_changing_root_asks_to_clear_selection(editor, sites, tmp_path, prompts, answer, kept):
    other = tmp_path / "other"
    make_dataset(other / "Pecos" / "2023")
    dlg = scanned(editor, sites)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, P2023)])
    prompts.answer = answer
    dlg._root_edit.setText(str(other))
    dlg._on_root_committed()
    assert "Root Folder Changed" in prompts.titles()
    assert names(dlg, dlg._sel_tree) == kept


def test_root_commit_skips_same_root(editor, sites, monkeypatch):
    dlg = scanned(editor, sites)
    calls = []
    monkeypatch.setattr(dlg, "_scan_root", lambda force=False: calls.append(force))
    dlg._on_root_committed()
    dlg._root_edit.setText("")
    dlg._on_root_committed()
    assert calls == []


def test_browse_root(editor, sites, prompts):
    dlg = editor()
    prompts.folder = ""
    dlg._on_browse_root()
    assert dlg._root_edit.text() == ""
    prompts.folder = str(sites)
    dlg._on_browse_root()
    assert dlg._avail_label.text().endswith("(3)")


# ----------------------------------------------------------------------------------------------------------------------
# Moving folders, canonical dataset and colors
# ----------------------------------------------------------------------------------------------------------------------
def test_move_keeps_selected_order_and_sorts_available(editor, sites):
    dlg = scanned(editor, sites)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, "Platte")])
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, P2023)])
    assert names(dlg, dlg._sel_tree) == ["Platte", P2023]
    dlg._move_items(dlg._sel_tree, dlg._avail_tree, [top(dlg._sel_tree, "Platte")])
    assert names(dlg, dlg._avail_tree) == sorted(["Platte", P2024])
    assert dlg._sel_label.text().endswith("(1)")


def test_only_dataset_rows_move(editor, sites):
    dlg = scanned(editor, sites)
    child = top(dlg._avail_tree, P2023).child(0)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [child, None])
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [])
    assert names(dlg, dlg._sel_tree) == []


def test_transfer_buttons(editor, sites):
    dlg = scanned(editor, sites)
    buttons = {b.text(): b for b in dlg.findChildren(QtWidgets.QPushButton)}
    top(dlg._avail_tree, P2024).setSelected(True)
    buttons["Add ▼"].click()
    assert names(dlg, dlg._sel_tree) == [P2024]
    buttons["Add All ▼"].click()
    assert names(dlg, dlg._sel_tree) == [P2024, P2023, "Platte"] and names(dlg, dlg._avail_tree) == []
    top(dlg._sel_tree, "Platte").setSelected(True)
    buttons["▲ Remove"].click()
    assert names(dlg, dlg._avail_tree) == ["Platte"]
    buttons["▲ Remove All"].click()
    assert names(dlg, dlg._sel_tree) == [] and len(names(dlg, dlg._avail_tree)) == 3
    dlg._avail_tree.itemDoubleClicked.emit(top(dlg._avail_tree, P2023), 0)
    assert names(dlg, dlg._sel_tree) == [P2023]
    dlg._sel_tree.itemDoubleClicked.emit(top(dlg._sel_tree, P2023), 0)
    assert names(dlg, dlg._sel_tree) == []
    buttons["Rescan"].click()
    assert len(names(dlg, dlg._avail_tree)) == 3


def test_canonical_colors(editor, sites):
    dlg = scanned(editor, sites)
    for name in (P2023, P2024, "Platte"):
        dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, name)])
    gold, subset, conflict = (top(dlg._sel_tree, n) for n in (P2023, P2024, "Platte"))
    assert gold.text(0) == "★ " + P2023 and gold.foreground(0).color().name() == "#000000"
    assert subset.text(0) == P2024 and subset.foreground(0).color().name() == "#b47800"
    assert conflict.foreground(0).color().name() == "#ff0000" and conflict.isExpanded()
    assert conflict.child(1).foreground(0).color().name() == "#ff0000"
    assert "Canonical dataset" in gold.toolTip(0) and "Subset" in subset.toolTip(0)
    status = dlg._label_status.text()
    assert status.startswith("Canonical: " + P2023)
    assert "1 folder(s) missing categories" in status and "1 folder(s) conflict" in status
    assert "#c0392b" in dlg._label_status.styleSheet()


def test_unreadable_canonical_folder(editor, sites):
    dlg = scanned(editor, sites)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, P2023)])
    (sites / "Pecos" / "2023" / "instances_default.json").write_text("{ broken")
    dlg._refresh_training_labels()
    item = top(dlg._sel_tree, P2023)
    assert item.text(0) == P2023 and item.foreground(0).color().name() == "#ff0000"
    assert "could not be parsed" in item.toolTip(0)
    assert dlg._label_status.text() == "No categories found in the selected folders' annotation files."


@pytest.mark.parametrize("text, parsed", [("water (ID=2)", ("water", 2)), ("Image count: 4", None),
                                          ("water (ID=x)", None)])
def test_parse_child_label(text, parsed):
    assert sm._get_editor_class()._parse_child_label(text) == parsed


def test_status_tooltip_unknown():
    assert sm._get_editor_class()._status_tooltip("other", "x") == ""


# ----------------------------------------------------------------------------------------------------------------------
# Training label
# ----------------------------------------------------------------------------------------------------------------------
def test_label_list_and_coverage(editor, sites):
    dlg = scanned(editor, sites)
    assert dlg._label_status.text() == "Select at least one folder to list its labels."
    for name in (P2023, P2024):
        dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, name)])
    combo = dlg._label_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["1 - Herbaceous", "2 - Soil", "3 - Infrastructure"]
    assert combo.itemData(2, Qt.ToolTipRole) == "Present in 1 of 2 selected folder(s)"
    combo.setCurrentIndex(0)
    assert "'1 - Herbaceous' present in all 2 selected folder(s)." in dlg._label_status.text()
    combo.setCurrentIndex(2)
    assert f"'3 - Infrastructure' is missing from 1 of 2 folder(s): {P2024}" in dlg._label_status.text()
    assert "#b8860b" in dlg._label_status.styleSheet()


def test_label_kept_and_lost_when_selection_changes(editor, sites):
    dlg = scanned(editor, sites)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, P2023)])
    dlg._label_combo.setCurrentIndex(2)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, P2024)])
    assert dlg._label_combo.currentText() == "3 - Infrastructure"
    dlg._move_items(dlg._sel_tree, dlg._avail_tree, [top(dlg._sel_tree, P2023)])
    assert "Previous label '3 - Infrastructure' is not in the current selection." in dlg._label_status.text()


def test_conflicting_ids_listed(editor, sites):
    dlg = scanned(editor, sites)
    for name in (P2023, "Platte"):
        dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, name)])
    assert "Conflicts: 'Herbaceous' is assigned conflicting IDs [1, 2]" in dlg._label_status.text()


def test_missing_from_many_folders_is_shortened(editor, tmp_path):
    root = tmp_path / "many"
    make_dataset(root / "A")
    for name in "BCDE":
        make_dataset(root / name, cats=CATS[:1])
    dlg = editor()
    dlg._root_edit.setText(str(root))
    dlg._scan_root()
    for name in "ABCDE":
        dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, name)])
    dlg._label_combo.setCurrentIndex(1)
    status = dlg._label_status.text()
    assert "missing from 4 of 5 folder(s): B, C, D…" in status
    assert "4 folder(s) missing categories vs canonical: B, C, D…" in status


# ----------------------------------------------------------------------------------------------------------------------
# Datasets saved in the config
# ----------------------------------------------------------------------------------------------------------------------
def test_load_restores_folder_lists_and_label(editor, sites, tmp_path):
    path = write_config(tmp_path / "c.json", segmentation_images_path=str(sites),
                        selected_folders=["★ " + P2024, P2023], available_folders=[P2023, "Platte", " "],
                        train_model={"TRAINING_CATEGORIES": [{"label_id": "2", "label_name": "Soil"}]})
    dlg = editor(path)
    assert names(dlg, dlg._sel_tree) == [P2024, P2023] and names(dlg, dlg._avail_tree) == ["Platte"]
    assert dlg._label_combo.currentText() == "2 - Soil"
    assert dlg._last_scanned_root == os.path.normpath(os.path.abspath(str(sites)))


def test_save_writes_parameters_and_datasets(editor, sites, tmp_path, prompts):
    path = write_config(tmp_path / "c.json", siteName="Hermann", other_tool={"keep": True})
    raw_eol = path.read_bytes().replace(b"\n", b"\r\n")
    path.write_bytes(raw_eol)
    dlg = editor(path)
    dlg._root_edit.setText(str(sites))
    dlg._scan_root()
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, P2023)])
    dlg._label_combo.setCurrentIndex(1)
    w = dlg._widgets
    w["learningRates"].setText("3e-3  0.001,")
    w["train_split"].setValue(70)
    w["val_split"].setValue(20)
    w["lr_scheduler_min_lr"].setText("1e-6")
    w["backbone_size"].setCurrentIndex(4)
    w["lora_target_modules"]._boxes["key"].setChecked(True)
    prompts.shown.clear()
    dlg._on_save()
    assert prompts.titles() == ["Saved"]
    assert b"\r\n" in path.read_bytes()
    cfg = json.loads(path.read_text())
    assert cfg["siteName"] == "Hermann" and cfg["other_tool"] == {"keep": True}
    assert cfg["learningRates"] == [0.003, 0.001] and cfg["train_split"] == 0.7 and cfg["val_split"] == 0.2
    assert cfg["lr_scheduler_min_lr"] == 1e-6 and cfg["backbone_size"] == "b4"
    assert "key" in cfg["lora_target_modules"]
    assert cfg["segmentation_images_path"] == os.path.normpath(str(sites))
    assert cfg["selected_folders"] == [P2023] and cfg["available_folders"] == sorted([P2024, "Platte"])
    assert cfg["train_model"]["TRAINING_CATEGORIES"] == [{"label_id": "2", "label_name": "Soil"}]
    assert cfg["Path"] == sm.build_path_section(str(sites), [P2023], "Hermann")


def test_save_blank_text_fields_keep_old_values(editor, tmp_path, prompts):
    path = write_config(tmp_path / "c.json", learningRates=[0.01], lr_scheduler_min_lr=1e-7,
                        selected_folders=["x"])
    dlg = editor(path)
    dlg._widgets["learningRates"].setText("")
    dlg._widgets["lr_scheduler_min_lr"].setText("")
    assert dlg._save_to(str(path))
    cfg = json.loads(path.read_text())
    assert cfg["learningRates"] == [0.01] and cfg["lr_scheduler_min_lr"] == 1e-7
    assert cfg["segmentation_images_path"] == "" and "Path" not in cfg


@pytest.mark.parametrize("field, text", [("learningRates", "fast"), ("lr_scheduler_min_lr", "tiny")])
def test_save_rejects_bad_numbers(editor, tmp_path, prompts, field, text):
    path = write_config(tmp_path / "c.json", siteName="Hermann")
    before = path.read_bytes()
    dlg = editor(path)
    dlg._widgets[field].setText(text)
    assert dlg._save_to(str(path)) is False
    assert prompts.titles() == ["Invalid value"] and path.read_bytes() == before


def test_save_rejects_bad_split(editor, tmp_path, prompts):
    path = write_config(tmp_path / "c.json")
    dlg = editor(path)
    dlg._widgets["train_split"].setValue(90)
    dlg._widgets["val_split"].setValue(20)
    assert dlg._save_to(str(path)) is False and prompts.titles() == ["Invalid split"]


@pytest.mark.parametrize("answer, saved", [(QtWidgets.QMessageBox.No, False), (QtWidgets.QMessageBox.Yes, True)])
def test_save_warns_with_nothing_selected(editor, tmp_path, prompts, answer, saved):
    path = write_config(tmp_path / "c.json")
    before = path.read_bytes()
    dlg = editor(path)
    prompts.answer = answer
    assert dlg._save_to(str(path)) is saved
    assert prompts.titles() == ["No Training Folders Selected"]
    assert (path.read_bytes() != before) is saved


def test_save_warns_without_label(editor, sites, tmp_path, prompts):
    dlg = scanned(editor, sites)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, P2023)])
    dlg._label_combo.clear()
    prompts.shown.clear()
    prompts.answer = QtWidgets.QMessageBox.No
    assert dlg._save_to(str(tmp_path / "c.json")) is False
    assert prompts.titles() == ["No Training Label Selected"]
    prompts.answer = QtWidgets.QMessageBox.Yes
    assert dlg._save_to(str(tmp_path / "c.json"))


def test_save_warns_on_missing_annotation_files(editor, sites, tmp_path, prompts):
    dlg = scanned(editor, sites)
    dlg._move_items(dlg._avail_tree, dlg._sel_tree, [top(dlg._avail_tree, P2023)])
    dlg._label_combo.setCurrentIndex(0)
    os.remove(sites / "Pecos" / "2023" / "instances_default.json")
    prompts.shown.clear()
    prompts.answer = QtWidgets.QMessageBox.No
    assert dlg._save_to(str(tmp_path / "c.json")) is False
    assert prompts.shown[-1][1] == "Missing Annotation Files" and "  - " + P2023 in prompts.shown[-1][2]


def test_missing_annotation_list_is_shortened(editor, tmp_path, prompts):
    dlg = editor()
    dlg._cfg = {"segmentation_images_path": str(tmp_path), "selected_folders": [f"site{i}" for i in range(12)],
                "train_model": {"TRAINING_CATEGORIES": [{"label_id": "1", "label_name": "Water"}]}}
    prompts.answer = QtWidgets.QMessageBox.No
    assert dlg._confirm_datasets() is False
    assert "12 selected folder(s)" in prompts.shown[-1][2] and "... and 2 more." in prompts.shown[-1][2]


def test_save_write_failure(editor, tmp_path, prompts):
    dlg = editor()
    target = tmp_path / "folder.json"
    target.mkdir()
    prompts.answer = QtWidgets.QMessageBox.Yes
    assert dlg._save_to(str(target)) is False and prompts.titles()[-1] == "Save"


def test_save_without_file_goes_to_save_as(editor, tmp_path, prompts):
    dlg = editor()
    prompts.save_path = ""
    dlg._on_save()
    assert dlg._path is None
    prompts.save_path = str(tmp_path / "new_config")
    dlg._on_save()
    assert dlg._path == str(tmp_path / "new_config.json") and os.path.isfile(dlg._path)
    assert prompts.titles()[-1] == "Saved" and dlg._path_label.text() == dlg._path


def test_save_as_from_loaded_file(editor, tmp_path, prompts):
    path = write_config(tmp_path / "c.json", siteName="Hermann", selected_folders=[])
    dlg = editor(path)
    prompts.save_path = str(tmp_path / "copy.JSON")
    dlg._on_save_as()
    assert dlg._path == prompts.save_path and json.loads(Path(prompts.save_path).read_text())["siteName"] == "Hermann"


def test_save_failure_shows_no_saved_message(editor, tmp_path, prompts):
    dlg = editor(write_config(tmp_path / "c.json"))
    prompts.answer = QtWidgets.QMessageBox.No
    dlg._on_save()
    assert "Saved" not in prompts.titles()


# ----------------------------------------------------------------------------------------------------------------------
# Opening the editor
# ----------------------------------------------------------------------------------------------------------------------
def test_gui_flag_opens_editor(qapp, user_root, tmp_path, monkeypatch, prompts):
    opened = []
    cls = sm._get_editor_class()
    monkeypatch.setattr(cls, "exec_", lambda self: opened.append(self._path) or 0)
    path = write_config(tmp_path / "c.json", siteName="Hermann")
    assert sm.main(["--gui", "--config", str(path)]) == 0
    assert opened == [str(path)]


def test_no_arguments_opens_editor(monkeypatch):
    seen = []
    monkeypatch.setattr(sm, "open_editor", lambda path=None, parent=None: seen.append(path) or 0)
    assert sm.main([]) == 0 and seen == [None]


def test_float_list_helpers():
    assert sm._parse_float_list("0.003, 0.001 1e-4") == [0.003, 0.001, 0.0001]
    assert sm._fmt_float_list([0.003, 1]) == "0.003, 1.0"
    assert sm._fmt_float_list(None) == "" and sm._fmt_float_list("") == "" and sm._fmt_float_list(0.5) == "0.5"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/segment_images_tab.py: the Segment Images tab. Opening with or without saved settings,
the settings written back (model, folders, output folder, options, seasons, blob filter, categories), image folders
(flat and recursive), the Segment button, the model's categories and metadata, the category the model was trained
on, the ROI feature and sensor options, segment seasons, the metadata panel toggle and dark mode.

Runs offscreen in a temporary GRIME-AI folder. Message boxes, file pickers and the option dialogs are replaced with
set answers. Models are small checkpoints saved with torch.
"""
import json
import os
import re

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt5")
torch = pytest.importorskip("torch")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.segment_images_tab as st  # noqa: E402
from GRIME_AI.dialogs.ML_image_processing.model_config_manager import ModelConfigManager  # noqa: E402

WATER, SOIL, SNOW = {"id": 2, "name": "Water"}, {"id": 5, "name": "Soil"}, {"id": 7, "name": "Snow"}


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def make_tab(qapp, user_root, monkeypatch):
    from GRIME_AI.utils import theme
    prompts = Prompts(monkeypatch)
    monkeypatch.setattr(theme, "on_change", lambda *a, **k: None)
    made = []

    def make(load_model=None, write=True, **top):
        settings = user_root / "Settings"
        settings.mkdir(parents=True, exist_ok=True)
        from GRIME_AI import JSON_Editor
        app_config = settings / JSON_Editor.APP_CONFIG_FILENAME
        if not app_config.exists():
            app_config.write_text("{}")
        if write:
            cfg = ModelConfigManager.create_template()
            cfg.update(top)
            cfg["load_model"].update(load_model or {})
            (settings / "site_config.json").write_text(json.dumps(cfg))
        tab = st.SegmentImagesTab()
        tab.prompts = prompts
        made.append(tab)
        return tab

    yield make
    for tab in made:
        tab.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def saved(user_root):
    return json.loads((user_root / "Settings" / "site_config.json").read_text())


def model_file(tmp_path, name="model.torch", **ckpt):
    path = tmp_path / name
    torch.save({"model_state_dict": {"w": torch.zeros(1)}, **ckpt}, path)
    return str(path)


def image_folder(path, names=("a.jpg", "b.png")):
    os.makedirs(path, exist_ok=True)
    for n in names:
        if n.endswith(".txt"):
            with open(os.path.join(path, n), "w") as f:
                f.write("x")
        else:
            cv2.imwrite(os.path.join(path, n), np.zeros((4, 4, 3), np.uint8))
    return str(path).replace("\\", "/")


def labels(tab):
    lw = tab.listWidget_labels
    return [(lw.item(i).text(), lw.item(i).data(QtCore.Qt.UserRole), lw.item(i).isSelected()) for i in range(lw.count())]


def ready(tab, tmp_path, **ckpt):
    """Model with categories, one image folder and an output folder."""
    path = model_file(tmp_path, **({"categories": [WATER, SOIL]} | ckpt))
    tab.lineEdit_segmentation_model_file.setText(path)
    tab.populate_model_labels(path)
    tab.prompts.folder = image_folder(tmp_path / "images")
    tab.pushButton_Add_Folder.click()
    tab.set_output_folder(str(tmp_path / "out"))
    return path


# ----------------------------------------------------------------------------------------------------------------------
# Opening the tab
# ----------------------------------------------------------------------------------------------------------------------
def test_opens_without_saved_settings(make_tab, user_root):
    """With no site_config.json the tab opens from the template (it raised AttributeError)."""
    tab = make_tab(write=False)
    assert tab.site_config == ModelConfigManager.create_template()
    assert tab.radioButton_segment_model_sam2.isChecked() and tab.lineEdit_segmentation_model_file.text() == ""
    assert tab.label_folder_image_count.text() == "No folders selected"


def test_loads_saved_settings(make_tab, tmp_path):
    folder = image_folder(tmp_path / "east")
    tab = make_tab({"MODEL": "segformer", "SEGFORMER_MODEL": "/m/seg.torch", "SAM2_MODEL": "/m/sam2.torch",
                    "segmentation_image_folders": [{"path": folder, "recursive": False}], "output_folder": "/out",
                    "save_model_masks": False, "copy_original_model_image": False, "save_probability_maps": False,
                    "save_diagnostic_panels": True, "export_roi_features": True, "segment_seasons": ["Summer"],
                    "blob_filter_mode": "knn"})
    assert tab.radioButton_segment_model_segformer.isChecked() and tab.selected_segment_model == "segformer"
    assert tab.lineEdit_segmentation_model_file.text() == "/m/seg.torch" and tab.lineEdit_output_folder.text() == "/out"
    assert tab.image_folders == [{"path": folder, "recursive": False}]
    assert tab.label_folder_image_count.text() == "1 folder(s) — 2 image(s) found"
    assert tab.checkBox_save_diagnostic_panels.isChecked() and not tab.checkBox_save_probability_maps.isChecked()
    assert tab.checkBox_export_roi_features.isChecked() and tab.checkBox_save_predicted_masks.isChecked()
    assert not tab.checkBox_save_predicted_masks.isEnabled()                 # feature export needs the masks
    assert tab._get_segment_seasons() == ["Summer"] and tab.radioButton_blob_knn.isChecked()
    assert tab.checkBox_use_tta.isEnabled() and not tab.groupBox_blobFilter_segment.isEnabled()


@pytest.mark.parametrize("model, key, radio", [("sam2", "SAM2_MODEL", "radioButton_segment_model_sam2"),
                                               ("yolo", "YOLO_MODEL", "radioButton_segment_model_yolo"),
                                               ("", None, "radioButton_segment_model_sam2")])
def test_model_path_for_each_model(make_tab, monkeypatch, model, key, radio):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "ultralytics" else real(n, *a))
    tab = make_tab({"MODEL": model, **({key: "/m/x.torch"} if key else {})})
    assert getattr(tab, radio).isChecked()
    assert tab.lineEdit_segmentation_model_file.text() == ("/m/x.torch" if key else "")


@pytest.mark.parametrize("mode, radio", [("circular", "radioButton_blob_circular"), ("none", "radioButton_blob_none"),
                                         ("odd", "radioButton_blob_mahalanobis")])
def test_blob_filter_mode_loaded(make_tab, mode, radio):
    assert getattr(make_tab({"MODEL": "sam2", "blob_filter_mode": mode}), radio).isChecked()


def test_output_folder_from_recipe(make_tab, user_root):
    from GRIME_AI.JSON_Editor import JsonEditor
    make_tab({})
    JsonEditor().update_json_entry("Model_Segmentation_Output_Folder", "/recipe/out")
    assert make_tab({}).lineEdit_output_folder.text() == "/recipe/out"


def test_opening_keeps_the_saved_settings(make_tab, user_root, tmp_path, monkeypatch):
    """Opening the tab leaves site_config.json as it was (filling the controls saved half-filled settings, which lost
    the seasons, the categories, the feature export choice and the blob filter mode)."""
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "ultralytics" else real(n, *a))
    folder = image_folder(tmp_path / "east")
    make_tab({"MODEL": "yolo", "YOLO_MODEL": "/m/y.torch", "segment_seasons": ["Fall"],
              "SEGMENTATION_CATEGORIES": ["Water"], "export_roi_features": True, "blob_filter_mode": "circular",
              "save_probability_maps": False, "segmentation_image_folders": [{"path": folder, "recursive": False}]})
    before = (user_root / "Settings" / "site_config.json").read_text()
    tab = make_tab(write=False)
    assert (user_root / "Settings" / "site_config.json").read_text() == before
    assert tab.radioButton_segment_model_yolo.isChecked() and tab._get_segment_seasons() == ["Fall"]


def test_changes_make_no_backup_copies(make_tab, user_root):
    """Changing controls saves site_config.json without a timestamped copy per change (they filled the Settings
    folder: one per keystroke in the model path)."""
    tab = make_tab({})
    for text in ("/m", "/m/a", "/m/a.torch"):
        tab.lineEdit_segmentation_model_file.setText(text)
    tab.checkBox_save_diagnostic_panels.toggle()
    assert [f for f in os.listdir(user_root / "Settings") if f.endswith("_site_config.json")] == []
    assert saved(user_root)["load_model"]["SAM2_MODEL"] == "/m/a.torch"


# ----------------------------------------------------------------------------------------------------------------------
# Saved settings
# ----------------------------------------------------------------------------------------------------------------------
def test_values_written(make_tab, tmp_path, user_root):
    tab = make_tab({})
    ready(tab, tmp_path)
    tab.radioButton_blob_none.setChecked(True)
    tab._on_available_season_double_clicked(tab.listWidget_availableSegmentSeasons.item(1))
    tab.update_model_config()
    lm = saved(user_root)["load_model"]
    assert lm["MODEL"] == "sam2" and lm["SAM2_MODEL"].endswith("model.torch") and lm["YOLO_MODEL"] == ""
    assert lm["segmentation_images_path"] == tab.image_folders[0]["path"] and lm["blob_filter_mode"] == "none"
    assert re.fullmatch(r"\d{8}_\d{6}_predictions", os.path.basename(lm["predictions_output_path"]))
    assert lm["SEGMENTATION_CATEGORIES"] == [] and lm["segment_seasons"] == ["Spring"]
    tab.listWidget_labels.item(1).setSelected(True)
    assert saved(user_root)["load_model"]["SEGMENTATION_CATEGORIES"] == ["Soil"]


@pytest.mark.parametrize("radio, model, key", [("radioButton_segment_model_segformer", "segformer", "SEGFORMER_MODEL"),
                                               ("radioButton_blob_circular", "sam2", "SAM2_MODEL"),
                                               ("radioButton_blob_knn", "sam2", "SAM2_MODEL")])
def test_model_and_blob_values(make_tab, radio, model, key):
    tab = make_tab({})
    tab.lineEdit_segmentation_model_file.setText("/m/x.torch")
    getattr(tab, radio).setChecked(True)
    lm = tab.get_values({})["load_model"]
    assert lm["MODEL"] == model and lm[key] == "/m/x.torch"


def test_no_model_selected(make_tab):
    tab = make_tab({})
    group = QtWidgets.QButtonGroup()
    group.setExclusive(False)
    group.addButton(tab.radioButton_segment_model_sam2)
    tab.radioButton_segment_model_sam2.setChecked(False)
    v = tab.get_values({})
    assert v["load_model"]["MODEL"] == "" and "predictions_output_path" not in v["load_model"]
    assert v["use_tta"] is False


# ----------------------------------------------------------------------------------------------------------------------
# Image folders
# ----------------------------------------------------------------------------------------------------------------------
def test_add_remove_and_clear_folders(make_tab, tmp_path):
    tab = make_tab({})
    east, west = image_folder(tmp_path / "east"), image_folder(tmp_path / "west", names=("c.tif", "notes.txt"))
    for folder in (east, east, west):
        tab.prompts.folder = folder
        tab.pushButton_Add_Folder.click()
    assert [f["path"] for f in tab.image_folders] == [east, west]
    assert tab.listWidget_image_folders.item(0).text() == f"[Flat]  {east}"
    assert tab.label_folder_image_count.text() == "2 folder(s) — 3 image(s) found"
    assert [os.path.basename(p) for p in tab._collect_image_paths()] == ["a.jpg", "b.png", "c.tif"]
    tab.prompts.folder = ""
    tab.pushButton_Add_Folder.click()
    tab.listWidget_image_folders.setCurrentRow(0)
    tab.pushButton_Remove_Folder.click()
    assert [f["path"] for f in tab.image_folders] == [west]
    tab.listWidget_image_folders.setCurrentRow(-1)
    tab.pushButton_Remove_Folder.click()
    tab.pushButton_Clear_Folders.click()
    assert tab.image_folders == [] and tab.label_folder_image_count.text() == "No folders selected"


def test_recursive_add_skips_prediction_folders(make_tab, tmp_path):
    root = tmp_path / "site"
    image_folder(root / "2023")
    image_folder(root / "2024" / "summer")
    image_folder(root / "20260419_164239_predictions (sam2)" / "masks")
    (root / "empty").mkdir()
    tab = make_tab({})
    tab.prompts.folder = str(root)
    tab.pushButton_Add_Folder_Recursive.click()
    paths = sorted(os.path.relpath(f["path"], root) for f in tab.image_folders)
    assert paths == ["2023", os.path.join("2024", "summer")]
    tab.pushButton_Add_Folder_Recursive.click()
    assert len(tab.image_folders) == 2
    tab.prompts.folder = ""
    tab.pushButton_Add_Folder_Recursive.click()
    assert len(tab.image_folders) == 2


def test_counting_and_collecting_missing_or_recursive_folders(make_tab, tmp_path):
    tab = make_tab({})
    image_folder(tmp_path / "r" / "sub")
    tab.image_folders = [{"path": str(tmp_path / "r"), "recursive": True}, {"path": str(tmp_path / "gone"),
                                                                           "recursive": False}]
    tab._refresh_folder_list_widget()
    assert tab.listWidget_image_folders.item(0).text().startswith("[Recursive]")
    assert len(tab._collect_image_paths()) == 2 and tab._count_images(str(tmp_path / "gone"), False, {".jpg"}) == 0


# ----------------------------------------------------------------------------------------------------------------------
# Segment button and segmenting
# ----------------------------------------------------------------------------------------------------------------------
def test_segment_button_needs_model_folder_output_and_category(make_tab, tmp_path):
    tab = make_tab({})
    assert not tab.pushButton_Segment.isEnabled()
    ready(tab, tmp_path)
    assert not tab.pushButton_Segment.isEnabled()               # categories listed, none selected
    tab.listWidget_labels.item(0).setSelected(True)
    assert tab.pushButton_Segment.isEnabled()
    tab.lineEdit_output_folder.setText("")
    tab.updateSegmentButtonState()
    assert not tab.pushButton_Segment.isEnabled()


def test_older_model_can_segment(make_tab, tmp_path):
    """A model without a category list can be segmented (water is assumed); its placeholder rows kept the Segment
    button disabled."""
    tab = make_tab({})
    ready(tab, tmp_path, categories=None)
    assert [t for t, _, _ in labels(tab)][1] == "<Labels unavailable>" and not tab.listWidget_labels.isEnabled()
    assert tab.pushButton_Segment.isEnabled()
    started = []
    tab.ml_segment_signal.connect(lambda: started.append(True))
    tab.pushButton_Segment.click()
    assert started and tab.selected_label_categories == [{"id": 2, "name": "water"}]


def test_segment_uses_the_category_ids(make_tab, tmp_path, user_root):
    tab = make_tab({})
    ready(tab, tmp_path)
    tab.listWidget_labels.item(1).setSelected(True)
    tab.listWidget_labels.addItem("Ice")
    tab.listWidget_labels.item(2).setSelected(True)
    started = []
    tab.ml_segment_signal.connect(lambda: started.append(True))
    tab.pushButton_Segment.click()
    assert started and tab.selected_label_categories == [{"id": 5, "name": "Soil"}, {"id": 3, "name": "Ice"}]
    assert saved(user_root)["load_model"]["SEGMENTATION_CATEGORIES"] == ["Soil", "Ice"]


def test_segment_without_a_category_selected(make_tab, tmp_path):
    tab = make_tab({})
    ready(tab, tmp_path)
    started = []
    tab.ml_segment_signal.connect(lambda: started.append(True))
    tab.segment_images()
    assert not started and tab.prompts.titles() == ["Segmentation Error"]


# ----------------------------------------------------------------------------------------------------------------------
# The model's categories and metadata
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    (None, None),
    ([{"id": 1, "label": "Water"}, {"class": "Soil"}], [{"name": "Water", "id": 1}, {"name": "Soil"}]),
    ({"2": "Water", "10": "Snow"}, [{"id": 2, "name": "Water"}, {"id": 10, "name": "Snow"}]),
    ({"b": "Soil", "a": "Water"}, [{"id": None, "name": "Water"}, {"id": None, "name": "Soil"}]),
    ({1: "Water", "x": "Soil"}, [{"name": "Water"}, {"name": "Soil"}]),
    ("Water", [{"name": "Water"}]),
    (("Water", "Soil"), [{"name": "Water"}, {"name": "Soil"}]),
    (5, None),
])
def test_normalize_labels(raw, expected):
    assert st._normalize_labels(raw) == expected


@pytest.mark.parametrize("target, names, ids", [
    ("Water", {"water"}, set()), ("7", set(), {7}), (7, set(), {7}), (True, set(), set()), (None, set(), set()),
    ({"label_name": "Soil", "label_id": "5"}, {"soil"}, {5}), ({"name": "Soil", "id": "x"}, {"soil"}, set()),
    (["Water", {"category_id": 7}], {"water"}, {7}),
])
def test_target_names_and_ids(target, names, ids):
    assert st.SegmentImagesTab._target_names_and_ids(target) == (names, ids)


@pytest.mark.parametrize("ckpt, selected", [
    ({"categories": [WATER, SOIL, SNOW], "target_category_name": "soil"}, ["Soil"]),
    ({"classes": {"2": "Water", "5": "Soil"}, "target_category_ids": [2, 5]}, ["Water", "Soil"]),
    ({"meta": {"classes": ["Water", "Soil"]}, "target_label": "Water"}, ["Water"]),
    ({"labels": [WATER, SOIL]}, []),
])
def test_model_categories_and_trained_category(make_tab, tmp_path, ckpt, selected):
    tab = make_tab({})
    tab.populate_model_labels(model_file(tmp_path, **ckpt))
    assert tab.categories_available and [t for t, _, s in labels(tab) if s] == selected


def test_category_ids_stored_on_rows(make_tab, tmp_path):
    tab = make_tab({})
    tab.populate_model_labels(model_file(tmp_path, categories=[WATER, {"label": "Ice"}]))
    assert [(t, i) for t, i, _ in labels(tab)] == [("Water", 2), ("Ice", None)]


def test_unreadable_model_shows_placeholders(make_tab, tmp_path):
    tab = make_tab({})
    (tmp_path / "bad.torch").write_bytes(b"not a model")
    tab.populate_model_labels(str(tmp_path / "bad.torch"))
    assert not tab.categories_available and tab.prompts.titles() == ["Load Model Categories"]
    assert [t for t, _, _ in labels(tab)] == ["<Older model format>", "<Labels unavailable>", "<ID 2 : Water assumed>"]


def test_numpy_values_in_checkpoint(make_tab, tmp_path):
    tab = make_tab({})
    tab.populate_model_labels(model_file(tmp_path, categories=[WATER], miou=np.float64(0.5), extra=np.array([1])))
    assert [t for t, _, _ in labels(tab)] == ["Water"]


def table(tab):
    t = tab.listWidget_modelMetadata
    return [(t.item(r, 0).text().strip(), t.item(r, 1).text()) for r in range(t.rowCount())]


def test_metadata_with_mahalanobis_filter(make_tab, tmp_path):
    tab = make_tab({})
    path = model_file(tmp_path, categories=[WATER], site_name="Hermann", epochs=3, miou=0.81234, notes=None,
                      class_map={"a": 1}, shape=(1, 2), blob_centroid_cov=[[1.0, 0.0], [0.0, 2.0]],
                      blob_filter_n_sigma=3, blob_filter_radius=0.1, optimizer_state_dict={})
    tab.populate_model_metadata(path)
    rows = dict(table(tab))
    assert rows["Categories"] == "[1 items]" and rows["Site name"] == "Hermann" and rows["Mean IoU"] == "0.8123"
    assert rows["Notes"] == "None" and rows["Class map"] == "{dict with 1 keys}" and rows["Shape"] == "[2 items]"
    assert rows["Mahalanobis spatial filter"] == "" and rows["n-sigma"] == "3.00"
    assert rows["Fallback fraction"].startswith("10.0%") and "Model state dict" not in rows


@pytest.mark.parametrize("extra, row", [({"blob_filter_radius": 0.05}, "Circular spatial filter"),
                                        ({"blob_centroid_cov": [[1, 1], [1, 1]]}, "Spatial filter"),
                                        ({}, "Spatial filter")])
def test_metadata_filter_sections(make_tab, tmp_path, extra, row):
    tab = make_tab({})
    tab.populate_model_metadata(model_file(tmp_path, **extra))
    assert row in dict(table(tab))


def test_metadata_of_unreadable_file(make_tab, tmp_path):
    tab = make_tab({})
    tab.populate_model_metadata(str(tmp_path / "missing.torch"))
    assert table(tab)[0][0] == "Error"


def test_first_show_loads_labels_and_keeps_saved_categories(make_tab, tmp_path, user_root):
    """On first show the model's categories are listed with the saved choice selected (the saved choice was dropped
    and only the model's trained category was selected)."""
    path = model_file(tmp_path, categories=[WATER, SOIL, SNOW], target_category_name="Water")
    tab = make_tab({"MODEL": "sam2", "SAM2_MODEL": path, "SEGMENTATION_CATEGORIES": ["Soil", "Snow"]})
    tab.show()
    assert [t for t, _, s in labels(tab) if s] == ["Soil", "Snow"] and tab.listWidget_modelMetadata.rowCount() > 0
    assert saved(user_root)["load_model"]["SEGMENTATION_CATEGORIES"] == ["Soil", "Snow"]
    tab.hide()
    tab.listWidget_labels.clearSelection()
    tab.show()
    assert [t for t, _, s in labels(tab) if s] == []                          # labels load once
    tab.hide()


def test_first_show_without_saved_categories_selects_trained_category(make_tab, tmp_path):
    path = model_file(tmp_path, categories=[WATER, SOIL], target_category_name="Water")
    tab = make_tab({"MODEL": "sam2", "SAM2_MODEL": path, "SEGMENTATION_CATEGORIES": ["Ice"]})
    tab.show()
    assert [t for t, _, s in labels(tab) if s] == ["Water"]
    tab.hide()


def test_choose_model_file(make_tab, tmp_path):
    tab = make_tab({})
    tab.prompts.open_path = model_file(tmp_path, categories=[WATER])
    tab.pushButton_Select_Model.click()
    assert tab.lineEdit_segmentation_model_file.text() == tab.prompts.open_path and labels(tab)[0][0] == "Water"
    tab.prompts.open_path = ""
    tab.pushButton_Select_Model.click()
    assert labels(tab)[0][0] == "Water"


def test_choose_output_folder(make_tab, user_root):
    tab = make_tab({})
    tab.prompts.folder = "C:\\data\\out"
    tab.pushButton_Select_Output_Folder.click()
    assert tab.lineEdit_output_folder.text() == "C:/data/out"
    assert saved(user_root)["load_model"]["output_folder"] == "C:/data/out"
    tab.prompts.folder = ""
    tab.pushButton_Select_Output_Folder.click()
    tab.set_output_folder(None)
    assert tab.lineEdit_output_folder.text() == ""


# ----------------------------------------------------------------------------------------------------------------------
# Models, options and seasons
# ----------------------------------------------------------------------------------------------------------------------
def test_yolo_without_ultralytics(make_tab, monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "ultralytics" else real(n, *a))
    tab = make_tab({})
    tab.radioButton_segment_model_yolo.setChecked(True)
    assert tab.prompts.titles()[-1] == "ultralytics Not Installed" and tab.radioButton_segment_model_sam2.isChecked()
    tab.radioButton_segment_model_segformer.setChecked(True)
    assert tab.checkBox_use_tta.isEnabled() and not tab.groupBox_blobFilter_segment.isEnabled()


def test_feature_export_and_sensor_options(make_tab, monkeypatch, tmp_path):
    """The sensor options open with the first images folder (they raised AttributeError: the single folder field
    was replaced by the folder list)."""
    from GRIME_AI.dialogs.ML_image_processing import SensorDataOptionsDlg as sd, FeatureExtractionOptionsDlg as fe
    from GRIME_AI.dialogs.ML_image_processing.roi_feature_extraction import load_settings
    opened = []
    monkeypatch.setattr(sd.SensorDataOptionsDlg, "exec_", lambda self: opened.append(self._images_folder) or 0)
    monkeypatch.setattr(fe.FeatureExtractionOptionsDlg, "exec_", lambda self: opened.append("features") or 0)
    tab = make_tab({})
    assert not tab.checkBox_correlate_sensor_data.isEnabled()
    tab.checkBox_export_roi_features.setChecked(True)
    assert tab.checkBox_correlate_sensor_data.isEnabled() and not tab.pushButton_sensor_options_segment.isEnabled()
    tab.checkBox_correlate_sensor_data.setChecked(True)
    assert load_settings()["sensor"]["enabled"] is True and tab.pushButton_sensor_options_segment.isEnabled()
    tab.image_folders = [{"path": "/data/east", "recursive": False}]
    tab.pushButton_sensor_options_segment.click()
    tab.pushButton_feature_options_segment.click()
    assert opened == ["/data/east", "features"]
    tab.checkBox_correlate_sensor_data.setChecked(False)
    assert load_settings()["sensor"]["enabled"] is False
    tab.checkBox_export_roi_features.setChecked(False)
    assert tab.checkBox_save_predicted_masks.isEnabled()


def test_sensor_setting_not_saved_is_reported(make_tab, monkeypatch, capsys):
    from GRIME_AI.dialogs.ML_image_processing import roi_feature_extraction as rfe
    tab = make_tab({})
    monkeypatch.setattr(rfe, "save_settings", lambda s: (_ for _ in ()).throw(OSError("read-only")))
    tab.on_correlate_sensor_data_toggled(True)
    assert "Could not save the sensor setting: read-only" in capsys.readouterr().out


def test_segment_seasons(make_tab):
    tab = make_tab({})
    avail, chosen = tab.listWidget_availableSegmentSeasons, tab.listWidget_segmentSeasons
    assert chosen.item(0).text() == "All Seasons" and tab._get_segment_seasons() == []
    tab._on_available_season_double_clicked(avail.item(2))
    tab._on_available_season_double_clicked(avail.item(0))
    assert tab._get_segment_seasons() == ["Summer", "Winter"]
    tab._on_selected_season_double_clicked(chosen.item(1))
    assert [avail.item(i).text().split(" (")[0] for i in range(avail.count())] == ["Winter", "Spring", "Fall"]
    tab._on_selected_season_double_clicked(chosen.item(0))
    assert chosen.item(0).text() == "All Seasons" and avail.count() == 4
    tab._on_selected_season_double_clicked(chosen.item(0))
    chosen.addItem("Spring (Mar 1 - May 31)")
    assert tab._get_segment_seasons() == ["Spring"] and chosen.count() == 1
    chosen.clear()
    assert tab._get_segment_seasons() == [] and chosen.item(0).text() == "All Seasons"
    tab._insert_season_sorted(avail, "Dry")
    assert avail.item(avail.count() - 1).text() == "Dry"


def test_metadata_panel_toggle(make_tab):
    """The toggle button hides and shows the metadata panel (the panel could not collapse, so it stayed in view and
    the button never showed it again)."""
    tab = make_tab({})
    tab.resize(900, 600)
    tab.show()
    QtWidgets.QApplication.processEvents()
    handle = tab.splitter_main.handle(1)
    assert isinstance(handle, st.ToggleSplitterHandle) and handle.sizeHint().width() >= 20
    handle._btn.click()
    assert tab.splitter_main.sizes()[1] == 0 and handle._btn.text() == "▶"
    handle._btn.click()
    assert tab.splitter_main.sizes()[1] > 0 and handle._btn.text() == "◀"
    handle.repaint()
    tab.hide()


def test_dark_mode_and_back(make_tab, monkeypatch):
    from GRIME_AI.utils import theme
    tab = make_tab({})
    monkeypatch.setattr(theme, "is_dark", lambda: True)
    tab._apply_dark_mode_if_active(True)
    assert "#1e1e1e" in tab.lineEdit_output_folder.styleSheet() and tab._dark_theme_applied
    monkeypatch.setattr(theme, "is_dark", lambda: False)
    tab._apply_dark_mode_if_active(False)
    assert "#1e1e1e" not in tab.lineEdit_output_folder.styleSheet() and not tab._dark_theme_applied
    assert not tab.checkBox_export_roi_features.font().bold()


def test_toggle_messages(make_tab, capsys):
    tab = make_tab({})
    tab.on_copy_original_toggled(True)
    tab.on_save_probability_maps_toggled(False)
    tab.onModelPathChanged("/nowhere/model.torch")
    out = capsys.readouterr().out
    assert "Copy Original Image checkbox toggled: True" in out and "model path does not exist" in out

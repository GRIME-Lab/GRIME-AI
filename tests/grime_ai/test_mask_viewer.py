#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/mask_viewer.py: the COCO Viewer tab. Loading an annotation file (statistics, images
without masks, polygon or RLE masks, missing image files), the filmstrip, showing one mask or all masks, the mask
list, opacity and border options (saved and restored), stepping through masks and images with the buttons and arrow
keys, and category colors.

Runs offscreen in a temporary GRIME-AI folder on small generated COCO files. Message boxes and file pickers are
replaced with set answers.
"""
import json
import os

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt5")
maskutils = pytest.importorskip("pycocotools.mask")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.mask_viewer as mv  # noqa: E402

H, W = 30, 40
CATS = [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}]


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def rle(top, bottom, compressed=True):
    m = np.zeros((H, W), np.uint8, order="F")
    m[top:bottom] = 1
    if compressed:
        r = maskutils.encode(m)
        return {"size": r["size"], "counts": r["counts"].decode("ascii")}
    flat = m.flatten(order="F")
    counts, value, run = [], 0, 0
    for v in flat:
        if v == value:
            run += 1
        else:
            counts.append(run)
            value, run = v, 1
    counts.append(run)
    return {"size": [H, W], "counts": counts}


def coco_file(folder, images=("a.jpg", "b.jpg", "c.jpg"), annotations=None, on_disk=None, extra_images=()):
    os.makedirs(folder, exist_ok=True)
    imgs = [{"id": i, "file_name": n, "width": W, "height": H} for i, n in enumerate(images, 1)]
    imgs += [{"id": 100 + i, "file_name": n, "width": W, "height": H} for i, n in enumerate(extra_images)]
    if annotations is None:
        annotations = [
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[2, 2, 20, 2, 20, 12, 2, 12]]},
            {"id": 2, "image_id": 1, "category_id": 2, "segmentation": rle(15, 25)},
            {"id": 3, "image_id": 2, "category_id": 1, "segmentation": rle(0, 5, compressed=False)},
        ]
    with open(os.path.join(folder, "instances_default.json"), "w") as f:
        json.dump({"images": imgs, "annotations": annotations, "categories": CATS}, f)
    for n in (images if on_disk is None else on_disk):
        cv2.imwrite(os.path.join(folder, n), np.full((H, W, 3), 90, np.uint8))
    return os.path.join(folder, "instances_default.json")


@pytest.fixture
def viewer(qapp, user_root, monkeypatch):
    prompts = Prompts(monkeypatch)
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    from GRIME_AI import JSON_Editor
    (settings / JSON_Editor.APP_CONFIG_FILENAME).write_text("{}")
    made = []

    def make():
        v = mv.CocoViewerTab()
        v.prompts = prompts
        v.resize(600, 500)
        made.append(v)
        return v

    yield make
    for v in made:
        v.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def loaded(viewer, tmp_path, **kw):
    v = viewer()
    v.load_json_and_images(coco_file(tmp_path / "set", **kw))
    return v


def mask_rows(v):
    return [v.mask_list.item(i).text() for i in range(v.mask_list.count())]


def setting(key):
    from GRIME_AI.JSON_Editor import JsonEditor
    return JsonEditor().getValue(key)


# ----------------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------------
def test_load_statistics_and_first_image(viewer, tmp_path):
    v = loaded(viewer, tmp_path)
    assert v.stats_label.text() == ("Total masks: 3 | Water (1): 2 | Soil (2): 1 | 1 images lack masks. | "
                                    "Both polygons and RLE present")
    assert v.filmstrip.count() == 3 and v.filmstrip.item(0).toolTip() == "a.jpg"
    assert mask_rows(v) == ["No mask", "Water (ID 1)", "Soil (ID 2)"] and v.mask_list.currentRow() == 1
    assert v.mask_type_label.text() == "Mask type: Polygon" and v.status.text() == "Image 1/3 | Masks 1/2 | Image ID: 1"
    assert v.label.pixmap() is not None and not v.label.pixmap().isNull()


def test_missing_image_files_are_reported(viewer, tmp_path):
    extra = [f"x{i}.jpg" for i in range(11)]
    v = loaded(viewer, tmp_path, extra_images=extra)
    kind, title, text = v.prompts.shown[-1]
    assert title == "Missing Image Files" and "11 image(s)" in text and "... and 1 more." in text


def test_unreadable_or_empty_file(viewer, tmp_path):
    v = viewer()
    (tmp_path / "bad.json").write_text("{bad")
    v.load_json_and_images(str(tmp_path / "bad.json"))
    assert v.prompts.titles() == ["Error"]
    (tmp_path / "empty.json").write_text(json.dumps({"images": [], "annotations": []}))
    v.load_json_and_images(str(tmp_path / "empty.json"))
    assert v.label.text() == "No images found." and v.stats_label.text().endswith("No valid segmentations found")
    v.show_next()
    v.show_prev()
    v.show_image()


@pytest.mark.parametrize("segs, text", [([[[0, 0, 1, 0, 1, 1]]], "Polygons only"), ([{"counts": "x"}], "RLE only"),
                                        ([[]], "No valid segmentations found")])
def test_segmentation_types(viewer, segs, text):
    data = {"annotations": [{"segmentation": s, "image_id": 1} for s in segs]}
    assert mv.CocoViewerTab.analyze_segmentation_types(None, data) == text


def test_images_without_masks():
    data = {"images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
            "annotations": [{"image_id": 1}]}
    assert mv.CocoViewerTab.check_images_have_masks(None, data) == {
        "all_have_masks": False, "images_without_masks": ["b.jpg"], "total_images": 2, "total_annotations": 1}


def test_unreadable_image(viewer, tmp_path):
    v = loaded(viewer, tmp_path)
    (tmp_path / "set" / "b.jpg").write_bytes(b"x")
    v.show_next()
    v.show_next()
    assert v.label.text() == "Could not load b.jpg"


# ----------------------------------------------------------------------------------------------------------------------
# Stepping through masks and images
# ----------------------------------------------------------------------------------------------------------------------
def test_next_and_previous(viewer, tmp_path):
    v = loaded(viewer, tmp_path)
    v.button_right.click()
    assert (v.current_image_index, v.current_mask_index) == (0, 1) and v.mask_type_label.text() == "Mask type: RLE"
    v.button_right.click()
    assert v.current_image_index == 1 and v.status.text() == "Image 2/3 | Masks 1/1 | Image ID: 2"
    v.button_right.click()
    v.button_right.click()
    assert v.current_image_index == 2 and v.mask_type_label.text() == "Mask type: None"
    assert v.status.text() == "Image 3/3 | Masks 0/0 | Image ID: 3"
    v.button_left.click()
    v.button_left.click()
    assert (v.current_image_index, v.current_mask_index) == (0, 1)
    v.button_left.click()
    v.button_left.click()
    assert (v.current_image_index, v.current_mask_index) == (0, 0)


def test_next_mask_after_no_mask_shows_the_mask(viewer, tmp_path):
    """After picking "No mask" in the list, Next Mask shows the next mask (it kept showing no mask while the counter
    moved on)."""
    v = loaded(viewer, tmp_path)
    v.mask_list.setCurrentRow(0)
    assert v.mask_type_label.text() == "Mask type: None"
    v.button_right.click()
    assert v.mask_list.currentRow() == 2 and v.mask_type_label.text() == "Mask type: RLE"
    v.mask_list.setCurrentRow(0)
    v.button_left.click()
    assert v.mask_list.currentRow() == 1 and v.mask_type_label.text() == "Mask type: Polygon"


def test_pick_mask_from_list_and_filmstrip(viewer, tmp_path):
    v = loaded(viewer, tmp_path)
    v.mask_list.setCurrentRow(2)
    assert v.current_mask_index == 1
    v.on_mask_selected(-1)
    v.filmstrip.setCurrentRow(1)
    assert v.current_image_index == 1 and v.current_mask_index == 0
    v.on_filmstrip_selected(1)
    v.on_filmstrip_selected(7)
    v.filmstrip.setCurrentRow(2)
    v.on_mask_selected(1)
    assert v.current_image_index == 2


def test_arrow_and_space_keys(viewer, tmp_path):
    v = loaded(viewer, tmp_path)

    def key(k):
        return v.eventFilter(v, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, k, QtCore.Qt.NoModifier))
    assert key(QtCore.Qt.Key_Right) and v.current_mask_index == 1
    assert key(QtCore.Qt.Key_Left) and v.current_mask_index == 0
    assert key(QtCore.Qt.Key_Space) and v.show_all_masks
    assert not key(QtCore.Qt.Key_A)


# ----------------------------------------------------------------------------------------------------------------------
# All masks, opacity and borders
# ----------------------------------------------------------------------------------------------------------------------
def test_show_all_masks_with_border(viewer, tmp_path):
    v = loaded(viewer, tmp_path)
    assert not v.border_spin.isEnabled() and not v.border_enabled_check.isEnabled()
    v.toggle_button.click()
    assert v.toggle_button.text() == "Show Individual Masks" and v.button_right.text() == "Next Image"
    assert v.border_spin.isEnabled() and setting(mv._K_SHOW_ALL) is True
    assert v.status.text() == "Image 1/3 | Masks 2/2 | Image ID: 1" and v.mask_type_label.text() == "Mask type: Polygon"
    v.mask_list.setCurrentRow(2)
    assert v.mask_type_label.text() == "Mask type: RLE"
    v.button_right.click()
    assert v.current_image_index == 1
    v.button_left.click()
    assert v.current_image_index == 0
    v.toggle_button.click()
    assert v.button_left.text() == "Previous Mask" and setting(mv._K_SHOW_ALL) is False


def test_options_saved_and_redraw(viewer, tmp_path):
    v = loaded(viewer, tmp_path)
    v.toggle_masks()
    v.opacity_slider.setValue(40)
    assert v.opacity_value_label.text() == "40%" and setting(mv._K_OPACITY) == 40
    v.border_spin.setValue(3)
    v.border_enabled_check.setChecked(False)
    assert setting(mv._K_BORDER_W) == 3 and setting(mv._K_BORDER_ON) is False and not v.border_spin.isEnabled()
    assert v._last_rgb.shape == (H, W, 3)


def test_options_restored_on_show(viewer, tmp_path):
    path = coco_file(tmp_path / "set")
    from GRIME_AI.JSON_Editor import JsonEditor
    for key, value in ((mv._JSON_KEY, path), (mv._K_OPACITY, 30), (mv._K_BORDER_W, 1), (mv._K_BORDER_ON, False),
                       (mv._K_SHOW_ALL, True)):
        JsonEditor().update_json_entry(key, value)
    v = viewer()
    v.show()
    assert v.file_edit.text() == path and v.filmstrip.count() == 3 and v.show_all_masks
    assert v.opacity_slider.value() == 30 and v.border_spin.value() == 1 and not v.border_enabled_check.isChecked()
    v.hide()
    v.show()
    assert v.show_all_masks
    v.hide()


def test_choose_file(viewer, tmp_path):
    path = coco_file(tmp_path / "set")
    v = viewer()
    v.prompts.open_path = ""
    v.browse_button.click()
    assert v.file_edit.text() == ""
    v.prompts.open_path = path
    v.browse_button.click()
    assert v.file_edit.text() == path and setting(mv._JSON_KEY) == path
    other = coco_file(tmp_path / "other", images=("z.jpg",), annotations=[])
    v.file_edit.setText(other)
    v._on_file_edit_changed()
    assert v.filmstrip.count() == 1 and setting(mv._JSON_KEY) == other
    v.file_edit.setText(str(tmp_path / "nope.json"))
    v._on_file_edit_changed()
    assert setting(mv._JSON_KEY) == other


def test_filmstrip_thumbnails(viewer, tmp_path):
    v = loaded(viewer, tmp_path)
    (tmp_path / "set" / "c.jpg").write_bytes(b"x")
    stale = v._film_token
    v.populate_filmstrip()
    v._load_film_batch(stale)
    v._load_film_batch(v._film_token)
    assert [v.filmstrip.item(i).icon().isNull() for i in range(3)] == [False, False, True]


def test_borders(viewer):
    """Borders are drawn for nested and flat polygons and for RLE (a flat polygon drew nothing: only its first number
    was used)."""
    v = viewer()
    img = np.zeros((H, W, 3), np.uint8)
    for seg in ([[2, 2, 20, 2, 20, 12]], [2, 2, 20, 2, 20, 12], rle(5, 10), rle(5, 10, compressed=False),
                {"counts": rle(5, 10)["counts"]}):
        out = v.draw_mask_border(img.copy(), {"segmentation": seg}, color=(0, 255, 255), thickness=1)
        assert out.any(), seg
    assert not v.draw_mask_border(img.copy(), {"segmentation": [["x"]]}).any()
    assert not v.draw_mask_border(img.copy(), {"segmentation": {"counts": 5}}).any()


def test_category_colors_leave_numpy_random_alone():
    """Colors are the same for a category every time and do not reseed numpy's global generator (it was reset to the
    category ID on every mask drawn)."""
    np.random.seed(1234)
    expected = np.random.rand()
    np.random.seed(1234)
    v = mv.CocoViewerTab.__new__(mv.CocoViewerTab)
    first = v.category_color(7)
    assert first == v.category_color(7) and first != v.category_color(8)
    np.random.seed(7)
    assert first == tuple(np.random.randint(0, 255, size=3).tolist())          # same colors as before
    np.random.seed(1234)
    v.category_color(3)
    assert np.random.rand() == expected


def test_resize_redraws(viewer, tmp_path):
    v = loaded(viewer, tmp_path)
    v.resize(300, 250)
    v.resizeEvent(QtGui.QResizeEvent(QtCore.QSize(300, 250), QtCore.QSize(600, 500)))
    assert v.label.pixmap() is not None

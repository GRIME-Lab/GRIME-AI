#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/coco_generation.py: the COCO 1.0 Generator tab. When Generate is enabled (folder,
and a mask file when Use Single Mask File is checked), the Browse buttons, writing instances_default.json from
image and mask pairs or from one shared mask, the warning when nothing was found, errors, and Close (closes the
ML dialog when shown as a tab).

Runs offscreen. Message boxes and file pickers are replaced with set answers.
"""
import json
import os

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.coco_generation as cg  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def make_tab(qapp, monkeypatch):
    prompts = Prompts(monkeypatch)
    made = []

    def make(parent=None):
        t = cg.COCOGeneration(parent)
        t.prompts = prompts
        made.append(parent or t)
        return t

    yield make
    for w in made:
        w.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def write_jpg(path, value=120, size=(40, 60)):
    cv2.imwrite(str(path), np.full((size[0], size[1], 3), value, np.uint8))


def write_mask(path, size=(40, 60)):
    mask = np.zeros(size, np.uint8)
    mask[10:30, 10:40] = 255
    cv2.imwrite(str(path), mask)


def test_generate_enabled_with_folder_alone(make_tab):
    t = make_tab()
    assert not t.pushButton_generateCOCO.isEnabled()
    t.lineEdit_cocoFolder.setText("C:/images")
    t.checkBox_singleMask.setChecked(False)
    assert t.pushButton_generateCOCO.isEnabled()


def test_single_mask_needs_a_mask_file(make_tab):
    t = make_tab()
    t.lineEdit_cocoFolder.setText("C:/images")
    t.checkBox_singleMask.setChecked(True)
    assert not t.pushButton_generateCOCO.isEnabled()
    t.lineEdit_maskFile.setText("C:/mask.png")
    assert t.pushButton_generateCOCO.isEnabled()
    t.checkBox_singleMask.setChecked(False)
    assert t.pushButton_generateCOCO.isEnabled()
    t.lineEdit_cocoFolder.setText("  ")
    assert not t.pushButton_generateCOCO.isEnabled()


def test_mask_field_follows_checkbox(make_tab):
    t = make_tab()
    t.checkBox_singleMask.setChecked(True)
    assert t.lineEdit_maskFile.isEnabled() and t.pushButton_maskBrowse.isEnabled()
    t.checkBox_singleMask.setChecked(False)
    assert not t.lineEdit_maskFile.isEnabled() and not t.pushButton_maskBrowse.isEnabled()


def test_browse_buttons(make_tab):
    t = make_tab()
    t.prompts.folder = "C:/picked"
    t.pushButton_cocoBrowse.click()
    assert t.lineEdit_cocoFolder.text() == "C:/picked"
    t.prompts.folder = ""
    t.selectCocoFolder()
    assert t.lineEdit_cocoFolder.text() == "C:/picked"
    t.checkBox_singleMask.setChecked(True)
    t.prompts.open_path = "C:/mask.png"
    t.pushButton_maskBrowse.click()
    assert t.lineEdit_maskFile.text() == "C:/mask.png"
    t.prompts.open_path = ""
    t.selectMaskFile()
    assert t.lineEdit_maskFile.text() == "C:/mask.png"


def test_missing_inputs_warn(make_tab):
    t = make_tab()
    t.generateCOCOAnnotations()
    assert t.prompts.shown[-1][:2] == ("warning", "Missing Folder")
    t.lineEdit_cocoFolder.setText("C:/images")
    t.checkBox_singleMask.setChecked(True)
    t.generateCOCOAnnotations()
    assert t.prompts.shown[-1][:2] == ("warning", "Missing Mask File")
    assert "Use Single Mask File" in t.prompts.shown[-1][2]


def test_image_and_mask_pairs(make_tab, tmp_path):
    write_jpg(tmp_path / "a.jpg")
    write_mask(tmp_path / "a_mask.jpg")
    write_jpg(tmp_path / "b.jpg")          # no mask: not used
    t = make_tab()
    t.checkBox_singleMask.setChecked(False)
    t.lineEdit_cocoFolder.setText(str(tmp_path))
    t.pushButton_generateCOCO.click()
    out = tmp_path / "instances_default.json"
    assert t.prompts.shown[-1][0] == "information" and str(out) in t.prompts.shown[-1][2]
    coco = json.loads(out.read_text())
    assert [i["file_name"] for i in coco["images"]] == ["a.jpg"]
    assert coco["annotations"] and all(a["image_id"] == 1 for a in coco["annotations"])


def test_one_shared_mask(make_tab, tmp_path):
    for n in ("a.jpg", "b.jpg"):
        write_jpg(tmp_path / n)
    mask = tmp_path / "shared.png"
    write_mask(mask)
    t = make_tab()
    t.lineEdit_cocoFolder.setText(str(tmp_path))
    t.checkBox_singleMask.setChecked(True)
    t.lineEdit_maskFile.setText(str(mask))
    t.generateCOCOAnnotations()
    coco = json.loads((tmp_path / "instances_default.json").read_text())
    assert sorted(i["file_name"] for i in coco["images"]) == ["a.jpg", "b.jpg"]
    assert {a["image_id"] for a in coco["annotations"]} == {1, 2}


@pytest.mark.parametrize("old_file", [False, True])
def test_nothing_found_warns(make_tab, tmp_path, old_file):
    out = tmp_path / "instances_default.json"
    if old_file:
        out.write_text("{}")
        os.utime(out, ns=(1, 1))
    write_jpg(tmp_path / "a.jpg")           # no a_mask.jpg
    t = make_tab()
    t.checkBox_singleMask.setChecked(False)
    t.lineEdit_cocoFolder.setText(str(tmp_path))
    t.generateCOCOAnnotations()
    kind, title, text = t.prompts.shown[-1]
    assert kind == "warning" and "No COCO file was written" in text and "name_mask.jpg" in text
    assert out.exists() == old_file and (not old_file or out.read_text() == "{}")


def test_shared_mask_without_images_warns(make_tab, tmp_path):
    mask = tmp_path / "shared.jpg"
    write_mask(mask)
    t = make_tab()
    t.lineEdit_cocoFolder.setText(str(tmp_path))
    t.checkBox_singleMask.setChecked(True)
    t.lineEdit_maskFile.setText(str(mask))
    t.generateCOCOAnnotations()
    assert t.prompts.shown[-1][0] == "warning" and "images (.jpg)" in t.prompts.shown[-1][2]


def test_failure_is_reported(make_tab, tmp_path):
    write_jpg(tmp_path / "a.jpg")
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    t = make_tab()
    t.lineEdit_cocoFolder.setText(str(tmp_path))
    t.checkBox_singleMask.setChecked(True)
    t.lineEdit_maskFile.setText(str(bad))
    t.generateCOCOAnnotations()
    assert t.prompts.shown[-1][:2] == ("critical", "COCO Generation Error")


def test_close_standalone_rejects(make_tab):
    t = make_tab()
    t.show()
    t.buttonBox_close.rejected.emit()
    assert not t.isVisible() and t.result() == QtWidgets.QDialog.Rejected


def test_close_in_a_tab_closes_the_window(make_tab):
    window = QtWidgets.QDialog()
    tabs = QtWidgets.QTabWidget(window)
    t = make_tab(parent=window)
    tabs.addTab(t, "COCO 1.0 Generator")
    window.show()
    assert t.window() is window
    t.buttonBox_close.rejected.emit()
    assert not window.isVisible()

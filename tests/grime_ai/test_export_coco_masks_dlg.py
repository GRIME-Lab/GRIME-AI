#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/extract_coco_masks/ExportCOCOMasksDlg.py: the Extract COCO Masks dialog. Listing every folder under the
chosen one that holds an instances_default.json, Browse (empty folder, cancelled), OK going ahead only when such a
folder was found (otherwise a message and Cancel), and Cancel.

Runs offscreen. Message boxes and folder pickers are replaced with set answers.
"""
import os

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.extract_coco_masks.ExportCOCOMasksDlg as ex  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def dlg(qapp, monkeypatch):
    d = ex.ExportCOCOMasksDlg()
    d.prompts = Prompts(monkeypatch)
    d.ok, d.cancel = [], []
    d.COCO_signal_ok.connect(lambda: d.ok.append(1))
    d.COCO_signal_cancel.connect(lambda: d.cancel.append(1))
    yield d
    d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture
def tree(tmp_path):
    for sub in ("site_a", os.path.join("site_b", "2024"), "empty"):
        os.makedirs(tmp_path / sub)
    for sub in ("site_a", os.path.join("site_b", "2024")):
        (tmp_path / sub / "instances_default.json").write_text("{}")
    (tmp_path / "empty" / "notes.txt").write_text("x")
    return tmp_path


def test_lists_folders_with_annotations(dlg, tree):
    dlg.lineEdit_AnnotationImagesFolder.setText(str(tree))
    assert sorted(dlg.getAnnotationImagesFolder()) == sorted(
        [str(tree / "site_a"), str(tree / "site_b" / "2024")])
    dlg.lineEdit_AnnotationImagesFolder.setText(str(tree / "missing"))
    assert dlg.getAnnotationImagesFolder() == []
    dlg.lineEdit_AnnotationImagesFolder.setText("")
    assert dlg.annotationImagesFolder == "" and dlg.listWidget_Folders.count() == 0


def test_browse(dlg, tree, tmp_path):
    dlg.prompts.folder = str(tree)
    dlg.pushButton_BrowseAnnotationImages.click()
    assert dlg.lineEdit_AnnotationImagesFolder.text() == str(tree) == dlg.annotationImagesFolder
    empty = tmp_path / "nothing_here"
    empty.mkdir()
    dlg.prompts.folder = str(empty)
    dlg.pushButton_BrowseAnnotationImagesClicked()
    assert dlg.prompts.shown[-1][:2] == ("app", "COCO Error")
    assert dlg.lineEdit_AnnotationImagesFolder.text() == str(tree)
    dlg.prompts.folder = ""
    dlg.pushButton_BrowseAnnotationImagesClicked()
    assert len(dlg.prompts.shown) == 1


def test_ok_goes_ahead_with_found_folders(dlg, tree):
    dlg.lineEdit_AnnotationImagesFolder.setText(str(tree))
    dlg.show()
    dlg.buttonBox_ok_cancel.button(QtWidgets.QDialogButtonBox.Ok).click()
    assert dlg.ok == [1] and not dlg.cancel and dlg.result() == QtWidgets.QDialog.Accepted


def test_ok_without_a_folder(dlg):
    dlg.accepted()
    assert dlg.prompts.shown[-1][1] == "Images Folder" and "No images folder specified" in dlg.prompts.shown[-1][2]
    assert dlg.cancel == [1] and not dlg.ok and dlg.result() == QtWidgets.QDialog.Rejected


def test_ok_with_no_annotation_folders_found(dlg, tree):
    dlg.lineEdit_AnnotationImagesFolder.setText(str(tree / "empty"))
    dlg.accepted()
    assert "instances_default.json" in dlg.prompts.shown[-1][2]
    assert dlg.cancel == [1] and not dlg.ok


def test_ok_with_a_folder_that_does_not_exist(dlg, tree):
    dlg.lineEdit_AnnotationImagesFolder.setText(str(tree / "gone"))
    dlg.accepted()
    assert "No images folder specified" in dlg.prompts.shown[-1][2] and dlg.cancel == [1]


def test_cancel(dlg):
    dlg.show()
    dlg.buttonBox_ok_cancel.button(QtWidgets.QDialogButtonBox.Cancel).click()
    assert dlg.cancel == [1] and not dlg.isVisible()
    dlg.image_folder_changed()

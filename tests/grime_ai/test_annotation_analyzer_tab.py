#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/annotation_analyzer_tab.py: the Annotation Analyzer tab. Finding every
instances_default.json under a root folder, moving files between Available and Selected, Reset, the Analyze button,
the unique category sets found, and the Excel workbook of categories per dataset.

Runs offscreen in a temporary GRIME-AI folder. Message boxes and file pickers are replaced with set answers.
"""
import json
import os

import pytest

pytest.importorskip("PyQt5")
openpyxl = pytest.importorskip("openpyxl")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.annotation_analyzer_tab as aa  # noqa: E402

CATS_A = [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}]
CATS_B = [{"id": 2, "name": "Soil"}, {"id": 1, "name": "Water"}]
CATS_C = [{"id": 1, "name": "Water"}]


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def root(tmp_path):
    for name, cats in (("Hermann", CATS_A), (os.path.join("Platte", "2024"), CATS_B), ("Pecos", CATS_C)):
        folder = tmp_path / "root" / name
        folder.mkdir(parents=True)
        (folder / "instances_default.json").write_text(json.dumps({"categories": cats}))
    (tmp_path / "root" / "other.json").write_text("{}")
    return tmp_path / "root"


@pytest.fixture
def tab(qapp, user_root, monkeypatch):
    t = aa.AnnotationAnalyzerTab()
    t.prompts = Prompts(monkeypatch)
    yield t
    t.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def items(lw):
    return [lw.item(i).text() for i in range(lw.count())]


def json_path(root, name):
    return os.path.normpath(os.path.join(str(root), name, "instances_default.json"))


def pick(tab, *names):
    lw = tab.listWidget_availableJsons
    for i in range(lw.count()):
        lw.item(i).setSelected(any(lw.item(i).text() == n for n in names))
    tab.pushButton_moveRight.click()


def test_browse_finds_every_annotation_file(tab, root):
    assert not tab.pushButton_analyze.isEnabled()
    tab.prompts.folder = ""
    tab.pushButton_browse_annotation_root_folder.click()
    assert items(tab.listWidget_availableJsons) == []
    tab.prompts.folder = str(root)
    tab.pushButton_browse_annotation_root_folder.click()
    assert tab.lineEdit_annotation_root_path.text() == str(root)
    assert items(tab.listWidget_availableJsons) == sorted(
        json_path(root, n) for n in ("Hermann", os.path.join("Platte", "2024"), "Pecos"))


def test_move_back_and_forth_and_reset(tab, root):
    tab.populate_available_jsons(root)
    h, p = json_path(root, "Hermann"), json_path(root, "Pecos")
    pick(tab, h, p)
    assert items(tab.listWidget_selectedJsons) == [h, p] and tab.pushButton_analyze.isEnabled()
    tab.listWidget_selectedJsons.item(0).setSelected(True)
    tab.pushButton_moveLeft.click()
    assert items(tab.listWidget_selectedJsons) == [p] and items(tab.listWidget_availableJsons)[-1] == h
    tab.pushButton_reset.click()
    assert items(tab.listWidget_selectedJsons) == [] and len(items(tab.listWidget_availableJsons)) == 3
    assert not tab.pushButton_analyze.isEnabled()


def test_analyze_reports_sets_and_writes_workbook(tab, root, user_root):
    tab.populate_available_jsons(root)
    pick(tab, *items(tab.listWidget_availableJsons))
    tab.pushButton_analyze.click()
    (kind1, title1, text1), (kind2, title2, text2) = tab.prompts.shown
    assert title1 == "Annotation Analysis" and text1.count("Set ") == 2       # Hermann and Platte are the same set
    assert "  ID 1: Water\n  ID 2: Soil" in text1
    out = os.path.join(str(user_root), "analysis_outputs", "annotation_analysis.xlsx")
    assert title2 == "Export Complete" and out in text2
    ws = openpyxl.load_workbook(out).active
    rows = [[c.value for c in row] for row in ws.iter_rows()]
    assert rows[0][:2] == ["Dataset Folder", "Categories (id, label, ...)"]
    assert rows[1] == ["Hermann", 1, "Water", 2, "Soil"] and rows[3][:3] == ["2024", 2, "Soil"]


def test_analyze_errors(tab, root):
    tab.analyze()
    assert tab.prompts.shown == [("warning", "No Selection", "Please select at least one JSON file.")]
    tab.listWidget_selectedJsons.addItem(str(root / "missing.json"))
    tab.analyze()
    assert tab.prompts.shown[-1][1] == "Error" and "missing.json" in tab.prompts.shown[-1][2]


def test_workbook_that_cannot_be_written_is_reported(tab, root, monkeypatch):
    """A workbook that cannot be written (open in Excel on Windows) is reported (the error escaped the Qt slot)."""
    tab.populate_available_jsons(root)
    pick(tab, json_path(root, "Pecos"))
    monkeypatch.setattr(openpyxl.Workbook, "save", lambda self, p: (_ for _ in ()).throw(PermissionError("in use")))
    tab.pushButton_analyze.click()
    assert tab.prompts.shown[-1][:2] == ("critical", "Export Failed") and "in use" in tab.prompts.shown[-1][2]

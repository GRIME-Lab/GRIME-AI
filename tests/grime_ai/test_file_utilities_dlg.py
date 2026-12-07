#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/file_utilities/FileUtilitiesDlg.py: the File Utilities dialog. The image folder restored from and saved
to the settings, a user-committed folder change sent to the main window, Browse, Fetch Image List (asks for a
folder when none is set; nothing is fetched when that is cancelled), the video, GIF, composite slice and triage
buttons, closing, and the image date range helper.

Runs offscreen in a temporary GRIME-AI folder. Folder pickers are replaced with set answers; the main window and
video maker are stand-ins.
"""
import datetime
import json

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.file_utilities.FileUtilitiesDlg as fu  # noqa: E402
from GRIME_AI.app_identity import APP_CONFIG_FILENAME  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.fetched, self.committed = [], []

    def fetchImageList(self, folder, recursive):
        self.fetched.append((folder, recursive))

    def on_images_folder_committed(self, folder):
        self.committed.append(folder)


class PlainParent(QtWidgets.QWidget):
    def fetchImageList(self, folder, recursive):
        pass


@pytest.fixture
def settings(user_root):
    path = user_root / "Settings" / APP_CONFIG_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"Local_Image_Folder": "C:/saved"}))
    return path


@pytest.fixture
def make_dlg(qapp, settings, monkeypatch):
    prompts = Prompts(monkeypatch)
    made = []

    def make(parent_cls=MainWindow):
        main = parent_cls()
        d = fu.FileUtilitiesDlg(main)
        d.prompts, d.main = prompts, main
        made.append(main)
        return d

    yield make
    for m in made:
        m.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def saved(settings):
    return json.loads(settings.read_text())["Local_Image_Folder"]


def test_folder_restored_from_settings(make_dlg):
    assert make_dlg().lineEdit_images_folder.text() == "C:/saved"


def test_no_saved_folder(make_dlg, settings):
    settings.write_text("{}")
    assert make_dlg().lineEdit_images_folder.text() == ""


def test_typing_saves_and_commit_is_sent(make_dlg, settings):
    d = make_dlg()
    d.lineEdit_images_folder.setText("C:/typed")
    assert saved(settings) == "C:/typed" and d.main.committed == []
    d.lineEdit_images_folder.editingFinished.emit()
    assert d.main.committed == ["C:/typed"]


def test_browse(make_dlg, settings, tmp_path):
    d = make_dlg()
    d.prompts.folder = str(tmp_path)
    d.pushButton_BrowseImageFolder.click()
    assert d.lineEdit_images_folder.text() == str(tmp_path) == saved(settings)
    assert d.main.committed == [str(tmp_path)]
    d.prompts.folder = ""
    d.pushButtonBrowseImageFolderClicked()
    assert d.main.committed == [str(tmp_path)]


def test_fetch_with_a_folder(make_dlg):
    d = make_dlg()
    d.checkBox_FetchRecursive.setChecked(True)
    d.pushButton_FetchImageList.click()
    assert d.main.fetched == [("C:/saved", 1)]


def test_fetch_without_a_folder_asks_for_one(make_dlg, tmp_path):
    d = make_dlg()
    d.lineEdit_images_folder.setText("")
    d.checkBox_FetchRecursive.setChecked(False)
    d.prompts.folder = str(tmp_path)
    d.pushButtonFetchImageListClicked()
    assert d.main.fetched == [(str(tmp_path), 0)]


def test_fetch_cancelled_fetches_nothing(make_dlg):
    d = make_dlg()
    d.lineEdit_images_folder.setText("")
    d.prompts.folder = ""
    d.pushButtonFetchImageListClicked()
    assert d.main.fetched == []


def test_video_and_gif(make_dlg, monkeypatch):
    calls = []

    class FakeVideo:
        def createVideo(self, folder):
            calls.append(("video", folder))

        def createGIF(self, folder):
            calls.append(("gif", folder))
    monkeypatch.setattr(fu, "Video", FakeVideo)
    d = make_dlg()
    d.pushButton_CreateVideo.click()
    d.pushButton_CreateGIF.click()
    assert calls == [("video", "C:/saved"), ("gif", "C:/saved")]


def test_slice_and_triage_signals(make_dlg):
    d = make_dlg()
    slices, triage = [], []
    d.create_composite_slice_signal.connect(lambda: slices.append(1))
    d.triage_images_signal.connect(triage.append)
    d.pushButton_create_composite_slice.click()
    d.pushButton_triage_images.click()
    d.pushButton_CreateEXIFFile.click()       # placeholders: nothing happens
    d.pushButton_ExtractFrames.click()
    d.checkboxNEONSitesClicked()
    d.pushButtonBrowseSaveImagesOutputFolderClicked()
    assert slices == [1] and triage == ["C:/saved"]


@pytest.mark.parametrize("how", ["accept", "reject"])
def test_closing_saves_and_commits(make_dlg, settings, how):
    d = make_dlg()
    d.lineEdit_images_folder.blockSignals(True)
    d.lineEdit_images_folder.setText("C:/pending")
    d.lineEdit_images_folder.blockSignals(False)
    getattr(d, how)()
    assert saved(settings) == "C:/pending" and d.main.committed == ["C:/pending"]


def test_parent_without_commit_handler(make_dlg):
    d = make_dlg(PlainParent)
    d.lineEdit_images_folder.editingFinished.emit()
    assert d.lineEdit_images_folder.text() == "C:/saved"


def test_local_file_dates(monkeypatch):
    names = ["site_2024-03-05_120000.jpg", "site_2023-11-20_080000.png", "notes.txt", "site_2024-07-01_000000.JPG"]
    monkeypatch.setattr(fu.App_Utils, "getFileList", lambda self, path, ext, rec: (len(names), names))
    start, end = fu.getLocalFileDates("C:/images", True)
    assert (start, end) == (datetime.date(2023, 11, 20), datetime.date(2024, 7, 1))

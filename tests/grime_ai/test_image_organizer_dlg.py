#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/image_organizer/ImageOrganizerDlg.py: the Image Organizer dialog. Fields saved and restored between
sessions, choosing and scanning a folder in the background (counts, the seconds heads-up, a scan replaced by a newer
one), the example filename, the seconds warning, the blue dots on fields that would change files, moving images
without a date, running the organizer, Revert, errors, and theme colors.

Runs offscreen in a temporary GRIME-AI folder. The organizer functions, the progress wheel, message boxes and file
pickers are stand-ins, so scans and runs give set results.
"""
import gc
import threading
from pathlib import Path

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.image_organizer.ImageOrganizerDlg as io  # noqa: E402
from GRIME_AI import JSON_Editor  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Wheel:
    made = []

    def __init__(self, title="", total=None, **kw):
        self.title, self.max, self.values, self.closed = title, total or 0, [], False
        Wheel.made.append(self)

    def maximum(self):
        return self.max

    def setRange(self, lo, hi):
        self.max = hi

    def setValue(self, v):
        self.values.append(v)

    def close(self):
        self.closed = True


class Core:
    """Stand-ins for the image_organizer functions; each test sets what they return."""

    def __init__(self):
        self.images, self.metas, self.risky, self.scan_error = [], {}, 0, None
        self.run_result, self.run_error, self.revert_result, self.revert_error = None, None, (2, []), None
        self.calls, self.gate = [], None

    def iter_images(self, folder, recursive):
        self.calls.append(("iter", str(folder), recursive))
        if self.scan_error:
            raise OSError(self.scan_error)
        return list(self.images)

    def read_image_metadata(self, p):
        if self.gate is not None:
            self.gate.wait(10)
        return self.metas.get(str(p), {})

    def organize(self, progress_callback=None, **kw):
        self.calls.append(("organize", kw))
        progress_callback(1, 2)
        if self.run_error:
            raise RuntimeError(self.run_error)
        return self.run_result

    def revert(self, progress_callback=None, **kw):
        self.calls.append(("revert", kw))
        progress_callback(1, 1)
        if self.revert_error:
            raise RuntimeError(self.revert_error)
        return self.revert_result

    def move(self, paths, base_dir):
        self.calls.append(("move", [p.name for p in paths]))
        return Path(base_dir) / "missing_date"


@pytest.fixture
def env(qapp, user_root, monkeypatch, tmp_path):
    from GRIME_AI.utils import theme
    prompts = Prompts(monkeypatch)
    monkeypatch.setattr(theme, "on_change", lambda *a, **k: None)
    monkeypatch.setattr(io, "QProgressWheel", Wheel)
    Wheel.made = []
    core = Core()
    monkeypatch.setattr(io, "iter_images", core.iter_images)
    monkeypatch.setattr(io, "read_image_metadata", core.read_image_metadata)
    monkeypatch.setattr(io, "organize_images", core.organize)
    monkeypatch.setattr(io, "revert_operation", core.revert)
    monkeypatch.setattr(io, "move_files_to_subfolder", core.move)
    monkeypatch.setattr(io, "estimate_minute_collision_count", lambda imgs, site: core.risky)
    boxes = []
    choice = {"revert": False}

    def exec_box(box):
        boxes.append((box.windowTitle(), box.text()))
        if choice["revert"]:
            for b in box.buttons():
                if b.text() == "Revert":
                    box._clicked = b
        return 0
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec_", exec_box)
    monkeypatch.setattr(QtWidgets.QMessageBox, "clickedButton", lambda box: getattr(box, "_clicked", None))
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    (settings / JSON_Editor.APP_CONFIG_FILENAME).write_text("{}")
    folder = tmp_path / "photos"
    folder.mkdir()
    core.images = [folder / "a.jpg", folder / "b.jpg", folder / "c.jpg"]
    core.metas = {str(folder / "a.jpg"): {"DateTimeFromMetadata": "2024-06-01 12:00:00", "HasSeconds": True,
                                          "Title": "Old", "CopyrightExisting": "UNL"},
                  str(folder / "b.jpg"): {"DateTimeFromMetadata": "2024-06-01 12:00:30", "Title": "Old",
                                          "CopyrightExisting": "UNL"},
                  str(folder / "c.jpg"): {"Title": "Old", "CopyrightExisting": "UNL"}}
    made = []

    class Env:
        pass
    e = Env()
    e.core, e.prompts, e.boxes, e.choice, e.folder, e.user_root = core, prompts, boxes, choice, folder, user_root

    def make():
        d = io.ImageOrganizerDlg()
        made.append(d)
        return d
    e.make = make
    yield e
    if core.gate is not None:
        core.gate.set()
    for w in list(io._RUNNING_WORKERS):
        w.wait()
    for d in made:
        d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def settle(dlg=None):
    """Let every running worker finish and deliver its signals."""
    for _ in range(50):
        for w in list(io._RUNNING_WORKERS):
            w.wait()
        QtWidgets.QApplication.processEvents()
        if not io._RUNNING_WORKERS:
            QtWidgets.QApplication.processEvents()
            return


def pick(env, d):
    env.prompts.folder = str(env.folder)
    d.src_btn.click()
    settle()


def saved():
    from GRIME_AI.JSON_Editor import JsonEditor
    return JsonEditor()


# ----------------------------------------------------------------------------------------------------------------------
# Opening, saving and restoring
# ----------------------------------------------------------------------------------------------------------------------
def test_opens_empty(env):
    d = env.make()
    assert d.example_lbl.text() == "Example filename: (select a folder)" and d.total_count_lbl.text() == "Total images: 0"
    assert not d.sec_warn_lbl.isVisible() and "QGroupBox::title" in d.styleSheet()
    QtWidgets.QApplication.processEvents()
    assert d.minimumSize() == d.size() and d.src_edit.maximumHeight() == d.src_btn.sizeHint().height()


def test_fields_saved_on_close_and_restored(env):
    d = env.make()
    pick(env, d)
    d.copyright_edit.setText("UNL")
    d.title_edit.setText("Platte")
    d.comments_edit.setPlainText("Daily images")
    d.site_info_edit.setPlainText("Gauge 06800500")
    d.move_missing_chk.setChecked(True)
    d.sec_chk.setChecked(True)
    d.close()
    je = saved()
    assert je.getValue(io.ImageOrganizerDlg.SETTING_LAST_FOLDER) == str(env.folder)
    assert je.getValue(io.ImageOrganizerDlg.SETTING_SITE_NAME) == "photos"
    d2 = env.make()
    settle()
    assert (d2.src_edit.text(), d2.site_edit.text(), d2.title_edit.text(), d2.comments_edit.toPlainText(),
            d2.site_info_edit.toPlainText()) == (str(env.folder), "photos", "Platte", "Daily images", "Gauge 06800500")
    assert d2.move_missing_chk.isChecked() and d2.sec_chk.isChecked() and not d2.recurse_chk.isChecked()
    assert d2.total_count_lbl.text() == "Total images: 3"


def test_restored_folder_that_no_longer_exists(env, tmp_path):
    je = saved()
    je.update_json_entry(io.ImageOrganizerDlg.SETTING_LAST_FOLDER, str(tmp_path / "gone"))
    d = env.make()
    assert d.src_edit.text() == str(tmp_path / "gone") and env.core.calls[-1][0] != "organize"
    assert d.example_lbl.text().startswith("Example filename: ")


def test_settings_errors_are_logged(env, monkeypatch, caplog):
    monkeypatch.setattr(io, "JsonEditor", lambda: (_ for _ in ()).throw(OSError("locked")))
    d = env.make()
    d._save_settings()
    assert "Could not load Image Organizer settings" in caplog.text and "Could not save" in caplog.text


# ----------------------------------------------------------------------------------------------------------------------
# Scanning
# ----------------------------------------------------------------------------------------------------------------------
def test_pick_and_scan(env):
    d = env.make()
    env.prompts.folder = ""
    d.src_btn.click()
    assert d.src_edit.text() == ""
    pick(env, d)
    assert d.site_edit.text() == "photos" and d.total_count_lbl.text() == "Total images: 3"
    assert d.ts_count_lbl.text() == "With timestamp: 2" and d.example_lbl.text().endswith("_photos.jpg")
    assert env.boxes == [("Seconds Present in Metadata", env.boxes[0][1])]
    wheel = Wheel.made[-1]
    assert wheel.closed and wheel.values == [1, 2, 3] and wheel.max == 3


def test_recursive_toggle_rescans_without_heads_up(env):
    d = env.make()
    pick(env, d)
    env.boxes.clear()
    d.recurse_chk.setChecked(True)
    settle()
    assert env.core.calls[-1] == ("iter", str(env.folder), True) and env.boxes == []
    d.src_edit.setText("")
    d.recurse_chk.setChecked(False)
    assert d.example_lbl.text() == "Example filename: (select a folder)"


def test_scan_error(env):
    env.core.scan_error = "access denied"
    d = env.make()
    pick(env, d)
    assert env.boxes[-1] == ("Folder Scan Error", "access denied") and d.total_count_lbl.text() == "Total images: 0"


def test_newer_scan_replaces_a_running_one(env):
    """Starting a scan while one is running keeps the running thread alive until it ends, closes its wheel, and
    ignores its result (the thread was deleted while running, which ends the application, and the old scan closed
    the new scan's wheel)."""
    env.core.gate = threading.Event()
    d = env.make()
    d.src_edit.setText(str(env.folder))
    d._scan_folder(str(env.folder))
    first_wheel = Wheel.made[-1]
    env.core.images = env.core.images[:1]
    d._scan_folder(str(env.folder), announce_seconds=False)
    second_wheel = Wheel.made[-1]
    gc.collect()
    assert first_wheel.closed and not second_wheel.closed and len(io._RUNNING_WORKERS) == 2
    env.core.gate.set()
    settle()
    assert second_wheel.closed and d.total_count_lbl.text() == "Total images: 1" and not io._RUNNING_WORKERS


# ----------------------------------------------------------------------------------------------------------------------
# Example, seconds warning and change dots
# ----------------------------------------------------------------------------------------------------------------------
def test_seconds_warning(env):
    d = env.make()
    pick(env, d)
    env.core.risky = 4
    d.site_edit.setText("Platte")
    assert d.sec_warn_lbl.isVisibleTo(d) and "4 image(s) share the same minute" in d.sec_warn_lbl.text()
    d.sec_chk.setChecked(True)
    assert not d.sec_warn_lbl.isVisibleTo(d)
    d.sec_chk.setChecked(False)
    env.core.risky = 0
    d._update_seconds_warning()
    assert not d.sec_warn_lbl.isVisibleTo(d)


def test_seconds_warning_without_cache_or_images(env, monkeypatch):
    d = env.make()
    d.src_edit.setText(str(env.folder))
    env.core.images = []
    d._update_seconds_warning()
    assert not d.sec_warn_lbl.isVisibleTo(d) and env.core.calls[-1][0] == "iter"
    monkeypatch.setattr(io, "estimate_minute_collision_count", lambda *a: (_ for _ in ()).throw(ValueError("x")))
    env.core.images = [env.folder / "a.jpg"]
    d._update_seconds_warning()
    assert not d.sec_warn_lbl.isVisibleTo(d)


def test_change_dots(env):
    d = env.make()
    d.title_edit.setText("New")
    assert "&#9679;" not in d.label_title.text()                       # no folder scanned
    pick(env, d)
    assert "&#9679;" in d.label_title.text()
    d.title_edit.setText("Old")
    d.copyright_edit.setText("UNL")
    assert "&#9679;" not in d.label_title.text() and "&#9679;" not in d.label_copyright.text()
    d.comments_edit.setPlainText("note")
    assert "&#9679;" in d.label_comments.text()


def test_site_info_grows_the_dialog(env):
    d = env.make()
    before = d.height()
    d.site_info_edit.setPlainText("\n".join(f"line {i}" for i in range(40)))
    assert d.site_info_edit.minimumHeight() > 140 and d.height() >= before


# ----------------------------------------------------------------------------------------------------------------------
# Running and reverting
# ----------------------------------------------------------------------------------------------------------------------
def test_run_without_folder(env):
    d = env.make()
    d.run_btn.click()
    assert env.boxes == [("Missing Folder", "Please choose a folder of images.")] and env.core.calls == []


def test_run_moves_undated_images_and_organizes(env, tmp_path):
    env.core.run_result = (str(tmp_path / "log.csv"), [], [], [])
    d = env.make()
    pick(env, d)
    d.move_missing_chk.setChecked(True)
    d.sec_chk.setChecked(True)
    d.copyright_edit.setText(" UNL ")
    env.boxes.clear()
    d.run_btn.click()
    settle()
    assert ("move", ["c.jpg"]) in env.core.calls
    kw = [c for c in env.core.calls if c[0] == "organize"][0][1]
    assert kw["moved_missing"] == [("c.jpg", str(env.folder / "missing_date" / "c.jpg"))]
    assert kw["site"] == "photos" and kw["include_seconds"] is True and kw["copyright_holder"] == "UNL"
    assert [b[0] for b in env.boxes] == ["Moved Files Without Date", "Done"]
    assert "All images processed successfully." in env.boxes[-1][1]
    assert env.core.calls[-1] == ("iter", str(env.folder), False)                # re-scanned after Close
    assert saved().getValue(io.ImageOrganizerDlg.SETTING_COPYRIGHT) == "UNL"


def test_run_with_warnings_then_revert(env, tmp_path):
    env.core.run_result = (str(tmp_path / "log.csv"), [], [], ["bad exif"])
    env.choice["revert"] = True
    d = env.make()
    pick(env, d)
    d.run_btn.click()
    settle()
    assert "Completed with 1 warning(s)/error(s)" in env.boxes[-2][1]
    assert env.boxes[-1] == ("Reverted", "Reverted 2 file(s).")
    revert = [c for c in env.core.calls if c[0] == "revert"][0][1]
    assert revert == {"src_folder": env.folder, "log_csv": tmp_path / "log.csv"}


def test_revert_with_issues_or_error(env, tmp_path):
    d = env.make()
    pick(env, d)
    env.core.revert_result = (1, [f"missing {i}" for i in range(12)])
    d._start_revert(env.folder, tmp_path / "log.csv")
    settle()
    assert env.boxes[-1][0] == "Revert Finished with Issues" and env.boxes[-1][1].endswith("…")
    env.core.revert_error = "log unreadable"
    d._start_revert(env.folder, tmp_path / "log.csv")
    settle()
    assert env.boxes[-1] == ("Revert Error", "log unreadable")


def test_run_error_and_move_failure(env, monkeypatch, caplog):
    env.core.run_error = "disk full"
    monkeypatch.setattr(io, "move_files_to_subfolder", lambda *a, **k: (_ for _ in ()).throw(OSError("read-only")))
    d = env.make()
    d.src_edit.setText(str(env.folder))
    d.move_missing_chk.setChecked(True)
    d.run_btn.click()
    settle()
    assert env.boxes[-1] == ("Error", "disk full") and "Could not move files missing date" in caplog.text


def test_progress_updates(env):
    d = env.make()
    for name, slot in (("_scan_wheel", d._on_scan_progress), ("_run_wheel", d._on_run_progress),
                       ("_revert_wheel", d._on_revert_progress)):
        w = Wheel(total=1)
        setattr(d, name, w)
        slot(2, 5)
        slot(3, 5)
        assert w.max == 5 and w.values == [2, 3]
        setattr(d, name, None)
        slot(1, 1)

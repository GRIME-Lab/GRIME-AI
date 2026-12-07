#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/SensorDataOptionsDlg.py: where the NWIS sensor file comes from and how close in time
a reading must be. Restoring the saved options, auto-detect (what it says it found beside the images folder, the
file field off while on), Browse, Help, OK (needs a file when auto-detect is off; saves; a save that fails is
reported), Cancel, and the chooser shown when the data folder holds several sensor files.

Runs offscreen in a temporary GRIME-AI folder. Message boxes and file pickers are replaced with set answers.
"""
import json
import os
import time

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.dialogs.ML_image_processing.SensorDataOptionsDlg as sd  # noqa: E402
import GRIME_AI.dialogs.ML_image_processing.roi_feature_extraction as rfe  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(user_root):
    (user_root / "Settings").mkdir(parents=True, exist_ok=True)
    return user_root / "Settings" / rfe.SETTINGS_FILE


@pytest.fixture
def make(qapp, settings, monkeypatch):
    prompts = Prompts(monkeypatch)
    made = []

    def build(images_folder=""):
        d = sd.SensorDataOptionsDlg(images_folder=images_folder)
        d.prompts = prompts
        made.append(d)
        return d

    yield build
    for d in made:
        d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def save(settings, **sensor):
    settings.write_text(json.dumps({"other": 1, rfe.SETTINGS_KEY: {"sensor": sensor}}))


def saved_sensor(settings):
    return json.loads(settings.read_text())[rfe.SETTINGS_KEY]["sensor"]


@pytest.fixture
def site(tmp_path):
    """<site>/images and <site>/data, as a download leaves them."""
    (tmp_path / "site" / "images").mkdir(parents=True)
    return tmp_path / "site"


def test_defaults(make):
    d = make()
    assert d.check_auto.isChecked() and d.spin_tolerance.value() == 0 and d.spin_tolerance.text() == "Automatic"
    assert not d.edit_file.isEnabled() and not d.button_browse.isEnabled()
    assert "found once an images folder is set" in d.label_detected.text()


def test_saved_options_restored(make, settings):
    save(settings, auto_detect=False, sensor_file="C:/nwis.csv", tolerance_minutes=15)
    d = make()
    assert not d.check_auto.isChecked() and d.edit_file.text() == "C:/nwis.csv" and d.spin_tolerance.value() == 15
    assert d.edit_file.isEnabled() and d.button_browse.isEnabled() and d.label_detected.text() == ""


def test_saved_blanks(make, settings):
    save(settings, sensor_file=None, tolerance_minutes=None)
    d = make()
    assert d.edit_file.text() == "" and d.spin_tolerance.value() == 0


def test_what_auto_detect_found(make, site):
    images = str(site / "images")
    assert "Not found yet" in make(images).label_detected.text()
    (site / "data").mkdir()
    assert "No sensor CSV in" in make(images).label_detected.text()
    (site / "data" / "nwis.txt").write_text("x")                  # the USGS text copy is not used
    (site / "data" / "nwis.csv").write_text("x")
    assert make(images).label_detected.text() == f"Found: {os.path.join(str(site / 'data'), 'nwis.csv')}"
    (site / "data" / "nwis_2.csv").write_text("x")
    assert "Found 2 sensor CSVs" in make(images).label_detected.text()


def test_browse(make, site):
    d = make(str(site / "images"))
    d.check_auto.setChecked(False)
    d.prompts.open_path = "C:/data/nwis.csv"
    d.button_browse.click()
    assert d.edit_file.text() == "C:/data/nwis.csv"
    d.prompts.open_path = ""
    d._browse()
    assert d.edit_file.text() == "C:/data/nwis.csv"


def test_help(make):
    d = make()
    d.button_help.click()
    assert d.prompts.shown[-1][:2] == ("information", "Help: Sensor Data") and "Auto-detect" in d.prompts.shown[-1][2]


def test_ok_saves(make, settings):
    save(settings)
    d = make()
    d.spin_tolerance.setValue(30)
    d.button_ok.click()
    assert d.result() == QtWidgets.QDialog.Accepted
    assert saved_sensor(settings) == {"enabled": False, "auto_detect": True, "sensor_file": "",
                                      "tolerance_minutes": 30}
    assert json.loads(settings.read_text())["other"] == 1


def test_ok_needs_a_file_when_auto_detect_is_off(make, settings, tmp_path):
    d = make()
    d.check_auto.setChecked(False)
    d.edit_file.setText(str(tmp_path / "missing.csv"))
    d.button_ok.click()
    assert d.prompts.shown[-1][:2] == ("warning", "Sensor Data Options") and d.result() != QtWidgets.QDialog.Accepted
    nwis = tmp_path / "nwis.csv"
    nwis.write_text("x")
    d.edit_file.setText(f"  {nwis}  ")
    d.button_ok.click()
    assert d.result() == QtWidgets.QDialog.Accepted and saved_sensor(settings)["sensor_file"] == str(nwis)


def test_save_that_fails_is_reported(make, monkeypatch):
    def locked(_):
        raise PermissionError("in use")
    monkeypatch.setattr(sd, "save_settings", locked)
    d = make()
    d.button_ok.click()
    assert d.prompts.shown[-1][0] == "critical" and "in use" in d.prompts.shown[-1][2]
    assert d.result() != QtWidgets.QDialog.Accepted


def test_cancel(make, settings):
    d = make()
    d.show()
    d.button_cancel.click()
    assert not d.isVisible() and not settings.exists()


def test_file_chooser(qapp, tmp_path):
    files = [str(tmp_path / "new.csv"), str(tmp_path / "old.csv")]
    c = sd.SensorFileChooserDlg(None, files, str(tmp_path))
    assert [c.list.item(i).text() for i in range(c.list.count())] == ["new.csv", "old.csv"]
    assert c.selected_file() == files[0]
    c.list.setCurrentRow(1)
    assert c.selected_file() == files[1]
    c.show()
    c.list.itemDoubleClicked.emit(c.list.item(1))
    assert c.result() == QtWidgets.QDialog.Accepted
    empty = sd.SensorFileChooserDlg(None, [], str(tmp_path))
    assert empty.selected_file() is None
    for dlg in (c, empty):
        dlg.deleteLater()


def test_files_listed_newest_first(site):
    data = site / "data"
    data.mkdir()
    for i, name in enumerate(("b.csv", "a.csv", "c.CSV")):
        (data / name).write_text("x")
        os.utime(data / name, (time.time() + i, time.time() + i))
    assert [os.path.basename(p) for p in rfe.sensor_files_in(str(data))] == ["c.CSV", "a.csv", "b.csv"]

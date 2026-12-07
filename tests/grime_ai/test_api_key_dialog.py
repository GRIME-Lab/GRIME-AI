#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/api_keys/APIKeyDialog.py: the API Key Manager dialog. Loading the saved NEON token, USGS key and
endpoints, showing and hiding a key, loading a key from a file, the endpoint Reset buttons, verifying keys in the
background and the colored results log (copy and clear), and saving (asking first when the NEON token is missing).

Runs offscreen in a temporary GRIME-AI folder. The key checks are stand-ins, so nothing is sent over the network.
"""
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("PyQt5.QtSvg")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import importlib  # noqa: E402
# The package exports the class under the module's name, so the module is taken from sys.modules.
ak = importlib.import_module("GRIME_AI.dialogs.api_keys.APIKeyDialog")
from GRIME_AI.dialogs.api_keys.api_key_manager import APIKeyManager  # noqa: E402

NEON_EP, USGS_EP = "https://data.neonscience.org/api/v0/", "https://api.waterdata.usgs.gov/nims/v0"


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def make_dlg(qapp, user_root, monkeypatch):
    (user_root / "Settings").mkdir(parents=True, exist_ok=True)
    prompts = Prompts(monkeypatch)
    checks = []

    def neon(token, endpoint):
        checks.append(("neon", token, endpoint))
        return True, ["2026-12-07 10:00  NEON", "Endpoint: " + endpoint, "", "Result: OK", "no colon here"]

    def usgs(key, endpoint):
        checks.append(("usgs", key, endpoint))
        return False, ["2026-12-07 10:01  USGS", "Result: 403 <forbidden> & denied"]
    monkeypatch.setattr(ak, "verify_neon_token", neon)
    monkeypatch.setattr(ak, "verify_usgs_key", usgs)
    made = []

    def make():
        d = ak.APIKeyDialog()
        d.prompts, d.checks = prompts, checks
        made.append(d)
        return d

    yield make
    for d in made:
        for w in (d._neon_worker, d._usgs_worker):
            if w is not None:
                w.wait()
        d.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def finish(worker):
    worker.wait()
    for _ in range(3):
        QtWidgets.QApplication.processEvents()


def test_opens_with_saved_keys(make_dlg):
    APIKeyManager().save(neon_token="tok", neon_endpoint="https://neon.example/", usgs_key="key", usgs_endpoint="")
    d = make_dlg()
    assert d._neon_block.value() == "tok" and d._usgs_block.value() == "key"
    assert d._neon_endpoint_edit.text() == "https://neon.example/" and d.windowTitle() == "API Key Manager"
    assert d._neon_block.edit.echoMode() == QtWidgets.QLineEdit.Password


def test_opens_without_keys(make_dlg):
    d = make_dlg()
    assert d._neon_block.value() == "" and d._usgs_block.value() == ""


def test_show_hide_and_browse(make_dlg, tmp_path):
    d = make_dlg()
    b = d._neon_block
    b.btn_show.click()
    assert b.edit.echoMode() == QtWidgets.QLineEdit.Normal and not b.btn_show.icon().isNull()
    b.btn_show.click()
    assert b.edit.echoMode() == QtWidgets.QLineEdit.Password
    (tmp_path / "key.txt").write_text("  secret-token \n", encoding="utf-8")
    d.prompts.open_path = str(tmp_path / "key.txt")
    b.btn_browse.click()
    assert b.value() == "secret-token"
    d.prompts.open_path = str(tmp_path / "missing.txt")
    b.btn_browse.click()
    assert d.prompts.titles() == ["File Error"] and b.value() == "secret-token"
    d.prompts.open_path = ""
    b.btn_browse.click()
    assert len(d.prompts.shown) == 1


def test_endpoint_reset_buttons(make_dlg):
    d = make_dlg()
    d._neon_endpoint_edit.setText("x")
    d._usgs_endpoint_edit.setText("y")
    for b in d.findChildren(QtWidgets.QPushButton):
        if b.text() == "Reset":
            b.click()
    assert (d._neon_endpoint_edit.text(), d._usgs_endpoint_edit.text()) == (NEON_EP, USGS_EP)


def test_verify_neon(make_dlg):
    d = make_dlg()
    d._neon_block.btn_verify.click()
    assert "No token entered" in d._results_text.toPlainText() and d.checks == []
    d._neon_block.set_value("tok")
    d._neon_endpoint_edit.setText(" https://neon.example/ ")
    d._neon_block.btn_verify.click()
    assert not d._neon_block.btn_verify.isEnabled()
    finish(d._neon_worker)
    assert d.checks == [("neon", "tok", "https://neon.example/")] and d._neon_block.btn_verify.isEnabled()
    text = d._results_text.toPlainText()
    assert "Endpoint: https://neon.example/" in text and "Result: OK" in text and "no colon here" in text
    assert "#27ae60" in d._results_text.toHtml().lower() or "39, 174, 96" in d._results_text.toHtml()


def test_verify_usgs_without_key(make_dlg):
    d = make_dlg()
    d._usgs_block.btn_verify.click()
    finish(d._usgs_worker)
    assert d.checks == [("usgs", "", USGS_EP)] and "Result: 403 <forbidden> & denied" in d._results_text.toPlainText()


def test_copy_and_clear_results(make_dlg):
    d = make_dlg()
    d._append_results(["header", "Result: fine"], ok=True)
    buttons = {b.text(): b for b in d.findChildren(QtWidgets.QPushButton)}
    QtWidgets.QApplication.clipboard().clear()
    buttons["Copy"].click()
    assert "Result: fine" in QtWidgets.QApplication.clipboard().text()
    buttons["Clear"].click()
    assert d._results_text.toPlainText() == ""
    assert ak.APIKeyDialog._esc("<a & b>") == "&lt;a &amp; b&gt;"


def test_save(make_dlg):
    d = make_dlg()
    d._neon_block.set_value("tok")
    d._usgs_block.set_value(" key ")
    d._usgs_endpoint_edit.setText("")
    d._save_and_close()
    m = APIKeyManager()
    assert (m.get_neon_token(), m.get_usgs_key(), m.get_usgs_endpoint()) == ("tok", "key", USGS_EP)
    assert d.result() == QtWidgets.QDialog.Accepted


@pytest.mark.parametrize("answer, saved", [(QtWidgets.QMessageBox.No, False), (QtWidgets.QMessageBox.Yes, True)])
def test_save_without_neon_token_asks(make_dlg, answer, saved):
    d = make_dlg()
    d._usgs_block.set_value("key")
    d.prompts.answer = answer
    d._save_and_close()
    assert d.prompts.titles() == ["NEON Token Missing"]
    assert (APIKeyManager().get_usgs_key() == "key") is saved
    assert (d.result() == QtWidgets.QDialog.Accepted) is saved

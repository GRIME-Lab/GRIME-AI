#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""plugins.py: drop-in plugins. Finding plugins in the plugins folder (loose files and plugin folders, which file a
folder loads, what is skipped and why), the surfaces a plugin asks for, the plugin_lib version a plugin needs,
building a plugin's widget (.ui file and post methods), opening it in its own window, and per-plugin settings bound
to widgets.

Plugins are small files written into a temporary plugins folder. Runs offscreen.
"""
import json
import os
import sys
import textwrap

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from .dialog_stubs import Prompts  # noqa: E402

import GRIME_AI.plugins as pl  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty plugins folder; sys.path and sys.modules are put back afterwards."""
    root = tmp_path / "GRIME-AI" / "plugins"
    root.mkdir(parents=True)
    monkeypatch.setattr(pl, "PLUGINS_DIR", root)
    path, modules = list(sys.path), dict(sys.modules)
    yield root
    sys.path[:] = path
    for name in [m for m in sys.modules if m not in modules]:
        del sys.modules[name]


WIDGET = """
from PyQt5.QtWidgets import QWidget
class Tab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.called = []
    def wire(self):
        self.called.append("wire")
"""


def plugin(path, meta=None, body=WIDGET):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = textwrap.dedent(body)
    if meta is not None:
        text += f"\nPLUGIN = {meta!r}\n"
    with open(path, "w") as f:
        f.write(text)
    return str(path)


def meta(title="Tab", **kw):
    return {"title": title, "class": "Tab", "api_version": 2, **kw}


def titles(found):
    return [p.title for p in found]


# ----------------------------------------------------------------------------------------------------------------------
# Finding plugins
# ----------------------------------------------------------------------------------------------------------------------
def test_no_plugins_folder(folder, monkeypatch):
    monkeypatch.setattr(pl, "PLUGINS_DIR", folder / "missing")
    assert pl.discover() == []


def test_loose_files_and_folders(folder, capsys):
    plugin(folder / "zeta.py", meta("Zeta"))
    plugin(folder / "alpha" / "alpha.py", meta("Alpha", surface="tools"))
    plugin(folder / "alpha" / "helper.py", None, "X = 1\n")
    plugin(folder / "beta" / "plugin.py", meta("beta", surface=["Tools", "ML"]))
    plugin(folder / "beta" / "other.py", None, "")
    plugin(folder / "gamma" / "only_one.py", meta(None))
    plugin(folder / "delta" / "a.py", meta("A"))
    plugin(folder / "delta" / "b.py", meta("B"))
    (folder / "empty").mkdir()
    plugin(folder / "_private.py", meta("Private"))
    plugin(folder / ".hidden.py", meta("Hidden"))
    plugin(folder / "plugin_lib" / "__init__.py", None, "__version__ = '1.0'\n")
    (folder / "readme.txt").write_text("x")
    found = pl.discover()
    assert titles(found) == ["Alpha", "beta", "only_one", "Zeta"]
    assert found[0].surfaces == ["tools"] and found[1].surfaces == ["tools", "ml"] and found[3].surfaces == ["ml"]
    assert titles(pl.discover(surface="ML")) == ["beta", "only_one", "Zeta"]
    assert titles(pl.discover(surface="tools")) == ["Alpha", "beta"]
    assert "'delta' skipped: several .py files" in capsys.readouterr().out
    assert repr(found[0]) == "<PluginInfo Alpha surfaces=['tools']>" and str(folder) in sys.path


@pytest.mark.parametrize("name, m, body, message", [
    ("plain.py", None, WIDGET, "skipped (no PLUGIN dict)"),
    ("old.py", {"title": "Old", "class": "Tab", "api_version": 9}, WIDGET, "skipped (api_version mismatch)"),
    ("nameless.py", {"title": "X", "api_version": 1}, WIDGET, "skipped (no class named)"),
    ("broken.py", meta("Broken"), "raise RuntimeError('bad plugin')\n", "unavailable: RuntimeError: bad plugin"),
])
def test_plugins_that_are_skipped(folder, capsys, name, m, body, message):
    plugin(folder / name, m, body)
    assert pl.discover() == [] and message in capsys.readouterr().out


@pytest.mark.parametrize("lib, wanted, ok, message", [
    (None, "1.0", False, "needs plugin_lib 1.0, which is not in the plugins folder"),
    ("1.2", "1.10", False, "needs plugin_lib 1.10; 1.2 is installed"),
    ("1.10", "1.2", True, ""),
    ("beta", "1.0", False, "is not readable"),
    ("1.0", None, True, ""),
])
def test_plugin_lib_version(folder, capsys, lib, wanted, ok, message):
    if lib is not None:
        plugin(folder / "plugin_lib" / "__init__.py", None, f"__version__ = {lib!r}\n")
    m = meta("Needs lib")
    if wanted is not None:
        m["plugin_lib"] = wanted
    plugin(folder / "needs.py", m)
    assert (titles(pl.discover()) == ["Needs lib"]) is ok
    assert message in capsys.readouterr().out
    assert pl.library_version() == lib


def test_unreadable_plugin_folder(folder, monkeypatch):
    (folder / "locked").mkdir()
    real = os.listdir
    monkeypatch.setattr(pl.os, "listdir", lambda p: (_ for _ in ()).throw(PermissionError("denied"))
                        if str(p).endswith("locked") else real(p))
    assert pl._folder_main_file(str(folder / "locked"), "locked") is None


# ----------------------------------------------------------------------------------------------------------------------
# Building a plugin
# ----------------------------------------------------------------------------------------------------------------------
def test_load_widget_with_ui_and_post_methods(folder, qapp):
    ui = """<?xml version="1.0" encoding="UTF-8"?>
<ui version="4.0"><class>Tab</class><widget class="QWidget" name="Tab">
<layout class="QVBoxLayout"><item><widget class="QPushButton" name="pushButton_go"/></item></layout>
</widget><resources/><connections/></ui>"""
    plugin(folder / "tab" / "tab.py", meta("Tab", ui="tab.ui", post=["wire"]))
    (folder / "tab" / "tab.ui").write_text(ui)
    parent = QtWidgets.QWidget()
    w = pl.load_widget(pl.discover()[0], parent=parent)
    assert w.parent() is parent and w.called == ["wire"] and isinstance(w.pushButton_go, QtWidgets.QPushButton)


def test_missing_ui_file(folder, qapp):
    plugin(folder / "tab.py", meta("Tab", ui="gone.ui"))
    with pytest.raises(FileNotFoundError, match="UI file not found"):
        pl.load_widget(pl.discover()[0])


def test_plugin_imports_its_own_module(folder, qapp):
    plugin(folder / "gauge" / "gauge.py", meta("Gauge"), WIDGET + "from gauge_helpers import LEVEL\n")
    plugin(folder / "gauge" / "gauge_helpers.py", None, "LEVEL = 3\n")
    w = pl.load_widget(pl.discover()[0])
    assert type(w).__module__ == "grime_plugin__gauge.gauge"
    assert sys.modules["grime_plugin__gauge.gauge_helpers"].LEVEL == 3
    assert "gauge_helpers" not in sys.modules and str(folder / "gauge") not in sys.path


HELPER_USER = WIDGET + """
import helpers
from helpers import NAME
from tools.units import UNIT
import tools.units
def later():
    import helpers as again
    from helpers import NAME as again_name
    return again.NAME, again_name
"""


def test_plugins_with_same_helper_names_keep_their_own(folder, qapp):
    for name, unit in (("north", "ft"), ("south", "m")):
        plugin(folder / name / f"{name}.py", meta(name.title()), HELPER_USER)
        plugin(folder / name / "helpers.py", None, f"NAME = {name!r}\n")
        plugin(folder / name / "tools" / "__init__.py", None, "")
        plugin(folder / name / "tools" / "units.py", None, f"UNIT = {unit!r}\n")
    found = {p.title: p for p in pl.discover()}
    north = sys.modules[type(pl.load_widget(found["North"])).__module__]
    south = sys.modules[type(pl.load_widget(found["South"])).__module__]
    assert (north.NAME, north.helpers.NAME, north.UNIT, north.tools.units.UNIT) == ("north", "north", "ft", "ft")
    assert (south.NAME, south.helpers.NAME, south.UNIT, south.tools.units.UNIT) == ("south", "south", "m", "m")
    assert north.later() == ("north", "north") and south.later() == ("south", "south")   # imports made later
    assert "helpers" not in sys.modules and "tools" not in sys.modules


def test_plugin_helpers_import_their_siblings(folder, qapp):
    plugin(folder / "gauge" / "gauge.py", meta("Gauge"), WIDGET + "from first import VALUE\n")
    plugin(folder / "gauge" / "first.py", None, "from second import VALUE\n")
    plugin(folder / "gauge" / "second.py", None, "VALUE = 7\nimport json\nfrom . import first as relative\n")
    w = pl.load_widget(pl.discover()[0])
    assert sys.modules[type(w).__module__].VALUE == 7
    assert sys.modules["grime_plugin__gauge.second"].json is json


def test_plugin_that_fails_to_load_leaves_nothing_behind(folder, capsys):
    plugin(folder / "broken" / "broken.py", meta("Broken"), "import helpers\n")
    plugin(folder / "broken" / "helpers.py", None, "raise ValueError('bad helper')\n")
    assert pl.discover() == [] and "bad helper" in capsys.readouterr().out
    assert "grime_plugin__broken.broken" not in sys.modules


def test_package_names(folder):
    assert pl.plugin_package_name(str(folder / "water level-2")) == "grime_plugin__water_level_2"
    assert pl.plugin_package_name(str(folder / "gauge") + os.sep) == "grime_plugin__gauge"
    other = folder.parent / "elsewhere" / "gauge"
    pl._plugin_package(str(folder / "gauge"))
    assert pl._plugin_package(str(other)) == "grime_plugin__gauge"
    assert sys.modules["grime_plugin__gauge"].__path__ == [os.path.normpath(str(other))]


def test_open_in_window(folder, qapp):
    plugin(folder / "tab.py", meta("Water Level", size=[400, 300]))
    parent = QtWidgets.QWidget()
    window = pl.open_in_window(pl.discover()[0], parent=parent)
    assert window.windowTitle() == "Water Level" and window.isVisible() and window.size() == QtCore.QSize(400, 300)
    assert parent._plugin_windows == [window] and window.testAttribute(QtCore.Qt.WA_DeleteOnClose)
    window.close()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert parent._plugin_windows == []


def test_open_in_window_sizes(folder, qapp, capsys):
    plugin(folder / "tab.py", meta("Huge", size=[100000, 100000]))
    info = pl.discover()[0]
    w = pl.open_in_window(info)
    screen = QtWidgets.QApplication.primaryScreen().availableGeometry().size()
    assert w.width() <= screen.width() and w.height() <= screen.height()
    w.close()
    info.meta["size"] = ["wide", 3]
    assert pl.meta_size(info) is None and "ignoring an invalid size" in capsys.readouterr().out
    info.meta.pop("size")
    w2 = pl.open_in_window(info)
    assert w2 is not None
    w2.close()


def test_open_in_window_failure(folder, qapp, monkeypatch):
    prompts = Prompts(monkeypatch)
    plugin(folder / "tab.py", {"title": "Bad", "class": "Missing", "api_version": 1})
    assert pl.open_in_window(pl.discover()[0]) is None
    assert prompts.titles() == ["Plugin Failed"] and "AttributeError" in prompts.shown[0][2]


# ----------------------------------------------------------------------------------------------------------------------
# Plugin settings
# ----------------------------------------------------------------------------------------------------------------------
def test_settings_file_and_defaults(folder):
    s = pl.plugin_settings(str(folder / "gauge.py"), defaults={"mode": 1})
    assert s.path == os.path.join(str(folder.parent / "Settings"), "gauge.json") and s == {"mode": 1}
    s["folder"] = "/data"
    assert s.save() and json.loads(open(s.path).read()) == {"mode": 1, "folder": "/data"}
    assert pl.PluginSettings(s.path) == {"mode": 1, "folder": "/data"}
    with open(s.path, "w") as f:
        f.write("[1, 2]")
    assert pl.PluginSettings(s.path, {"a": 1}) == {"a": 1}
    with open(s.path, "w") as f:
        f.write("{bad")
    assert pl.PluginSettings(s.path) == {}


def test_settings_that_cannot_be_saved(folder, capsys):
    (folder / "blocker").write_text("x")
    s = pl.PluginSettings(str(folder / "blocker" / "s.json"))
    assert s.save() is False and "Could not save" in capsys.readouterr().out


def test_settings_folder_fallback(folder, monkeypatch):
    monkeypatch.setattr(pl, "settings_folder", lambda: (_ for _ in ()).throw(RuntimeError("no app")))
    s = pl.plugin_settings(str(folder / "tool" / "tool.py"))
    assert s.path == os.path.join(str(folder / "tool"), "tool.json")


def test_bound_widgets_restore_and_save(folder, qapp):
    path = str(folder.parent / "Settings" / "w.json")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump({"text": "/data", "on": True, "mode": 2, "n": 7, "x": 0.5, "level": 30, "notes": "hi"}, f)
    s = pl.PluginSettings(path)
    edit, check, combo = QtWidgets.QLineEdit(), QtWidgets.QCheckBox(), QtWidgets.QComboBox()
    combo.addItems(["a", "b", "c"])
    spin, dspin, slider = QtWidgets.QSpinBox(), QtWidgets.QDoubleSpinBox(), QtWidgets.QSlider()
    notes = QtWidgets.QPlainTextEdit()
    for w, k in ((edit, "text"), (check, "on"), (combo, "mode"), (spin, "n"), (dspin, "x"), (slider, "level"),
                 (notes, "notes")):
        s.bind(w, k)
    assert (edit.text(), check.isChecked(), combo.currentIndex(), spin.value(), dspin.value(), slider.value(),
            notes.toPlainText()) == ("/data", True, 2, 7, 0.5, 30, "hi")
    edit.setText("/other")
    edit.editingFinished.emit()
    check.setChecked(False)
    combo.setCurrentIndex(0)
    notes.setPlainText("bye")
    stored = json.loads(open(path).read())
    assert (stored["text"], stored["on"], stored["mode"], stored["notes"]) == ("/other", False, 0, "bye")


def test_bound_splitter_and_unsupported_widgets(folder, qapp, capsys):
    s = pl.PluginSettings(str(folder / "s.json"), {"bad": "x"})
    splitter = QtWidgets.QSplitter()
    splitter.addWidget(QtWidgets.QLabel("a"))
    splitter.addWidget(QtWidgets.QLabel("b"))
    s.bind(splitter, "sizes")
    splitter.splitterMoved.emit(10, 1)
    assert "sizes" in s
    s.bind(QtWidgets.QLabel(), "label")
    s.bind(QtWidgets.QSpinBox(), "bad")
    out = capsys.readouterr().out
    assert "No binding for QLabel" in out and "Could not restore 'bad'" in out

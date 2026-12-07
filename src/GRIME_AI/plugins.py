#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugins.py
#
# Discovery and loading of drop-in plugins from <user root>/plugins/, shared by
# the Tools > Plugins menu and the ML Image Processing dialog.
#
# A plugin is either a .py file directly in the plugins folder, or a subfolder
# holding its .py together with its .ui files, data and anything else it needs.
# A folder keeps a plugin's files together, so installing is copying one folder
# and uninstalling is deleting it. In a folder, the plugin's .py is the one named
# like the folder, else plugin.py, else the only .py present.
#
# A plugin in a folder imports its own modules by plain name ("import helpers",
# "from helpers import X"), at load time or later while it runs. Each folder is
# loaded as its own package (plugin_package_name), and those imports are resolved
# inside the folder of the plugin that makes them, so two plugins that both have a
# helpers.py each get their own. Plugin folders are never put on sys.path.
#
# The .py file has a module-level PLUGIN dict:
#     PLUGIN = {
#         "title":   "Image Timestamp Sidecar",   # menu item or tab label
#         "class":   "MyWidgetClass",             # QWidget class in this file
#         "ui":      "my_tab.ui" or None,         # optional, beside the .py
#         "post":    ["wire_connections"],        # methods called on the widget
#         "surface": "tools",                     # "tools", "ml", or both
#         "size":    [1400, 900],                 # optional opening window size
#         "plugin_lib": "1.0",                    # optional minimum plugin_lib version
#         "api_version": 2,
#     }
#
# surface says where the plugin appears:
#     "ml"                 the ML Image Processing tab bar (the default when
#                          the key is missing, so older plugins are unaffected)
#     "tools"              the Tools > Plugins menu, in its own window
#     ["tools", "ml"]      both
#
# Modules are loaded by file path, so a plugin need not be installed; its own
# "from appcore..." imports still resolve. A bad plugin is skipped and logged,
# never taking the application down with it.
#
# Code shared between plugins lives in the plugins folder as one package,
# plugin_lib/, so it is updated with the plugins and never needs an application
# release. The plugins folder is put on sys.path, so any plugin can write
# "from plugin_lib.usgs import load_usgs_key". plugin_lib is not a plugin and is
# never listed. A plugin that needs a given library version says so:
#         "plugin_lib": "1.0",                    # optional minimum version
# and is skipped, with the reason logged, when the installed library is older
# or missing.

import os
import re
import sys
import json
import types
import builtins
import importlib
import importlib.util
import traceback

from PyQt5.QtWidgets import QDialog, QVBoxLayout
from PyQt5.QtCore import Qt
from PyQt5.uic import loadUi

from appcore.app_identity import PLUGINS_DIR

SUPPORTED_API_VERSIONS = (1, 2)
LIBRARY_PACKAGE = "plugin_lib"          # shared plugin code, in the plugins folder; not a plugin
SURFACE_ML = "ml"
SURFACE_TOOLS = "tools"
DEFAULT_SURFACE = SURFACE_ML
PLUGIN_PACKAGE_PREFIX = "grime_plugin__"   # each plugin folder is loaded as the package <prefix><folder name>


class PluginInfo:
    """One discovered plugin: its file, its PLUGIN dict, and where it belongs."""

    def __init__(self, path, meta):
        self.path = path
        self.meta = meta
        self.title = meta.get("title") or os.path.splitext(os.path.basename(path))[0]
        surface = meta.get("surface", DEFAULT_SURFACE)
        self.surfaces = [s.lower() for s in ([surface] if isinstance(surface, str) else list(surface))]

    def __repr__(self):
        return f"<PluginInfo {self.title} surfaces={self.surfaces}>"


def plugins_folder() -> str:
    return str(PLUGINS_DIR)


def discover(surface=None) -> list:
    """
    Plugins in the plugins folder, sorted by title. With a surface, only the
    plugins that asked for it. Nothing is instantiated here, so this is cheap
    enough to call while building a menu.
    """
    folder = plugins_folder()
    found = []
    if not os.path.isdir(folder):
        return found
    _add_library_path(folder)

    for path in _candidate_files(folder):
        name = os.path.relpath(path, folder)
        try:
            meta = _read_plugin_meta(path)
        except Exception as err:
            print(f"[plugins] '{name}' unavailable: {type(err).__name__}: {err}", flush=True)
            traceback.print_exc()
            continue
        if meta is None:
            continue
        info = PluginInfo(path, meta)
        if surface is None or surface.lower() in info.surfaces:
            found.append(info)

    found.sort(key=lambda p: p.title.lower())
    return found


def load_widget(info: PluginInfo, parent=None):
    """
    Build the plugin's widget: import the module, construct its class, load its
    .ui if it has one, and call its post methods. Raises on failure; callers
    decide whether that is fatal (it never is, in the two callers here).
    """
    module = _import_module(info.path)
    meta = info.meta
    widget = getattr(module, meta["class"])(parent)

    ui_rel = meta.get("ui")
    if ui_rel:
        ui_file = os.path.join(os.path.dirname(info.path), ui_rel)
        if not os.path.exists(ui_file):
            raise FileNotFoundError(f"UI file not found: {ui_file}")
        loadUi(ui_file, widget)

    for method in meta.get("post", []):
        getattr(widget, method)()

    return widget


def open_in_window(info: PluginInfo, parent=None):
    """
    Show the plugin in its own resizable, non-modal window and return it, or
    None if the plugin could not be loaded. The window is kept on the parent so
    it is not garbage collected while open.
    """
    try:
        widget = load_widget(info, parent=None)
    except Exception as err:
        print(f"[plugins] '{info.title}' could not be opened: "
              f"{type(err).__name__}: {err}", flush=True)
        traceback.print_exc()
        from PyQt5.QtWidgets import QMessageBox
        QMessageBox.critical(parent, "Plugin Failed",
                             f"{info.title} could not be opened:\n\n"
                             f"{type(err).__name__}: {err}")
        return None

    window = QDialog(parent)
    window.setWindowTitle(info.title)
    window.setWindowFlags(window.windowFlags() | Qt.WindowMinMaxButtonsHint)
    window.setAttribute(Qt.WA_DeleteOnClose, True)
    layout = QVBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(widget)
    # A plugin whose panels are empty until the user loads something has a
    # small size hint, so it can say what it wants to open at. Whatever the
    # source, the window is kept inside the screen it opens on.
    size = meta_size(info) or widget.sizeHint().expandedTo(widget.minimumSizeHint())
    from PyQt5.QtWidgets import QApplication
    screen = QApplication.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry().size()
        size = size.boundedTo(available)
    window.resize(size)

    if parent is not None:
        # Hold a reference so the window survives; drop it when it closes.
        open_windows = getattr(parent, "_plugin_windows", None)
        if open_windows is None:
            open_windows = []
            parent._plugin_windows = open_windows
        open_windows.append(window)
        window.destroyed.connect(lambda _=None: open_windows.remove(window)
                                 if window in open_windows else None)

    window.show()
    return window


def meta_size(info: PluginInfo):
    """The plugin's requested opening size as a QSize, or None."""
    from PyQt5.QtCore import QSize
    size = info.meta.get("size")
    try:
        if size and len(size) == 2:
            return QSize(int(size[0]), int(size[1]))
    except (TypeError, ValueError):
        print(f"[plugins] '{info.title}': ignoring an invalid size {size!r}.")
    return None


# ======================================================================================================================
# Per-plugin settings
# ======================================================================================================================
class PluginSettings(dict):
    """
    A plugin's own settings file, so folder paths and choices come back the next
    time it is opened. One file per plugin, named after it, in the application's
    Settings folder. A missing or damaged file starts empty rather than raising:
    settings are a convenience and must never stop a plugin from opening.

    Widgets can be bound to keys, which is most of what a plugin needs:

        settings = plugin_settings(__file__)
        settings.bind(self._edit_folder, "folder")
        settings.bind(self._combo_mode, "mode")

    A bound widget is filled from the file when it is bound, and writes back
    whenever the user changes it.
    """

    def __init__(self, path, defaults=None):
        super().__init__(defaults or {})
        self.path = path
        self._bound = []
        self.load()

    # ------------------------------------------------------------------------------------------------------------------
    def load(self):
        try:
            with open(self.path, "r") as handle:
                stored = json.load(handle)
            if isinstance(stored, dict):
                self.update(stored)
        except Exception:
            pass          # absent or unreadable: keep the defaults
        return self

    def save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as handle:
                json.dump(dict(self), handle, indent=4)
            return True
        except Exception as err:
            print(f"[plugins] Could not save {self.path}: {err}")
            return False

    # ------------------------------------------------------------------------------------------------------------------
    def bind(self, widget, key, default=None):
        """
        Restore a widget from the file and save it whenever it changes. Handles
        line edits, check boxes, combo boxes, spin boxes, sliders and splitters;
        anything else has to be read and written by the plugin itself.
        """
        setter, getter, signal = _widget_access(widget)
        if setter is None:
            print(f"[plugins] No binding for {type(widget).__name__}; "
                  f"read and write '{key}' directly.")
            return self

        value = self.get(key, default)
        if value is not None:
            try:
                setter(value)
            except Exception as err:
                print(f"[plugins] Could not restore '{key}': {err}")

        def remember(*_):
            self[key] = getter()
            self.save()

        signal.connect(remember)
        self._bound.append((widget, key))
        return self


def _widget_access(widget):
    """(setter, getter, changed signal) for a widget, or (None, None, None)."""
    from PyQt5.QtWidgets import (QLineEdit, QCheckBox, QComboBox, QSpinBox,
                                 QDoubleSpinBox, QSlider, QSplitter, QPlainTextEdit)

    if isinstance(widget, QLineEdit):
        return widget.setText, widget.text, widget.editingFinished
    if isinstance(widget, QCheckBox):
        return widget.setChecked, widget.isChecked, widget.toggled
    if isinstance(widget, QComboBox):
        return widget.setCurrentIndex, widget.currentIndex, widget.currentIndexChanged
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        return widget.setValue, widget.value, widget.valueChanged
    if isinstance(widget, QSlider):
        return widget.setValue, widget.value, widget.valueChanged
    if isinstance(widget, QSplitter):
        return widget.setSizes, widget.sizes, widget.splitterMoved
    if isinstance(widget, QPlainTextEdit):
        return widget.setPlainText, widget.toPlainText, widget.textChanged
    return None, None, None


def settings_folder() -> str:
    """Where plugin settings files live: the application's Settings folder."""
    return os.path.join(os.path.dirname(os.path.normpath(plugins_folder())), "Settings")


def plugin_settings(plugin_file, defaults=None) -> PluginSettings:
    """
    The settings for one plugin, named after its file. Pass __file__ from the
    plugin. Standalone, where there is no application folder, the file sits
    beside the plugin instead.
    """
    name = os.path.splitext(os.path.basename(plugin_file))[0] + ".json"
    try:
        folder = settings_folder()
    except Exception:
        folder = os.path.dirname(os.path.abspath(plugin_file))
    return PluginSettings(os.path.join(folder, name), defaults)


# ======================================================================================================================
# Internals
# ======================================================================================================================
def _candidate_files(folder) -> list:
    """Every plugin .py: loose files in the plugins folder, then one per subfolder."""
    paths = []
    for entry in sorted(os.listdir(folder)):
        if entry.startswith((".", "_")) or entry == LIBRARY_PACKAGE:
            continue
        full = os.path.join(folder, entry)
        if os.path.isfile(full) and entry.endswith(".py"):
            paths.append(full)
        elif os.path.isdir(full):
            main = _folder_main_file(full, entry)
            if main:
                paths.append(main)
    return paths


def _folder_main_file(folder, name):
    """
    The .py to load from a plugin folder: the one named like the folder, then
    plugin.py, then the only .py present. Anything else is ambiguous and skipped,
    so a plugin with several modules names its entry point one of those two ways.
    """
    try:
        scripts = [f for f in sorted(os.listdir(folder))
                   if f.endswith(".py") and not f.startswith(("_", "."))]
    except OSError:
        return None
    if not scripts:
        return None
    for preferred in (f"{name}.py", "plugin.py"):
        if preferred in scripts:
            return os.path.join(folder, preferred)
    if len(scripts) == 1:
        return os.path.join(folder, scripts[0])
    print(f"[plugins] '{name}' skipped: several .py files and none named "
          f"{name}.py or plugin.py.")
    return None


def _add_library_path(folder=None):
    """
    Put the plugins folder on sys.path, so plugins can import plugin_lib. It is
    appended, so nothing in the plugins folder can shadow a module installed with
    the application or Python.
    """
    folder = folder or plugins_folder()
    if folder not in sys.path:
        sys.path.append(folder)


def library_version():
    """The installed plugin_lib version as text, or None when it is missing or unreadable."""
    _add_library_path()
    try:
        import plugin_lib
        return str(plugin_lib.__version__)
    except Exception:
        return None


def _version_tuple(text):
    """'1.2' -> (1, 2); raises ValueError for anything that is not dotted whole numbers."""
    return tuple(int(part) for part in str(text).strip().split("."))


def _library_problem(meta):
    """Why the installed plugin_lib cannot serve this plugin, or None when it can."""
    wanted = meta.get(LIBRARY_PACKAGE)
    if wanted is None:
        return None
    installed = library_version()
    if installed is None:
        return f"needs {LIBRARY_PACKAGE} {wanted}, which is not in the plugins folder"
    try:
        if _version_tuple(installed) < _version_tuple(wanted):
            return f"needs {LIBRARY_PACKAGE} {wanted}; {installed} is installed"
    except ValueError:
        return f"{LIBRARY_PACKAGE} version {installed!r} or wanted version {wanted!r} is not readable"
    return None


def plugin_package_name(folder):
    """The package a plugin folder is loaded as: unique per folder, a valid module name."""
    name = re.sub(r"\W", "_", os.path.basename(os.path.normpath(folder)))
    return PLUGIN_PACKAGE_PREFIX + name


_package_folders = {}       # package name -> plugin folder
_real_import = None


def _plugin_package(folder):
    """Register (once) and return the package name for a plugin folder."""
    package = plugin_package_name(folder)
    folder = os.path.normpath(folder)
    module = sys.modules.get(package)
    if module is None or list(getattr(module, "__path__", [])) != [folder]:
        module = types.ModuleType(package)
        module.__path__ = [folder]
        module.__package__ = package
        module.__file__ = None
        sys.modules[package] = module
    _package_folders[package] = folder
    _install_import_hook()
    return package


def _own_module(folder, top):
    """True when top is a module or package in the plugin's folder."""
    return (os.path.isfile(os.path.join(folder, top + ".py"))
            or os.path.isfile(os.path.join(folder, top, "__init__.py")))


def _plugin_import(name, globals=None, locals=None, fromlist=(), level=0):
    """
    builtins.__import__ while plugins are loaded: an absolute import made by a module of a plugin
    folder, of a module that lives in that folder, is served from the folder's own package.
    Every other import is passed on unchanged.
    """
    if level == 0 and globals and name:
        importer = globals.get("__name__") or ""
        if importer.startswith(PLUGIN_PACKAGE_PREFIX):
            package = importer.split(".", 1)[0]
            folder = _package_folders.get(package)
            top = name.split(".", 1)[0]
            if folder and top != package and _own_module(folder, top):
                module = importlib.import_module(f"{package}.{name}")
                return module if fromlist else sys.modules[f"{package}.{top}"]
    return _real_import(name, globals, locals, fromlist, level)


def _install_import_hook():
    global _real_import
    if _real_import is None:
        _real_import = builtins.__import__
        builtins.__import__ = _plugin_import


def _import_module(path):
    _add_library_path()
    stem = os.path.splitext(os.path.basename(path))[0]
    folder = os.path.dirname(os.path.normpath(path))
    if os.path.normpath(folder) == os.path.normpath(plugins_folder()):
        # A single-file plugin directly in the plugins folder.
        spec = importlib.util.spec_from_file_location(stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)      # executes the plugin file
        return module

    # A plugin in its own folder: loaded inside the folder's package, so its own modules
    # ("import helpers") come from its folder whenever it imports them, never another plugin's.
    package = _plugin_package(folder)
    mod_name = f"{package}.{stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)      # executes the plugin file
    except BaseException:
        sys.modules.pop(mod_name, None)
        raise
    return module


def _read_plugin_meta(path):
    """The plugin's PLUGIN dict, or None when it has none or its API differs."""
    fname = os.path.basename(path)
    module = _import_module(path)
    meta = getattr(module, "PLUGIN", None)
    if not isinstance(meta, dict):
        print(f"[plugins] '{fname}' skipped (no PLUGIN dict).")
        return None
    if meta.get("api_version") not in SUPPORTED_API_VERSIONS:
        print(f"[plugins] '{fname}' skipped (api_version mismatch).")
        return None
    if not meta.get("class"):
        print(f"[plugins] '{fname}' skipped (no class named).")
        return None
    problem = _library_problem(meta)
    if problem:
        print(f"[plugins] '{fname}' skipped ({problem}).")
        return None
    return meta

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugin_lib/settings.py
#
# A plugin's own settings file. Inside the application this is the host's
# plugin_settings (one JSON file per plugin in the Settings folder). Standalone, a
# stand-in with the same behavior writes the file beside the plugin.
#
# name chooses the file name when it should not follow the calling file, for
# example so a merged plugin keeps reading the files its separate plugins wrote:
#     plugin_settings(__file__, name="azmet_plugin")   ->  Settings/azmet_plugin.json

import os
import json


def plugin_settings(plugin_file, defaults=None, name=None):
    """The settings for one plugin; pass __file__ from the plugin."""
    if name:
        plugin_file = os.path.join(os.path.dirname(os.path.abspath(plugin_file)), f"{name}.py")
    try:
        from appcore.plugins import plugin_settings as host_settings
    except ImportError:
        host_settings = None
    if host_settings is not None:
        return host_settings(plugin_file, defaults)
    folder = os.path.dirname(os.path.abspath(plugin_file))
    stem = os.path.splitext(os.path.basename(plugin_file))[0]
    return StandaloneSettings(os.path.join(folder, stem + ".json"), defaults)


class StandaloneSettings(dict):
    """Stand-in for the host's PluginSettings when the application is not present."""

    def __init__(self, path, defaults=None):
        super().__init__(defaults or {})
        self.path = path
        try:
            with open(path, "r") as handle:
                stored = json.load(handle)
            if isinstance(stored, dict):
                self.update(stored)
        except Exception:
            pass

    def save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as handle:
                json.dump(dict(self), handle, indent=4)
            return True
        except Exception as err:
            print(f"[plugin_lib] Could not save {self.path}: {err}")
            return False

    def bind(self, widget, key, default=None):
        from PyQt5.QtWidgets import (QLineEdit, QCheckBox, QComboBox, QSpinBox, QDoubleSpinBox,
                                     QSlider, QSplitter, QPlainTextEdit)
        pairs = {QLineEdit: ("setText", "text", "editingFinished"),
                 QCheckBox: ("setChecked", "isChecked", "toggled"),
                 QComboBox: ("setCurrentIndex", "currentIndex", "currentIndexChanged"),
                 QSpinBox: ("setValue", "value", "valueChanged"),
                 QDoubleSpinBox: ("setValue", "value", "valueChanged"),
                 QSlider: ("setValue", "value", "valueChanged"),
                 QSplitter: ("setSizes", "sizes", "splitterMoved"),
                 QPlainTextEdit: ("setPlainText", "toPlainText", "textChanged")}
        for widget_type, (setter, getter, signal) in pairs.items():
            if isinstance(widget, widget_type):
                value = self.get(key, default)
                if value is not None:
                    try:
                        getattr(widget, setter)(value)
                    except Exception as err:
                        print(f"[plugin_lib] Could not restore '{key}': {err}")
                getattr(widget, signal).connect(
                    lambda *_, w=widget, k=key, g=getter: (self.__setitem__(k, getattr(w, g)()), self.save()))
                return self
        print(f"[plugin_lib] No binding for {type(widget).__name__}; read and write '{key}' directly.")
        return self

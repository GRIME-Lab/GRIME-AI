#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# state_mesonets.py
# EXPERIMENTAL plugin: downloads data from state weather and soil networks, one tab per network.
#
#   network_azmet.py        Arizona AZMet (public API)
#   network_isusm.py        Iowa ISU Soil Moisture Network (IEM download service)
#   network_ks_mesonet.py   Kansas Mesonet (data service)
#   network_ne_mesonet.py   Nebraska MESONET (UNOFFICIAL: internal website endpoints)
#   network_sd_mesonet.py   South Dakota MESONET (UNOFFICIAL: internal website endpoints)
#   network_dialog.py       the dialog AZMet, ISU and Kansas share
#
# A network's tab is built the first time it is shown, so opening the plugin does not
# load five station lists at once, and a network whose service module is missing only
# disables its own tab. Each network keeps the settings file its separate plugin used
# (azmet_plugin.json and so on), so saved stations, dates and folders carry over.
#
# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC

import os
import sys
import importlib
import traceback

if __name__ == "__main__":
    # Standalone, the plugins folder (which holds plugin_lib) is not on the path yet.
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, QEvent
from PyQt5.QtWidgets import QVBoxLayout, QTabWidget, QWidget, QLabel

from plugin_lib.settings import plugin_settings

PLUGIN = {
    "title":       "State Mesonets (EXPERIMENTAL)",
    "class":       "StateMesonetsPlugin",
    "description": "Download Arizona, Iowa, Kansas, Nebraska and South Dakota network data (experimental)",
    "surface":     "tools",
    "size":        [1280, 900],
    "plugin_lib":  "1.0",
    "api_version": 2,
}

# (module, tab label), in the order the tabs appear
NETWORKS = [
    ("network_azmet",      "Arizona AZMet"),
    ("network_isusm",      "Iowa ISU Soil Moisture"),
    ("network_ks_mesonet", "Kansas Mesonet"),
    ("network_ne_mesonet", "Nebraska MESONET (UNOFFICIAL)"),
    ("network_sd_mesonet", "South Dakota MESONET (UNOFFICIAL)"),
]


class StateMesonetsPlugin(QWidget):
    """One tab per network; each tab holds that network's download dialog."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._settings = plugin_settings(__file__)
        self._dialogs = {}                 # tab index -> dialog
        self._watched_window = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._tabs = QTabWidget()
        for _module, label in NETWORKS:
            holder = QWidget()
            QVBoxLayout(holder).setContentsMargins(0, 0, 0, 0)
            self._tabs.addTab(holder, label)
        layout.addWidget(self._tabs)
        last = int(self._settings.get("last_tab", 0) or 0)
        self._tabs.setCurrentIndex(last if 0 <= last < len(NETWORKS) else 0)
        self._tabs.currentChanged.connect(self._on_tab_changed)
        self._on_tab_changed(self._tabs.currentIndex())

    # ------------------------------------------------------------------------------------------------------------------
    def _on_tab_changed(self, index):
        if index < 0:
            return
        self._settings["last_tab"] = index
        self._settings.save()
        if index in self._dialogs:
            return
        module_name, label = NETWORKS[index]
        holder = self._tabs.widget(index)
        try:
            module = importlib.import_module(module_name)
            dialog = module.make_dialog(holder)
            dialog.setWindowFlags(Qt.Widget)
        except Exception as err:
            traceback.print_exc()
            dialog = QLabel(f"{label} could not be opened:\n\n{type(err).__name__}: {err}")
            dialog.setAlignment(Qt.AlignCenter)
            dialog.setWordWrap(True)
        holder.layout().addWidget(dialog)
        self._dialogs[index] = dialog

    # ------------------------------------------------------------------------------------------------------------------
    # The dialogs are embedded as widgets, so closing the plugin window does not reach their
    # closeEvent, which stops running downloads and waits for their threads. The window's
    # close is watched here and passed on to every dialog that was built.
    def showEvent(self, event):
        super().showEvent(event)
        window = self.window()
        if window is not self and window is not self._watched_window:
            window.installEventFilter(self)
            self._watched_window = window

    def eventFilter(self, obj, event):
        if obj is self._watched_window and event.type() == QEvent.Close:
            self.close_dialogs()
        return super().eventFilter(obj, event)

    def closeEvent(self, event):
        self.close_dialogs()            # standalone, this widget is the window
        super().closeEvent(event)

    def close_dialogs(self):
        for dialog in self._dialogs.values():
            if isinstance(dialog, QtWidgets.QDialog):
                dialog.close()


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    widget = StateMesonetsPlugin()
    widget.setWindowTitle(PLUGIN["title"])
    widget.resize(*PLUGIN["size"])
    widget.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

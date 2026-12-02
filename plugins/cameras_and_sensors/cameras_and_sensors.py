#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# cameras_and_sensors.py
#
# Plugin: Cameras and Sensors. Which sensors sit with which cameras, one tab per question:
#
#   USGS Camera Inventory     usgs_camera_inventory.py    HIVIS cameras nationally, the measurements
#                                                         at camera sites, co-located sensors
#   Camera Sensor Links       camera_sensor_links.py      USGS sensors near chosen camera locations,
#                                                         within a radius and along the river,
#                                                         linked to Geoconnex
#   Graph Explorer            graph_explorer.py           SPARQL queries on Geoconnex or any OKN graph;
#                                                         double-click a site in Camera Sensor Links
#                                                         to open it here
#   PhenoCam Flux Inventory   phenocam_flux_inventory.py  PhenoCam cameras co-located with flux towers
#
# The inventory and links tabs are built the first time they are shown, so opening the
# plugin starts only the requests of the tab in front. Each tab keeps the settings file
# its separate plugin used, so saved choices carry over.

import os
import sys
import traceback

if __name__ == "__main__":
    # Standalone, the plugins folder (which holds plugin_lib) is not on the path yet.
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QVBoxLayout, QTabWidget, QWidget, QLabel

from plugin_lib.settings import plugin_settings

PLUGIN = {
    "title":       "Cameras and Sensors",
    "class":       "CamerasAndSensorsPlugin",
    "description": "USGS camera inventory, sensors near cameras, Geoconnex queries, PhenoCam flux co-location",
    "surface":     "tools",
    "size":        [1400, 900],
    "plugin_lib":  "1.0",
    "api_version": 2,
}

TAB_INVENTORY = "USGS Camera Inventory"
TAB_LINKS = "Camera Sensor Links"
TAB_EXPLORER = "Graph Explorer"
TAB_PHENOCAM = "PhenoCam Flux Inventory"
TAB_ORDER = [TAB_INVENTORY, TAB_LINKS, TAB_EXPLORER, TAB_PHENOCAM]


class CamerasAndSensorsPlugin(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._settings = plugin_settings(__file__)
        self._built = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._tabs = QTabWidget()
        for label in TAB_ORDER:
            holder = QWidget()
            QVBoxLayout(holder).setContentsMargins(0, 0, 0, 0)
            self._tabs.addTab(holder, label)
        layout.addWidget(self._tabs)

        # The Graph Explorer makes no requests until asked, so it is built now: Camera Sensor
        # Links sends sites to it.
        self._explorer = self._build(TAB_EXPLORER)

        last = self._settings.get("last_tab", TAB_INVENTORY)
        self._tabs.setCurrentIndex(TAB_ORDER.index(last) if last in TAB_ORDER else 0)
        self._tabs.currentChanged.connect(self._on_tab_changed)
        self._on_tab_changed(self._tabs.currentIndex())

    # ------------------------------------------------------------------------------------------------------------------
    def _make(self, label):
        if label == TAB_INVENTORY:
            from usgs_camera_inventory import CameraSensorInventoryTab
            return CameraSensorInventoryTab()
        if label == TAB_LINKS:
            from camera_sensor_links import CameraSensorLinks
            explorer = self._explorer if isinstance(self._explorer, QWidget) and hasattr(
                self._explorer, "explore_uri") else None
            return CameraSensorLinks(explorer=explorer, show_explorer=self._show_explorer if explorer else None)
        if label == TAB_EXPLORER:
            from graph_explorer import GraphExplorer
            return GraphExplorer()
        if label == TAB_PHENOCAM:
            from phenocam_flux_inventory import PhenoCamFluxInventoryTab
            return PhenoCamFluxInventoryTab()
        raise KeyError(label)

    def _build(self, label):
        if label in self._built:
            return self._built[label]
        try:
            widget = self._make(label)
        except Exception as err:
            traceback.print_exc()
            widget = QLabel(f"{label} could not be opened:\n\n{type(err).__name__}: {err}")
            widget.setAlignment(Qt.AlignCenter)
            widget.setWordWrap(True)
        self._tabs.widget(TAB_ORDER.index(label)).layout().addWidget(widget)
        self._built[label] = widget
        return widget

    def _on_tab_changed(self, index):
        if index < 0:
            return
        label = TAB_ORDER[index]
        self._settings["last_tab"] = label
        self._settings.save()
        self._build(label)

    def _show_explorer(self):
        self._tabs.setCurrentIndex(TAB_ORDER.index(TAB_EXPLORER))


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    widget = CamerasAndSensorsPlugin()
    widget.setWindowTitle(PLUGIN["title"])
    widget.resize(*PLUGIN["size"])
    widget.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

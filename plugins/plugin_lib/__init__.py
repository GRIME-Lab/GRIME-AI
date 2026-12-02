#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugin_lib
#
# Code shared by the plugins, kept in the plugins folder so it is updated with them and
# never needs an application release. The plugin loader puts the plugins folder on
# sys.path and never lists this package as a plugin.
#
# Rules:
#   - Depends on the application only through the stable appcore names below, and
#     degrades to a stand-in when the application is absent, so plugins still run
#     standalone:
#         appcore.plugins.plugin_settings
#         appcore.app_identity.PLUGINS_DIR
#         appcore.dialogs.api_keys.api_key_manager.APIKeyManager
#         appcore's openstreetmap_viewer.OpenStreetMapWidget
#   - Never imports SAGE.
#   - Raise __version__ when a module gains something a plugin relies on. A plugin
#     names the oldest version it works with in its PLUGIN dict ("plugin_lib": "1.0")
#     and the loader skips it, with the reason logged, when this copy is older.
#
# Modules:
#   settings     per-plugin settings file (the host's, or a stand-in)
#   export       file and sheet names, time-zone-free timestamps for Excel
#   qt_helpers   CallWorker, DataFrameModel, SortableTreeItem, the map widget, image decoding
#   geo_time     distances, bounding boxes, UTC parsing and formatting
#   usgs         USGS API key, endpoints, sessions, site IDs, site records, daily values
#   sensor_search  USGS sensors near camera locations (radius, along the river, Geoconnex)
#   ocr          one shared EasyOCR reader and its model folders

__version__ = "1.0"

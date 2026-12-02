#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# network_isusm.py
# State Mesonets: ISU Soil Moisture Network (Iowa State University) minute, hourly and daily data
# from the Iowa Environmental Mesonet (IEM) ISU Soil Moisture download service.
#
# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC

import os
import sys
if __name__ == "__main__":
    # Standalone, the plugins folder (which holds plugin_lib) is not on the path yet.
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5 import QtWidgets

try:
    from appcore.geomaps.ISUSM import ISUSoilMoisture, DATA_TYPES, ISUSM_TIMEZONE, UNITS_TEXT, FLAGS_TEXT
except ImportError:
    from GRIME_AI.geomaps.ISUSM import ISUSoilMoisture, DATA_TYPES, ISUSM_TIMEZONE, UNITS_TEXT, FLAGS_TEXT

from network_dialog import NetworkSpec, NetworkDlg, REQUEST_TIMEOUT_SEC


CHUNK_DAYS_MINUTE = 7       # longest span per request for minute data
CHUNK_DAYS_HOURLY = 366     # longest span per request for hourly data
CHUNK_DAYS_DAILY  = 3660    # longest span per request for daily data
LATEST_DAYS       = 1       # span used by "Most recent"
INCLUDE_QC_FLAGS  = True    # ask IEM for the per-variable QC flag columns


class ISUSoilMoistureSpec(NetworkSpec):
    title = "Iowa ISU Soil Moisture Network (EXPERIMENTAL)"
    settings_name = "isusm_plugin"
    notice_text = ("Uses the Iowa Environmental Mesonet (IEM) ISU Soil Moisture download service. Times are Iowa "
                   "local time (CST/CDT). Each variable has a QC flag column (_f); see the Info sheet for flag "
                   "meanings.")
    source_text = ("ISU Soil Moisture Network, Iowa State University, via the Iowa Environmental Mesonet "
                   "(mesonet.agron.iastate.edu)")
    output_prefix = "ISU_SOIL_MOISTURE"
    data_types = DATA_TYPES
    default_type = "hourly"
    request_delay_sec = 0.8   # pause between requests to IEM
    search_placeholder = "Name, ID, or county"
    date_note = "Minute data starts in 2021. Dates must fall within each station's record (shown on the station card)."
    earliest_column = "archive_begin"
    card_links = True
    chart_prefixes = ("tmpf", "high")
    chart_time_label = "Iowa local time"

    def make_client(self):
        return ISUSoilMoisture(timeout_sec=REQUEST_TIMEOUT_SEC, chunk_days_minute=CHUNK_DAYS_MINUTE,
                               chunk_days_hourly=CHUNK_DAYS_HOURLY, chunk_days_daily=CHUNK_DAYS_DAILY,
                               default_days=LATEST_DAYS, include_qc_flags=INCLUDE_QC_FLAGS)

    def info_time_rows(self):
        return [
            ("timestamp_local", f"Iowa local time ({ISUSM_TIMEZONE}, CST/CDT)"),
            ("timestamp_utc", "UTC"),
            ("units", UNITS_TEXT),
            ("qc_flags", FLAGS_TEXT),
            ("empty_cells", "missing (IEM -99), no sensor at that station, or no record; see download_log.txt"),
        ]

    def search_text(self, r):
        return f"{r['station']} {r['station_id']} {r['county']}"

    def station_card(self, r):
        return (f"<b>{r['station']} ({r['station_id']})</b><br>"
                f"<b>County:</b> {r['county']}<br>"
                f"<b>Elevation:</b> {r['elevation_m']} m<br>"
                f"<b>Status:</b> {'Online' if r['online'] else 'Offline'}<br>"
                f"<b>Data:</b> {r['archive_begin']} to {r['archive_end'] or 'present'}<br>"
                f"<a href=\"{r['station_url']}\">Open IEM station page</a>")


def make_dialog(parent=None, size=None):
    return NetworkDlg(ISUSoilMoistureSpec(), parent, size)


def main(argv=None):
    """Open this network's dialog on its own, outside State Mesonets."""
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    dlg = make_dialog()
    dlg.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

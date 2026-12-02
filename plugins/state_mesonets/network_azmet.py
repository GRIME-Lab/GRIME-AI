#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# network_azmet.py
# State Mesonets: Arizona Meteorological Network (AZMet), from the public AZMet API
# (api.azmet.arizona.edu): 15-minute, hourly, daily, leaf wetness 15-minute and leaf wetness daily.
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
    from appcore.geomaps.AZMET import AZMet, DATA_TYPES, EARLIEST_DATA_DATE, AZMET_TIMEZONE
except ImportError:
    from GRIME_AI.geomaps.AZMET import AZMet, DATA_TYPES, EARLIEST_DATA_DATE, AZMET_TIMEZONE

from network_dialog import NetworkSpec, NetworkDlg, REQUEST_TIMEOUT_SEC


CHUNK_HOURS = 720     # longest span per request for 15-minute and hourly data
CHUNK_DAYS  = 365     # longest span per request for daily data


class AZMetSpec(NetworkSpec):
    title = "Arizona AZMet (EXPERIMENTAL)"
    settings_name = "azmet_plugin"
    notice_text = ("Uses the public AZMet API (api.azmet.arizona.edu). Rows with meta_needs_review = 1 have not "
                   "been reviewed by AZMet and are provisional.")
    source_text = "Arizona Meteorological Network (AZMet), api.azmet.arizona.edu"
    output_prefix = "AZMET"
    data_types = DATA_TYPES
    default_type = "hourly"
    request_delay_sec = 0.5   # pause between requests to the AZMet API
    search_placeholder = "Name, symbol, county, or ID"
    latest_label = "Most recent (API default)"
    date_note = (f"Hourly and daily data from {EARLIEST_DATA_DATE}. 15-minute data covers only the most "
                 "recent period AZMet keeps. Leaf wetness is measured at some stations only.")
    fixed_earliest = EARLIEST_DATA_DATE
    chart_prefixes = ("temp_air",)
    chart_time_label = "Arizona time"

    def make_client(self):
        return AZMet(timeout_sec=REQUEST_TIMEOUT_SEC, chunk_hours=CHUNK_HOURS, chunk_days=CHUNK_DAYS)

    def info_time_rows(self):
        return [
            ("timestamp_local", f"Arizona time ({AZMET_TIMEZONE}, UTC-7, no daylight saving time)"),
            ("timestamp_utc", "UTC"),
            ("hourly_timestamps", "end of each hour; midnight is written as 23:59:59"),
            ("units", "as provided by AZMet, in field-name suffixes (C/F, mm/in, mps/mph); "
                      "see https://azmet.arizona.edu/about"),
            ("empty_cells", "no measurement (AZMet -999/-9999/-99999) or no record; see download_log.txt"),
        ]

    def search_text(self, r):
        return f"{r['station']} {r['symbol']} {r['county']} {r['station_id']}"

    def station_card(self, r):
        return (f"<b>{r['station']} ({r['station_id']}, {r['symbol']})</b><br>"
                f"<b>County:</b> {r['county']}<br>"
                f"<b>Elevation:</b> {r['elev_m']} m ({r['elev_ft']} ft)<br>"
                f"<b>Status:</b> {r['status']}<br>"
                f"<b>Data since:</b> {r['start_date']}")


def make_dialog(parent=None, size=None):
    return NetworkDlg(AZMetSpec(), parent, size)


def main(argv=None):
    """Open this network's dialog on its own, outside State Mesonets."""
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    dlg = make_dialog()
    dlg.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

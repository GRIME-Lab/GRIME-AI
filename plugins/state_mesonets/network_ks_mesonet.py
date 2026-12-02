#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# network_ks_mesonet.py
# State Mesonets: Kansas Mesonet (Kansas State University) 5-minute, hourly and daily data from the
# Kansas Mesonet data service (mesonet.k-state.edu/rest).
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
    from appcore.geomaps.KSMESONET import KSMesonet, DATA_TYPES, KS_TIMEZONE_LABEL, UNITS_TEXT
except ImportError:
    from GRIME_AI.geomaps.KSMESONET import KSMesonet, DATA_TYPES, KS_TIMEZONE_LABEL, UNITS_TEXT

from plugin_lib.export import slug
from network_dialog import NetworkSpec, NetworkDlg, REQUEST_TIMEOUT_SEC


MAX_RECORDS = 3000    # most rows per request; longer ranges are split
LATEST_DAYS = 1       # span used by "Most recent"


class KSMesonetSpec(NetworkSpec):
    title = "Kansas Mesonet (EXPERIMENTAL)"
    settings_name = "ks_mesonet_plugin"
    notice_text = ("Uses the Kansas Mesonet data service (mesonet.k-state.edu). Times are Central Standard Time all "
                   "year (no daylight saving time). Daily values are listed under the day they describe.")
    source_text = "Kansas Mesonet, Kansas State University (mesonet.k-state.edu)"
    output_prefix = "KS_MESONET"
    data_types = DATA_TYPES
    default_type = "hour"
    request_delay_sec = 0.8   # pause between requests to the Kansas Mesonet service
    search_placeholder = "Name, abbreviation, or county"
    date_note = ("Dates must fall within each station's record (shown on the station card). "
                 "Times are Central Standard Time all year.")
    earliest_column = "data_start_day"
    card_links = True
    chart_prefixes = ("TEMP2MAVG", "TEMP2M")
    chart_time_label = "Kansas time (CST)"

    def make_client(self):
        return KSMesonet(timeout_sec=REQUEST_TIMEOUT_SEC, max_records=MAX_RECORDS, default_days=LATEST_DAYS)

    def info_time_rows(self):
        return [
            ("timestamp_local", f"Kansas Mesonet time: {KS_TIMEZONE_LABEL}"),
            ("timestamp_utc", "UTC"),
            ("daily_dates", "date is the day the values describe; timestamp_api is the service's own stamp "
                            "(00:00 of the following day)"),
            ("units", UNITS_TEXT),
            ("empty_cells", "missing (M) or no record; see download_log.txt"),
        ]

    # Kansas station IDs are the station names, so the abbreviation is shown beside them.
    def station_label(self, r):
        return (f"{r['station']} ({r['abbreviation']})"
                if r["abbreviation"] and r["abbreviation"] != r["station"] else r["station"])

    def search_text(self, r):
        return f"{r['station']} {r['abbreviation']} {r['county']}"

    def station_card(self, r):
        def span(t):
            a, b = r.get(f"data_start_{t}"), r.get(f"data_end_{t}")
            return f"{str(a)[:10]} to {str(b)[:10]}" if isinstance(a, str) and a else "none"
        return (f"<b>{r['station']} ({r['abbreviation']})</b><br>"
                f"<b>County:</b> {r['county']}<br>"
                f"<b>Network:</b> {r['network']}<br>"
                f"<b>Elevation:</b> {r['elevation_m']} m<br>"
                f"<b>5-minute:</b> {span('5min')}<br>"
                f"<b>Hourly:</b> {span('hour')}<br>"
                f"<b>Daily:</b> {span('day')}")

    def log_tag(self, st):
        return st.get("abbreviation") or st["station_id"]

    def csv_station_file(self, st):
        return f"{slug(st['station'])}.csv"

    def sheet_label(self, st):
        return st["station"]

    def sheet_label_again(self, st, name):
        return f"{st.get('abbreviation', '')} {name}"

    def plot_label(self, st):
        return st["station"]


def make_dialog(parent=None, size=None):
    return NetworkDlg(KSMesonetSpec(), parent, size)


def main(argv=None):
    """Open this network's dialog on its own, outside State Mesonets."""
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    dlg = make_dialog()
    dlg.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

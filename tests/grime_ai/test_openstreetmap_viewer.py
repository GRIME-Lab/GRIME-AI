#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""geomaps/openstreetmap_viewer.py: the OpenStreetMap map widget. The generated map page and the local server that
returns it (page, watershed tiles and lookups, files), shutting down, operations queued until the map is ready,
the JavaScript each map call sends (popup text and GeoJSON with quotes, backslashes and line breaks, pin colors),
the station pins of each mesonet network, the events coming back from the page, the remembered layer choices,
the watershed tiles and click lookups (USGS answers, rejections and failures), and links opened in the browser.

Runs offscreen. The web view is a stand-in that records the JavaScript it is given (Qt WebEngine is not needed);
the local server is real, and the USGS service is replaced with set answers.
"""
import json
import os
import sys
import types
import urllib.error
import urllib.request

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402

pd = pytest.importorskip("pandas")


class FakeSettings:
    def __init__(self):
        self.attrs = {}

    def setAttribute(self, attr, value):
        self.attrs[attr] = value


class FakePage(QtCore.QObject):
    """Stand-in web page: records the JavaScript run on it."""
    NavigationTypeLinkClicked = 0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.js, self.channel = [], None

    def runJavaScript(self, js):
        self.js.append(js)

    def setWebChannel(self, channel):
        self.channel = channel

    def acceptNavigationRequest(self, url, nav_type, is_main_frame):
        return True


class FakeView(QtWidgets.QWidget):
    """Stand-in web view: keeps its page and the address it was asked to load."""
    loadFinished = QtCore.pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._page, self._settings, self.loaded = FakePage(self), FakeSettings(), []

    def settings(self):
        return self._settings

    def setPage(self, page):
        self._page = page

    def page(self):
        return self._page

    def load(self, url):
        self.loaded.append(url.toString())


def _import_viewer():
    """Import the viewer, with a stand-in Qt WebEngine module when the real one is not installed (or cannot be
    imported after the QApplication exists)."""
    name = "PyQt5.QtWebEngineWidgets"
    try:
        __import__(name)
        stub = None
    except Exception:
        stub = types.ModuleType(name)

        class QWebEngineSettings:
            JavascriptEnabled, LocalStorageEnabled, LocalContentCanAccessFileUrls, \
                LocalContentCanAccessRemoteUrls = range(4)
        stub.QWebEngineView, stub.QWebEnginePage, stub.QWebEngineSettings = FakeView, FakePage, QWebEngineSettings
        sys.modules[name] = stub
    try:
        import GRIME_AI.geomaps.openstreetmap_viewer as module
    finally:
        if stub is not None:
            sys.modules.pop(name, None)
    return module, stub is not None


osm, STUB_WEBENGINE = _import_viewer()
W = osm.OpenStreetMapWidget
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SITE = "https://stations.invalid"


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Timers:
    """QTimer stand-in: single shots are recorded, not run."""
    shots = []

    @classmethod
    def singleShot(cls, ms, fn):
        cls.shots.append((ms, fn))


@pytest.fixture
def layers_file(tmp_path, monkeypatch):
    path = tmp_path / "config" / "map_layers.json"
    monkeypatch.setattr(W, "_overlay_settings_path", lambda self: str(path))
    return path


@pytest.fixture
def make_map(qapp, tmp_path, monkeypatch, layers_file):
    monkeypatch.setattr(osm, "QWebEngineView", FakeView)
    monkeypatch.setattr(osm, "_ExternalLinkPage", FakePage)
    monkeypatch.setattr(osm, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(osm, "QTimer", Timers)
    Timers.shots = []
    made = []

    def make(**kwargs):
        w = W(**kwargs)
        made.append(w)
        return w

    yield make
    for w in made:
        w._cleanup()
        w.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture
def ready_map(make_map):
    w = make_map()
    w._on_loaded(True)
    w.view.page().js.clear()
    return w


def js(w):
    return w.view.page().js[-1]


def get(w, path):
    with NO_PROXY.open(f"http://127.0.0.1:{w._server_port}{path}", timeout=10) as resp:
        return resp.status, resp.headers.get("Content-Type"), resp.read()


# ---------------------------------------------------------------------------------------------------------------------
# The page and the local server
# ---------------------------------------------------------------------------------------------------------------------
def test_page_written_and_loaded(make_map, tmp_path):
    w = make_map(bounds_debounce_ms=250)
    html = (tmp_path / "map.html").read_text(encoding="utf-8")
    assert w.view.loaded == [f"http://127.0.0.1:{w._server_port}/map.html"]
    assert "leaflet.js" in html and "leaflet.markercluster.js" in html and "window.blueIcon" in html
    assert "__" + "DEBOUNCE_MS__" not in html and "var debounceMs = 250;" in html
    assert w.view.settings().attrs and w.view.page().channel is w._channel


def test_server_returns_the_page(make_map, tmp_path):
    w = make_map()
    status, ctype, body = get(w, "/map.html?x=1")
    assert status == 200 and ctype.startswith("text/html") and body == (tmp_path / "map.html").read_bytes()
    os.remove(tmp_path / "map.html")
    with pytest.raises(urllib.error.HTTPError) as err:
        get(w, "/map.html")
    assert err.value.code == 404


def test_server_returns_files(make_map):
    w = make_map()
    status, _, body = get(w, "/geomaps/openstreetmap_viewer.py")
    assert status == 200 and b"class OpenStreetMapWidget" in body


def test_server_watershed_routes(make_map):
    w = make_map()
    w._watershed_tile = lambda query: (200, "image/png", b"PNG" + query["z"][0].encode())
    w._identify_watersheds = lambda query: {"ok": True, "lat": query["lat"][0]}
    assert get(w, "/__watersheds/tile?z=7&x=1&y=2") == (200, "image/png", b"PNG7")
    status, ctype, body = get(w, "/__watersheds/identify?lat=41.5&lng=-96&layers=1")
    assert ctype == "application/json" and json.loads(body) == {"ok": True, "lat": "41.5"}


def test_cancelled_requests_are_not_errors(make_map, capsys):
    w = make_map()
    handler = w._server.RequestHandlerClass.__new__(w._server.RequestHandlerClass)

    def gone(*a):
        raise ConnectionAbortedError("the map cancelled this tile")
    handler.send_response = gone
    handler._reply(200, "image/png", b"x")
    handler.log_message("%s", "quiet")
    try:
        raise ConnectionResetError("closed")
    except ConnectionResetError:
        w._server.handle_error(None, ("127.0.0.1", 1))
    assert capsys.readouterr().err == ""
    try:
        raise ValueError("a real problem")
    except ValueError:
        w._server.handle_error(None, ("127.0.0.1", 1))
    assert "a real problem" in capsys.readouterr().err


def test_cleanup(make_map, tmp_path):
    w = make_map()
    port = w._server_port
    w.close()
    assert w._cleaned_up and w._server is None and not (tmp_path / "map.html").exists()
    with pytest.raises(OSError):
        NO_PROXY.open(f"http://127.0.0.1:{port}/map.html", timeout=2)
    w._cleanup()                                           # second call does nothing


def test_cleanup_releases_the_port(make_map, monkeypatch):
    w = make_map()
    closed = []
    monkeypatch.setattr(w._server, "server_close", lambda: closed.append(1))
    w._cleanup()
    assert closed == [1]


def test_cleanup_survives_a_locked_page_file(make_map, monkeypatch, tmp_path):
    w = make_map()

    def locked(path):
        raise PermissionError("in use")
    monkeypatch.setattr(osm.os, "remove", locked)
    w._cleanup()
    assert (tmp_path / "map.html").exists()


# ---------------------------------------------------------------------------------------------------------------------
# Readiness and queued operations
# ---------------------------------------------------------------------------------------------------------------------
def test_operations_wait_for_the_map(make_map):
    w = make_map(timeout_ms=1234)
    ready = []
    w.mapReady.connect(ready.append)
    w.set_center(41.0, -96.0)
    w.clear_group("USGS")
    assert w.view.page().js == [] and len(w._pending_ops) == 2
    w._on_loaded(True)
    assert len(w.view.page().js) == 2 and w._pending_ops == [] and ready == [True]
    w._on_loaded(True)
    assert ready == [True]
    w.set_center(40.0, -95.0)
    assert len(w.view.page().js) == 3
    assert Timers.shots[0][0] == 1234


def test_failed_load_and_timeout(make_map, capsys):
    w = make_map()
    ready = []
    w.mapReady.connect(ready.append)
    w._on_loaded(False)
    w._on_timeout()
    assert ready == [False, False] and "timed out" in capsys.readouterr().out
    w._on_loaded(True)
    w._on_timeout()
    assert ready == [False, False, True]


def test_console_messages_printed(make_map, capsys):
    w = make_map()
    w._console_logger(2, "boom", 12, "map.html")
    w._console_logger(7, "info", 1, "x")
    out = capsys.readouterr().out
    assert "[JS-ERROR] boom (line 12) source: map.html" in out and "[JS] info" in out


# ---------------------------------------------------------------------------------------------------------------------
# JavaScript sent to the page
# ---------------------------------------------------------------------------------------------------------------------
AWKWARD = "O'Neill \\ Station\nline two \"quoted\""


def test_set_center(ready_map):
    ready_map.set_center(41.5, -96.25, zoom=9, add_marker=True, label=AWKWARD, color="dark-green")
    code = js(ready_map)
    assert "setView([41.5, -96.25], 9)" in code and "if (true)" in code
    assert "window['dark_greenIcon']" in code and f"bindPopup({json.dumps(AWKWARD)})" in code
    ready_map.set_center(1, 2)
    assert "if (false)" in js(ready_map) and 'bindPopup("")' in js(ready_map)


def test_add_pin(ready_map):
    ready_map.add_pin(41.5, -96.25, color="usgs-green", label=AWKWARD, group="USGS")
    code = js(ready_map)
    assert "window['usgs_greenIcon']" in code
    assert code.count(json.dumps(AWKWARD)) == 2                   # duplicate check and popup
    assert 'window.gaCluster("USGS", "USGS", iconVar)' in code and '"USGS|USGS"' in code
    ready_map.add_pin(1, 2)
    code = js(ready_map)
    assert "var target = window.map;" in code and '"Blue Pin: 1, 2"' in code and '"|map"' in code


def test_add_geojson_with_line_breaks(ready_map):
    text = json.dumps({"type": "Point", "coordinates": [1, 2], "name": "it's \\ here"}, indent=2)
    ready_map.add_geojson(text)
    code = js(ready_map)
    assert f"JSON.parse({json.dumps(text)})" in code
    inner = code.split("JSON.parse(", 1)[1].split(");", 1)[0]
    assert "\n" not in inner and json.loads(json.loads(inner))["name"] == "it's \\ here"


def test_marker_layer_calls(ready_map):
    markers = ({"id": "a", "lat": 1, "lng": 2, "tooltip": "<b>A</b>", "color": "red"},)
    ready_map.add_marker_layer("sites", markers, dot={"radius": 4}, group="Watersheds",
                               group_default_visible=False, group_color="#123")
    assert js(ready_map).startswith('window.gaAddMarkerLayer("sites", [{"id": "a"')
    assert js(ready_map).endswith('{"radius": 4}, "Watersheds", false, "#123");')
    ready_map.set_marker_color("sites", 7, "blue")
    assert js(ready_map) == 'window.gaSetMarkerColor("sites", "7", "blue", null);'
    ready_map.clear_marker_layer("sites")
    assert js(ready_map) == 'window.gaClearMarkerLayer("sites");'
    ready_map.enable_box_select(0)
    assert js(ready_map) == "window.gaSetBoxSelect(false);"
    ready_map.enable_bounds_events()
    assert js(ready_map).startswith("window.gaBoundsEnabled = true;")
    ready_map.clear_group("NEON")
    assert js(ready_map) == 'window.gaClearGroup("NEON");'
    ready_map.redraw_watersheds()
    assert "gaWsLayer.redraw()" in js(ready_map)


def test_svg_icon_markers(ready_map):
    ready_map._add_svg_icon_markers("dotIcon", "<svg/>", [[1.0, 2.0, "p"]], size=(30, 30), anchor="center")
    code = js(ready_map)
    assert "iconAnchor: [15, 15]" in code and "var target = window.map;" in code
    assert "data:image/svg+xml;charset=utf-8,%3Csvg/%3E" in code and '"|dotIcon"' in code
    ready_map._add_svg_icon_markers("dotIcon", "<svg/>", [], group="MESONET", cluster="KS")
    assert 'window.gaCluster("MESONET", "KS", icon)' in js(ready_map) and "iconAnchor: [12, 38]" in js(ready_map)


# ---------------------------------------------------------------------------------------------------------------------
# Station pins
# ---------------------------------------------------------------------------------------------------------------------
def markers_sent(w):
    code = js(w)
    return json.loads(code.split("var markers = ", 1)[1].split(";\n", 1)[0])


def test_no_stations_no_pins(ready_map):
    for add in (ready_map.add_sdmesonet_pins, ready_map.add_nemesonet_pins):
        add(None)
        add(pd.DataFrame())
    for add in (ready_map.add_azmet_pins, ready_map.add_kansas_pins, ready_map.add_isusm_pins):
        add(pd.DataFrame(), "<svg/>")
    assert ready_map.view.page().js == []


def test_sd_mesonet_pins(ready_map):
    df = pd.DataFrame([{"station": "Station <North>", "station_url": "north", "lat": 44.3, "lon": -96.8,
                        "county": "A&B", "active": True, "nwsli": None, "elv_ft": float("nan")},
                       {"station": "No position", "lat": "n/a", "lon": -96.0}])
    ready_map.add_sdmesonet_pins(df, group="MESONET")
    assert len(ready_map.view.page().js) == 1
    code = js(ready_map)
    assert "Station &lt;North&gt;</a>" in code and "A&amp;B" in code
    assert "https://climate.sdstate.edu/information/stations/north" in code
    assert "<b>Camera:</b> Active" in code and "NWSLI" not in code and "Elv" not in code
    assert '"MESONET|SD MESONET"' in code


def test_ne_mesonet_pins(ready_map):
    row = {"station": "Station A", "station_url": SITE + "/a", "lat": 41.15, "lon": -96.49,
           "elevation_m": 352.0, "elevation_ft": 1155.0, "has_10m_wind": True, "county": "County A"}
    ready_map.add_nemesonet_pins(pd.DataFrame([row]), icon_svg="<svg/>", group="MESONET")
    (lat, lon, label), = markers_sent(ready_map)
    assert (lat, lon) == (41.15, -96.49) and "352 m (1155 ft)" in label and "<b>10 m Wind:</b> Yes" in label
    assert f'<a href="{SITE}/a"' in label
    ready_map.add_nemesonet_pins(pd.DataFrame([dict(row, station_url="", elevation_ft=None)]))
    code = js(ready_map)
    assert "redIcon" in code and "Elevation" not in code and '"|NE MESONET"' in code


def test_azmet_pins(ready_map):
    rows = [{"station": "Station T", "station_url": SITE + "/t", "lat": 32.28, "lon": -110.94,
             "elev_m": 713, "elev_ft": 2339, "status": "active"},
            {"station": "Station Y", "lat": 32.7, "lon": -114.6}]
    ready_map.add_azmet_pins(pd.DataFrame(rows), "<svg/>", group="MESONET")
    (_, _, first), (_, _, second) = markers_sent(ready_map)
    assert "713.0 m (2339.0 ft)" in first and "Open AZMet station page" in first
    assert "Elevation" not in second and "None" not in second and "nan m" not in second


def test_kansas_pins(ready_map):
    rows = [{"station": "Station M", "abbreviation": "MHK", "lat": 39.2, "lon": -96.6,
             "data_start_5min": "2010-01-01", "data_end_5min": "2026-12-01", "station_url": SITE + "/meta"},
            {"station": "Station C", "lat": 39.4, "lon": -101.0}]
    ready_map.add_kansas_pins(pd.DataFrame(rows), "<svg/>")
    (_, _, first), (_, _, second) = markers_sent(ready_map)
    assert "2010-01-01 to 2026-12-01" in first and "(choose Station M there)" in first
    assert "5-minute" not in second and "Station metadata" not in second
    assert "iconAnchor: [15, 15]" in js(ready_map)


def test_stations_with_gaps_in_the_table(ready_map):
    df = pd.DataFrame([{"station": "Station A", "station_url": SITE + "/a", "lat": 40.0, "lon": -96.0},
                       {"lat": 41.0, "lon": -97.0}])                    # no name, no link: NaN in the table
    ready_map.add_sdmesonet_pins(df)
    assert ">SD Mesonet<" not in js(ready_map) and "<b>Station:</b> SD Mesonet" in js(ready_map)
    ready_map.add_nemesonet_pins(df, icon_svg="<svg/>")
    ready_map.add_azmet_pins(df, "<svg/>")
    ready_map.add_kansas_pins(df, "<svg/>")
    ready_map.add_isusm_pins(df, "<svg/>")
    for code in ready_map.view.page().js[-4:]:
        second = json.loads(code.split("var markers = ", 1)[1].split(";\n", 1)[0])[1][2]
        assert "nan" not in second and "href" not in second


def test_isu_soil_moisture_pins(ready_map):
    rows = [{"station": "Station I", "station_url": SITE + "/i", "lat": 42.0, "lon": -93.6, "online": False,
             "archive_begin": "2001-01-01"}]
    ready_map.add_isusm_pins(pd.DataFrame(rows), "<svg/>")
    (_, _, label), = markers_sent(ready_map)
    assert "<b>Status:</b> Offline" in label and "Open IEM station page" in label and '"iowaCornIcon"' in js(ready_map)


# ---------------------------------------------------------------------------------------------------------------------
# Events from the page and remembered layer choices
# ---------------------------------------------------------------------------------------------------------------------
def test_events_from_the_page(make_map):
    w = make_map()
    got = []
    w.markerClicked.connect(lambda i: got.append(("click", i)))
    w.boundsChanged.connect(lambda *b: got.append(("bounds", b)))
    w.boxSelected.connect(lambda ids: got.append(("box", ids)))
    w._bridge.markerClicked("site-1")
    w._bridge.boundsChanged(40.0, -97.0, 42.0, -95.0)
    w._bridge.boxSelected('["a", "b"]')
    w._bridge.boxSelected("not json")
    assert got == [("click", "site-1"), ("bounds", (40.0, -97.0, 42.0, -95.0)), ("box", ["a", "b"]), ("box", [])]


def test_layer_choices_saved_and_restored(make_map, layers_file):
    w = make_map()
    toggled = []
    w.overlayToggled.connect(lambda n, v: toggled.append((n, v)))
    w._bridge.overlayToggled("NEON", False)
    assert toggled == [("NEON", False)] and json.loads(layers_file.read_text()) == {"NEON": False}
    w2 = make_map()
    assert w2._overlay_visible == {"NEON": False} and 'window.gaOverlayVisible = {"NEON": false};' in w2._event_js()


def test_bad_layer_file_ignored(make_map, layers_file):
    layers_file.parent.mkdir(parents=True)
    layers_file.write_text("[1, 2]")
    assert make_map()._overlay_visible == {}


def test_layer_choice_not_saved(make_map, layers_file, capsys):
    layers_file.parent.parent.mkdir(parents=True, exist_ok=True)
    layers_file.parent.write_text("a file where the folder should be")
    w = make_map()
    toggled = []
    w.overlayToggled.connect(lambda n, v: toggled.append(v))
    w._on_overlay_toggled("USGS", 1)
    assert toggled == [True] and "Map layer choices not saved" in capsys.readouterr().out


def test_real_settings_path(qapp):
    path = W._overlay_settings_path(W.__new__(W))
    assert os.path.basename(path) == W.OVERLAY_SETTINGS_FILE


# ---------------------------------------------------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------------------------------------------------
def test_icon_files(tmp_path):
    for name in ("marker-icon-red.png", "marker-icon-usgs-green.png", "marker-icon-2x-red.png",
                 "marker-shadow.png", "marker-icon-red-shadow.png", "layers.png", "marker-icon-blue.jpg"):
        (tmp_path / name).write_bytes(b"")
    assert W.discover_icon_files(None, str(tmp_path)) == {"red": "marker-icon-red.png",
                                                          "usgs_green": "marker-icon-usgs-green.png"}


def test_icon_folder_missing(tmp_path, capsys):
    assert W.discover_icon_files(None, str(tmp_path / "none")) == {}
    assert "Marker icon folder not found" in capsys.readouterr().out


def test_icon_javascript(make_map, tmp_path, monkeypatch):
    w = make_map()
    icons = tmp_path / "icons"
    icons.mkdir()
    (icons / "marker-icon-red.png").write_bytes(b"")
    code = w._build_icon_js(str(icons), lambda p: "URL/" + os.path.basename(p))
    assert "window.redIcon" in code and "iconUrl: 'URL/marker-icon-red.png'" in code and "shadowUrl: null" in code
    (icons / "marker-shadow.png").write_bytes(b"")
    monkeypatch.setattr(W, "discover_icon_files", lambda self, d: {"red": "marker-icon-red.png",
                                                                   "gone": "marker-icon-gone.png"})
    code = w._build_icon_js(str(icons), lambda p: "URL/" + os.path.basename(p))
    assert "shadowUrl: 'URL/marker-shadow.png'" in code and "goneIcon" not in code


def test_shapefile_path():
    path = W.load_shapefile(None, "states", "us.shp")
    assert path.endswith(os.path.join("resources", "shape_files", "states", "us.shp"))


# ---------------------------------------------------------------------------------------------------------------------
# Watersheds
# ---------------------------------------------------------------------------------------------------------------------
class Reply:
    def __init__(self, body, ctype):
        self._body, self.headers = body, {"Content-Type": ctype}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def plain():
    """A widget object for the watershed helpers, without the Qt parts."""
    return W.__new__(W)


@pytest.mark.parametrize("zoom, ids", [(3, [1]), (4, [1]), (5, [1, 2]), (7, [1, 2, 3]), (9, [1, 2, 3, 4]),
                                       (11, [1, 2, 3, 4, 5]), (18, [1, 2, 3, 4, 5, 6])])
def test_watershed_levels_by_zoom(plain, zoom, ids):
    assert plain._watershed_layer_ids(zoom) == ids


def test_watershed_fetch(plain, monkeypatch):
    seen = []

    def urlopen(req, timeout):
        seen.append((req.full_url, req.get_header("User-agent"), timeout))
        return Reply(b"PNG", "image/png") if "png" in req.full_url else Reply(b"<html>error</html>", "text/html")
    monkeypatch.setattr(osm.urllib.request, "urlopen", urlopen)
    assert plain._ws_fetch({"format": "png"}) == (b"PNG", "")
    assert plain._ws_fetch({"format": "x"}) == (None, "text/html: <html>error</html>")
    assert seen[0][0].startswith(W.WATERSHED_SERVICE_URL + "/export?") and seen[0][1].startswith("GRIME")
    monkeypatch.setattr(osm.urllib.request, "urlopen", lambda req, timeout: Reply(b"", ""))
    assert plain._ws_fetch({}) == (None, "no content type: ")


def test_watershed_tile(plain, capsys):
    calls = []

    def fetch(params):
        calls.append(params)
        return (b"IMG", "") if "layers" in params else (None, "json: style rejected")
    plain._ws_fetch = fetch
    assert plain._watershed_tile({"z": ["2"], "x": ["1"], "y": ["1"]}) == (200, "image/png", b"IMG")
    styled, fallback = calls
    assert json.loads(styled["dynamicLayers"])[0]["drawingInfo"]["renderer"]["symbol"]["outline"]["width"] == 3.0
    assert fallback["layers"] == "show:1" and fallback["bbox"] == "-10018754.171394622,0.0,0.0,10018754.171394622"
    plain._watershed_tile({"z": ["2"], "x": ["0"], "y": ["0"]})
    assert len(calls) == 3                                 # the custom style is not tried again
    assert capsys.readouterr().out.count("rejected the custom watershed line style") == 1


def test_watershed_tile_styled_ok(plain):
    plain._ws_fetch = lambda params: (b"STYLED", "")
    assert plain._watershed_tile({"z": ["12"], "x": ["5"], "y": ["9"]}) == (200, "image/png", b"STYLED")


def test_watershed_tile_unavailable(plain, capsys):
    assert plain._watershed_tile({"z": ["a"]})[0] == 400
    plain._ws_fetch = lambda params: (None, "text/plain: down")
    assert plain._watershed_tile({"z": ["1"], "x": ["0"], "y": ["0"]}) == (502, "image/png", W._BLANK_PNG)

    def offline(params):
        raise OSError("offline")
    plain._ws_fetch = offline
    for _ in range(2):
        assert plain._watershed_tile({"z": ["1"], "x": ["0"], "y": ["0"]})[0] == 502
    out = capsys.readouterr().out
    assert "returned no watershed image" in out and out.count("Watershed tiles unavailable: OSError") == 1


def test_pick():
    attrs = {"HUC_8": "10200101", "Area (Acres)": 5.0, "states": "Null", "name": ""}
    assert W._pick(attrs, "huc8") == "10200101" and W._pick(attrs, "areaacres") == 5.0
    assert W._pick(attrs, "states", "name") == "" and W._pick({}, "x") == ""


def test_watershed_lookup(plain, monkeypatch):
    payload = {"results": [
        {"layerId": 4, "attributes": {"huc8": "10200101", "name": "Middle Platte", "areasqkm": "1234.5",
                                      "states": "NE"}},
        {"layerId": 6, "value": "102001010101", "attributes": {"Name": "Upper Creek"}},
        {"layerId": 99, "layerName": "HUC16", "attributes": {}},
        {"layerId": None, "attributes": None}]}
    seen = []

    def urlopen(req, timeout):
        seen.append(req.full_url)
        return Reply(json.dumps(payload).encode(), "application/json")
    monkeypatch.setattr(osm.urllib.request, "urlopen", urlopen)
    result = plain._identify_watersheds({"lat": ["41.0"], "lng": ["-98.5"], "layers": ["1,4, 6,"]})
    assert result["ok"] and "layers=all%3A1%2C4%2C6" in seen[0] and "geometry=-98.5%2C41.0" in seen[0]
    units = result["units"]
    assert [u["layer_id"] for u in units] == [99, 6, 4, None]
    huc12, huc8 = units[1], units[2]
    assert (huc12["level"], huc12["unit"], huc12["huc"], huc12["name"]) == \
        ("HUC12", "Subwatershed", "102001010101", "Upper Creek")
    assert (huc8["huc"], huc8["area_km2"], huc8["states"]) == ("10200101", "1234.5", "NE")
    assert units[0]["level"] == "HUC16" and units[0]["unit"] == ""


def test_watershed_lookup_problems(plain, monkeypatch, capsys):
    assert plain._identify_watersheds({"lat": ["x"]}) == {"ok": False, "message": "Watershed lookup: bad request."}
    query = {"lat": ["41"], "lng": ["-98"], "layers": ["1"]}

    def offline(req, timeout):
        raise OSError("offline")
    monkeypatch.setattr(osm.urllib.request, "urlopen", offline)
    assert "not reachable" in plain._identify_watersheds(query)["message"]
    for body in ({"error": {"code": 400}}, [1, 2]):
        monkeypatch.setattr(osm.urllib.request, "urlopen",
                            lambda req, timeout, b=body: Reply(json.dumps(b).encode(), "application/json"))
        assert "returned an error" in plain._identify_watersheds(query)["message"]
    monkeypatch.setattr(osm.urllib.request, "urlopen", lambda req, timeout: Reply(b"{}", "application/json"))
    assert plain._identify_watersheds(query) == {"ok": True, "units": []}
    assert "Watershed lookup failed: OSError" in capsys.readouterr().out


def test_watershed_settings_in_the_page(make_map):
    w = make_map()
    code = w._event_js()
    config = json.loads(code.split("window.gaWs = ", 1)[1].split(";\n", 1)[0])
    assert config["layerName"] == "Watersheds" and config["finestByZoom"][-1] == [None, 6]
    assert config["widths"]["1"] == 3.0 and "__" + "WATERSHED_CONFIG__" not in code


# ---------------------------------------------------------------------------------------------------------------------
# Links
# ---------------------------------------------------------------------------------------------------------------------
def test_clicked_links_open_in_the_browser(qapp, monkeypatch):
    opened = []
    monkeypatch.setattr(osm.QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    url = QtCore.QUrl(SITE + "/station")
    link = osm.QWebEnginePage.NavigationTypeLinkClicked
    assert osm._ExternalLinkPage.acceptNavigationRequest(object(), url, link, True) is False
    assert opened == [SITE + "/station"]


@pytest.mark.skipif(not STUB_WEBENGINE, reason="needs the stand-in web page")
def test_other_navigation_stays_in_the_map(qapp):
    page = osm._ExternalLinkPage()
    assert page.acceptNavigationRequest(QtCore.QUrl("http://127.0.0.1/map.html"), 99, True) is True


def test_value_check():
    assert osm._is_value(0) and osm._is_value("x")
    assert not any(osm._is_value(v) for v in ("", None, float("nan")))

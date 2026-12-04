#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""geomaps/ISUSM.py, KSMESONET.py, SDMESONET.py, AZMET.py and NEMESONET.py: station lists, observations, time
zones, missing values, request chunking, parameter checks and camera images for the five weather networks.

Server responses are real ones saved in data/sources and served by replacing each class's fetch method, so no
test uses the network. ISU Soil Moisture: 5 stations, station AEEI4 hourly and daily. Kansas: all station names
and availability, Manhattan hourly for 2026-11-30 and 3 days of daily data. SD: the station list page (131 active,
60 inactive), 48-hour history and dashboard for Aberdeen W (778). AZMet: station list, Tucson (az01) daily and
hourly. NE: 5 stations, station 135 (Merriman 21S) history, soil and wind, and a station page with the camera table.
"""
import datetime as dt
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from GRIME_AI.geomaps import AZMET as az
from GRIME_AI.geomaps import ISUSM as isu
from GRIME_AI.geomaps import KSMESONET as ks
from GRIME_AI.geomaps import NEMESONET as ne
from GRIME_AI.geomaps import SDMESONET as sd

SRC = Path(__file__).parent / "data" / "sources"


def text(name):
    return (SRC / name).read_text(encoding="utf-8")


def serve(obj, method, answer):
    """Replace obj.<method> with a fake that records URLs and returns answer(url) (or the file named answer)."""
    urls = []

    def fake(url, *args, **kwargs):
        urls.append(url)
        return text(answer) if isinstance(answer, str) else answer(url)
    setattr(obj, method, fake)
    return urls


def query(url):
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


# ----------------------------------------------------------------------------------------------------------------------
# ISU Soil Moisture (Iowa Environmental Mesonet)
# ----------------------------------------------------------------------------------------------------------------------
def test_isusm_stations():
    client = isu.ISUSoilMoisture()
    serve(client, "_fetch_text", "isusm_stations.geojson")
    df = client.get_dataframe()
    assert df["station_id"].tolist() == ["AEEI4", "AHDI4", "AHTI4", "AKCI4", "AMFI4"]
    first = df.iloc[0]
    assert (first["station"], first["lat"], bool(first["online"])) == ("Ames - Horticulture ISU-RDF", 42.1067, True)
    assert first["station_url"] == "https://mesonet.agron.iastate.edu/sites/site.php?station=AEEI4&network=ISUSM"


def test_isusm_hourly():
    client = isu.ISUSoilMoisture()
    urls = serve(client, "_fetch_text", "isusm_hourly.csv")
    df = client.get_observations("hourly", "AEEI4", dt.date(2026, 11, 30), dt.date(2026, 11, 30))
    q = query(urls[0])
    assert (q["station"], q["mode"], q["sts"], q["ets"], q["qcflags"]) == (
        "AEEI4", "hourly", "2026-11-30T06:00Z", "2026-12-01T06:00Z", "1")      # local midnight, CST = UTC-6
    assert df.columns[:3].tolist() == ["timestamp_local", "timestamp_utc", "tmpf"]
    assert str(df["timestamp_local"].iloc[0]) == "2026-11-30 00:00:00-06:00"
    assert str(df["timestamp_utc"].iloc[0]) == "2026-11-30 06:00:00+00:00"
    assert df["tmpf"].iloc[0] == pytest.approx(32.333)
    assert df["soil50t"].isna().all()                  # -99 becomes empty
    assert df["precip_f"].iloc[0] == "E" and df["tmpf_f"].iloc[0] == ""     # flags stay text, -99 empty


def test_isusm_daily():
    client = isu.ISUSoilMoisture()
    serve(client, "_fetch_text", "isusm_daily.csv")
    df = client.get_observations("daily", "AEEI4", dt.date(2026, 11, 29), dt.date(2026, 11, 30))
    assert df["date"].tolist() == [dt.date(2026, 11, 29), dt.date(2026, 11, 30)]
    assert df["high"].tolist() == [44.2, 52.4] and df["high_f"].tolist() == ["e", "e"]


def test_isusm_minute_requests_are_chunked():
    client = isu.ISUSoilMoisture(chunk_days_minute=7)
    urls = serve(client, "_fetch_text", "isusm_hourly.csv")
    client.get_observations("minute", "AEEI4", dt.date(2026, 11, 1), dt.date(2026, 11, 20))
    assert [query(u)["sts"][:10] for u in urls] == ["2026-11-01", "2026-11-08", "2026-11-15"]
    assert query(urls[0])["timeres"] == "minute"


def test_isusm_errors():
    client = isu.ISUSoilMoisture()
    with pytest.raises(ValueError, match="not valid"):
        client.get_observations("weekly", "AEEI4")
    serve(client, "_fetch_text", lambda url: "<html>Server busy</html>")
    with pytest.raises(ValueError, match="Unexpected response"):
        client.get_observations("hourly", "AEEI4", dt.date(2026, 11, 30), dt.date(2026, 11, 30))


def test_isusm_empty_response():
    client = isu.ISUSoilMoisture()
    serve(client, "_fetch_text", lambda url: "station,valid,tmpf\n")
    df = client.get_observations("hourly", "AEEI4", dt.date(2026, 11, 30), dt.date(2026, 11, 30))
    assert df.empty and df.columns.tolist() == ["timestamp_local", "timestamp_utc"]


# ----------------------------------------------------------------------------------------------------------------------
# Kansas Mesonet
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def kansas():
    client = ks.KSMesonet()
    client.urls = serve(client, "_fetch_text",
                        lambda url: text("ks_stationactive.csv" if "stationactive" in url else "ks_stationnames.csv"))
    return client


def test_ks_stations_with_availability(kansas):
    df = kansas.get_dataframe()
    assert len(df) == 132
    m = df[df["station"] == "Manhattan"].iloc[0]
    assert (m["station_id"], m["county"], m["abbreviation"], m["lat"]) == ("Manhattan", "Riley", "MTNK1", 39.20857)
    assert (m["data_start_hour"], m["data_start_5min"]) == ("1985-01-01 01:00:00", "2014-01-01 00:10:00")


def test_ks_stations_without_availability(kansas):
    logged = []
    kansas.log_fn = logged.append

    def names_only(url):
        if "stationactive" in url:
            raise OSError("down")
        return text("ks_stationnames.csv")
    serve(kansas, "_fetch_text", names_only)
    df = kansas.get_dataframe()
    assert len(df) == 132 and "data_start_hour" not in df.columns
    assert "availability not loaded" in logged[0]


def test_ks_hourly(kansas):
    urls = serve(kansas, "_fetch_text", "ks_hour.csv")
    df = kansas.get_observations("hour", "Manhattan", dt.date(2026, 11, 30), dt.date(2026, 11, 30))
    q = query(urls[0])
    assert (q["stn"], q["int"], q["t_start"], q["t_end"]) == ("Manhattan", "hour", "20261130000000", "20261130230000")
    assert len(df) == 24 and "STATION" not in df.columns
    assert str(df["timestamp_local"].iloc[0]) == "2026-11-30 00:00:00-06:00"
    assert str(df["timestamp_utc"].iloc[0]) == "2026-11-30 06:00:00+00:00"
    assert df["BATT_DL"].iloc[0] == 12.83 and pd.isna(df["BATT_HTR"].iloc[0])     # "M" becomes empty


def test_ks_daily_dates_shift_back_one_day(kansas):
    urls = serve(kansas, "_fetch_text", "ks_day.csv")
    df = kansas.get_observations("day", "Manhattan", dt.date(2026, 11, 29), dt.date(2026, 12, 1))
    q = query(urls[0])
    assert (q["t_start"], q["t_end"]) == ("20261130000000", "20261202000000")
    assert df["date"].tolist() == [dt.date(2026, 11, 29), dt.date(2026, 11, 30), dt.date(2026, 12, 1)]
    assert str(df["timestamp_api"].iloc[0]) == "2026-11-30 00:00:00"


def test_ks_requests_are_chunked(kansas):
    kansas.max_records = 24
    urls = serve(kansas, "_fetch_text", "ks_hour.csv")
    kansas.get_observations("hour", "Manhattan", dt.date(2026, 11, 28), dt.date(2026, 11, 30))
    assert [(query(u)["t_start"], query(u)["t_end"]) for u in urls] == [
        ("20261128000000", "20261128230000"), ("20261129000000", "20261129230000"),
        ("20261130000000", "20261130230000")]


def test_ks_errors(kansas):
    with pytest.raises(ValueError, match="not valid"):
        kansas.get_observations("week", "Manhattan")
    serve(kansas, "_fetch_text", lambda url: "Error: station not found")
    with pytest.raises(ValueError, match="Unexpected response"):
        kansas.get_observations("hour", "Nowhere", dt.date(2026, 11, 30), dt.date(2026, 11, 30))


# ----------------------------------------------------------------------------------------------------------------------
# South Dakota Mesonet
# ----------------------------------------------------------------------------------------------------------------------
def test_sd_stations():
    client = sd.SDMesonet()
    serve(client, "_fetch_html", "sd_stations.html")
    df = client.get_dataframe()
    assert len(df) == 191 and df["active"].sum() == 131
    first = df.iloc[0].to_dict()
    assert first["station"] == "Aberdeen W" and first["nwsli"] == "AWMS2" and first["status"] == "Active"
    assert first["station_url"] == "https://climate.sdstate.edu/weather/?num=778"
    assert (first["lat"], first["lon"], first["utc_offset"]) == (45.405479, -98.683357, "-6")


def test_sd_station_code_and_timezone():
    assert sd.SDMesonet.station_code("https://climate.sdstate.edu/weather/?num=778") == 778
    assert sd.SDMesonet.station_code("https://climate.sdstate.edu/weather/") is None
    assert sd.SDMesonet.timezone_for("-6") == "America/Chicago"
    assert sd.SDMesonet.timezone_for(" -7 ") == "America/Denver"
    assert sd.SDMesonet.timezone_for("-5") is None


def test_sd_history():
    client = sd.SDMesonet()
    urls = serve(client, "_fetch_html", "sd_history_778.json")
    df = client.get_history(778, "America/Chicago")
    assert urls == ["https://climate.sdstate.edu/history/h.asp?num=778"]
    assert len(df) == 24
    assert {"air_temperature_F", "relative_humidity_pct", "wind_speed_mph", "precipitation_in",
            "solar_radiation_W_m2", "station_pressure_inHg", "snow_depth_in"} <= set(df.columns)
    # The site writes local clock time as if it were UTC
    assert str(df["timestamp_local"].iloc[0]) == "2026-11-30 22:25:00-06:00"
    assert str(df["timestamp_utc"].iloc[0]) == "2026-12-01 04:25:00+00:00"
    assert df.attrs["units"]["air_temperature_F"] == "F" and df.attrs["station_generation"] == 3


def test_sd_column_names():
    assert sd.SDMesonet._column_name("temp", "F") == "air_temperature_F"
    assert sd.SDMesonet._column_name("someNewSeries", "m/s") == "some_new_series_m_s"
    assert sd.SDMesonet._column_name("rh", "") == "relative_humidity"


def test_sd_station_images():
    client = sd.SDMesonet()
    urls = serve(client, "_fetch_html", "sd_dashboard_778.html")
    assert client.get_station_images(778) == [
        {"view": 1, "direction": "Southwest", "still_url": "https://climate.sdstate.edu/pictures/AWMS2/mostrecent1.jpg",
         "timelapse_url": "https://climate.sdstate.edu/pictures/AWMS2/current1.gif"},
        {"view": 2, "direction": "Northeast", "still_url": "https://climate.sdstate.edu/pictures/AWMS2/mostrecent2.jpg",
         "timelapse_url": "https://climate.sdstate.edu/pictures/AWMS2/current2.gif"}]
    assert urls == ["https://climate.sdstate.edu/weather/?num=778"]
    serve(client, "_fetch_html", lambda url: "<html>no cameras</html>")
    assert client.get_station_images(1) == []


def test_sd_page_without_section_headings():
    rows = sd.SDMesonet()._parse_tables("<table><tr><th>Station</th><th>Lat</th><th>Lon</th></tr>"
                                        "<tr><td>A</td><td>44.1</td><td>-100.2</td></tr></table>")
    assert len(rows) == 1 and rows[0]["station"] == "A" and rows[0]["lat"] == 44.1


# ----------------------------------------------------------------------------------------------------------------------
# AZMet
# ----------------------------------------------------------------------------------------------------------------------
def test_az_stations():
    client = az.AZMet()
    serve(client, "_fetch_text", "az_stations.csv")
    df = client.get_dataframe()
    assert len(df) == 35 and az.AZMET_TEST_STATION not in df["station_id"].tolist()
    assert (df["station_id"].iloc[0], df["station"].iloc[0], df["lat"].iloc[0]) == ("az01", "Tucson", 32.2806)
    assert df["station_url"].iloc[0] == "https://azmet.arizona.edu/about/station-metadata/az01"


def test_az_daily():
    client = az.AZMet()
    urls = serve(client, "_fetch_text", "az_daily.json")
    df = client.get_observations("daily", "az01", dt.date(2026, 11, 29), dt.date(2026, 12, 1))
    assert urls == [f"{az.AZMET_API_URL}/daily/az01/2026-11-29T00:00/P2DT0H"]
    assert df["date"].tolist() == [dt.date(2026, 11, 29), dt.date(2026, 11, 30), dt.date(2026, 12, 1)]
    assert pd.api.types.is_numeric_dtype(df["date_doy"]) and df.attrs["api_errors"] == []


def test_az_hourly_keeps_codes_as_text():
    client = az.AZMet()
    urls = serve(client, "_fetch_text", "az_hourly.json")
    df = client.get_observations("hourly", "az01", dt.date(2026, 11, 30), dt.date(2026, 11, 30))
    assert urls == [f"{az.AZMET_API_URL}/hourly/az01/2026-11-30T00:00/PT24H"]
    assert df["date_hour"].tolist() == ["0100", "0200", "0300", "0400", "0500", "0600"]
    assert str(df["timestamp_local"].iloc[0]) == "2026-11-30 01:00:00-07:00"
    assert str(df["timestamp_utc"].iloc[0]) == "2026-11-30 08:00:00+00:00"


def test_az_missing_values_become_empty():
    df = az.AZMet()._to_dataframe("daily", [{"datetime": "2026-11-29", "temp_airC": "-999", "x": "5"},
                                           {"datetime": "2026-11-30", "temp_airC": "12.5", "x": "-99999"}])
    assert pd.isna(df["temp_airC"].iloc[0]) and df["temp_airC"].iloc[1] == 12.5 and pd.isna(df["x"].iloc[1])


def test_az_chunks():
    client = az.AZMet(chunk_hours=48, chunk_days=2)
    assert client._chunks("daily", None, None) == [("*", "*")]
    assert client._chunks("daily", dt.date(2026, 11, 1), dt.date(2026, 11, 5)) == [
        ("2026-11-01T00:00", "P1DT0H"), ("2026-11-03T00:00", "P1DT0H"), ("2026-11-05T00:00", "P0DT0H")]
    assert client._chunks("15min", dt.date(2026, 11, 1), dt.date(2026, 11, 3)) == [
        ("2026-11-01T00:00", "PT48H"), ("2026-11-03T00:00", "PT24H")]


def test_az_errors_and_empty():
    client = az.AZMet()
    with pytest.raises(ValueError, match="not valid"):
        client.get_observations("weekly", "az01")
    serve(client, "_fetch_text", lambda url: json.dumps({"data": [], "errors": ["no data"]}))
    df = client.get_observations("hourly", "az01")
    assert df.empty and df.columns.tolist() == ["timestamp_local", "timestamp_utc"]
    assert df.attrs["api_errors"] == ["no data"]


# ----------------------------------------------------------------------------------------------------------------------
# Nebraska Mesonet
# ----------------------------------------------------------------------------------------------------------------------
def nebraska(answer):
    client = ne.NEMesonet()
    client.calls = []

    def fake(url, params=None):
        client.calls.append((url, dict(params or {})))
        return json.loads(text(answer))
    client._fetch_json = fake
    return client


def test_ne_stations():
    df = nebraska("ne_stations.json").get_dataframe()
    assert len(df) == 5
    first = df.iloc[0]
    assert (first["station_id"], first["station"], first["timezone"]) == (135, "Merriman 21S", "America/Denver")
    assert first["station_url"] == "https://nemesonet.unl.edu/station?station=135"
    assert first["elevation_ft"] == pytest.approx(1098.93 * 3.28084)
    assert first["soil_sensor_depths_in"] == "2, 4, 8, 20, 30, 40" and bool(first["has_10m_wind"])


def test_ne_station_history():
    client = nebraska("ne_history.json")
    df = client.get_station_history(135, "hourly", "yesterday")
    url, params = client.calls[0]
    assert url.endswith("/stations/135/station-history")
    assert params == {"resolution": "hourly", "period": "yesterday", "aggregate": "avg", "start": None, "end": None}
    assert len(df) == 24
    assert str(df["timestamp_utc"].iloc[0]) == "2026-12-02 07:00:00+00:00"
    assert str(df["timestamp_local"].iloc[0]) == "2026-12-02 00:00:00-07:00"
    assert df["temperature"].iloc[0] == pytest.approx(7.1789)
    assert {"solarRadiationRange_low", "solarRadiationRange_high"} <= set(df.columns)
    assert "frostDepth" not in df.columns                     # empty series left out
    assert df.attrs["units"]["temperatureUnit"] == "°C" and df.attrs["request"]["sampleCount"] == 24


def test_ne_soil_history():
    df = nebraska("ne_soil.json").get_soil_history(135, "hourly", "yesterday")
    assert [c for c in df.columns if c.startswith("soil_moisture_")] == [
        "soil_moisture_2in", "soil_moisture_4in", "soil_moisture_8in", "soil_moisture_20in", "soil_moisture_30in",
        "soil_moisture_40in"]
    assert len(df) == 24 and "precipitation" in df.columns
    assert df["soil_moisture_2in"].iloc[0] == 7.9 and df.attrs["depths_in"] == [2, 4, 8, 20, 30, 40]


def test_ne_wind_history_and_rose():
    client = nebraska("ne_wind.json")
    df = client.get_wind_history(135, "hourly", "yesterday")
    assert {"wind", "windRange_low", "windRange_high", "gust"} <= set(df.columns)
    assert df.attrs["request"]["windSource"] == "wind-3m"
    rose = client.get_wind_rose(135, "hourly", "yesterday")
    assert rose.index.tolist()[:4] == ["N", "NNE", "NE", "ENE"] and len(rose) == 16
    assert rose.columns[0] == "< 1 m/s" and rose.iloc[0, 0] == 4.17
    assert rose.attrs["speed_bins"][0] == {"label": "< 1", "from": None, "to": 1}


def test_ne_station_images():
    client = ne.NEMesonet()
    urls = serve(client, "_fetch_text", "ne_station_page.html")
    images = client.get_station_images(135)
    assert urls == ["https://nemesonet.unl.edu/station?station=135"]
    assert len(images) == 104 and images[135] == []
    assert images[34][0] == {"direction": "North", "direction_code": "n",
                             "url": "https://nemesonet.unl.edu/camera_images/stations/live/34-n.webp",
                             "last_modified_utc": "2026-12-04T04:21:47.000000Z"}
    serve(client, "_fetch_text", lambda url: "<html></html>")
    with pytest.raises(ValueError, match="all-station-images"):
        client.get_station_images(135)


@pytest.mark.parametrize("kwargs, message", [
    ({"resolution": "weekly", "period": "today"}, "resolution='weekly' is not valid"),
    ({"resolution": "hourly", "period": "forever"}, "period='forever' is not valid"),
    ({"resolution": "hourly", "period": "today", "aggregate": "median"}, "aggregate='median' is not valid"),
    ({"resolution": "hourly", "period": "last-30-days"}, "not accepted with resolution='hourly'"),
    ({"resolution": "daily", "period": "custom"}, "requires both start and end"),
])
def test_ne_parameter_checks(kwargs, message):
    client = nebraska("ne_history.json")
    with pytest.raises(ValueError, match=message):
        client.get_station_history_raw(135, **kwargs)
    assert client.calls == []


def test_ne_period_rules_can_be_turned_off():
    client = nebraska("ne_history.json")
    client.enforce_period_rules = False
    client.get_station_history_raw(135, "hourly", "last-30-days")
    client.get_station_history_raw(135, "daily", "custom", start="2026-11-01", end="2026-11-30")
    assert client.calls[-1][1]["start"] == "2026-11-01"


@pytest.mark.parametrize("method, extra, message", [
    ("get_soil_history_raw", {"measurement": "soil-salinity"}, "measurement="),
    ("get_wind_history_raw", {"wind_source": "wind-50m"}, "wind_source="),
])
def test_ne_soil_and_wind_checks(method, extra, message):
    client = nebraska("ne_soil.json")
    with pytest.raises(ValueError, match=message):
        getattr(client, method)(135, "hourly", "today", **extra)


def test_ne_fetch_json_drops_empty_params(monkeypatch):
    seen = []

    class Body:
        def read(self):
            return b'{"ok": 1}'
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: seen.append(req.full_url) or Body())
    assert ne.NEMesonet()._fetch_json("https://x.org/api", {"a": 1, "b": None}) == {"ok": 1}
    assert seen == ["https://x.org/api?a=1"]

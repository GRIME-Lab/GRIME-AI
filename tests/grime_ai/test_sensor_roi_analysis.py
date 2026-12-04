#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ROI water area against NWIS sensor parameters: statistics with known answers, the narrative,
sheet names and the Excel report."""
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from GRIME_AI.SensorROIAnalysis import SensorROIAnalysis

STAGE = "Gage height, feet [94479_00065]"
FLOW = "Discharge, cubic feet per second [94480_00060]"
TEMP = "Temperature, water [94481_00010]"


@pytest.fixture
def sra():
    return SensorROIAnalysis()


def feature_frame(n=40, seed=0):
    """Area is exactly linear in stage; discharge is a power law of stage (monotonic, curved);
    temperature is unrelated noise."""
    rng = np.random.default_rng(seed)
    stage = np.linspace(2.0, 6.0, n)
    rng.shuffle(stage)
    times = pd.date_range("2026-07-01 12:00", periods=n, freq="15min")
    return pd.DataFrame({
        "Image Path": [f"C:/img/SITE___{t:%Y-%m-%dT%H-%M-%S}Z.jpg" for t in times],
        "Capture Date": times.strftime("%Y-%m-%d"),
        "Capture Time": times.strftime("%H:%M:%S"),
        "ROI Area Percentage": 10.0 * stage + 5.0,
        "ROI Intensity": 200.0 - 20.0 * stage,
        "Status": "ok",
        STAGE: stage,
        FLOW: 3.0 * stage ** 4,
        TEMP: rng.normal(20, 2, n),
    })


# ----------------------------------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------------------------------
def test_stage_statistics_are_exact_for_a_linear_relationship(sra):
    df = feature_frame()
    st = sra._param_stats(STAGE, df[STAGE], df["ROI Area Percentage"])
    assert st["code"] == "00065" and st["n"] == 40
    assert st["pearson"] == pytest.approx(1.0) and st["spearman"] == pytest.approx(1.0)
    assert st["linear_slope"] == pytest.approx(10.0) and st["linear_r2"] == pytest.approx(1.0)
    assert st["pctile_slope"] > 0
    assert "Sensitivity: 10.00 %-area per unit of stage" in st["assessment"]


def test_discharge_power_law_is_recovered_by_log_log_fit(sra):
    df = feature_frame()
    area = 10.0 * df[STAGE] + 5.0
    st = sra._param_stats(FLOW, df[FLOW], area)
    assert st["spearman"] == pytest.approx(1.0)
    assert st["pearson"] < 0.99
    assert "Spearman" in st["assessment"] and "authoritative for discharge" in st["assessment"]


def test_pure_power_law_exponent(sra):
    v = pd.Series(np.linspace(1, 10, 30))
    st = sra._param_stats("x [1_99999]", v, 2.0 * v ** 0.5)
    assert st["loglog_slope"] == pytest.approx(0.5) and st["loglog_r2"] == pytest.approx(1.0)


@pytest.mark.parametrize("values", [[1.0, 2.0], [1.0, 1.0, 1.0, 1.0], [np.nan] * 5])
def test_insufficient_data(sra, values):
    v = pd.Series(values)
    st = sra._param_stats(STAGE, v, pd.Series(range(len(values)), dtype=float))
    assert st["assessment"].startswith("Insufficient paired data")
    assert np.isnan(st["pearson"])


def test_limb_and_half_correlations_need_ten_pairs(sra):
    v = pd.Series(np.linspace(1, 8, 8))
    st = sra._param_stats(STAGE, v, 3 * v)
    assert np.isnan(st["pearson_rising"]) and np.isnan(st["pearson_low_half"])


def test_saturation_is_narrated():
    s = {"code": "00065", "pearson": 0.6, "spearman": 0.8, "log_pearson": np.nan, "loglog_slope": np.nan,
         "loglog_r2": np.nan, "pearson_low_half": 0.9, "pearson_high_half": 0.2, "pearson_rising": np.nan,
         "pearson_falling": np.nan, "linear_slope": np.nan, "linear_r2": np.nan, "pctile_slope": np.nan}
    text = SensorROIAnalysis._narrative(s)
    assert "nonlinearly related" in text and "saturating" in text


def test_hysteresis_is_narrated_for_discharge_only():
    base = {"pearson": 0.8, "spearman": 0.8, "log_pearson": np.nan, "loglog_slope": np.nan, "loglog_r2": np.nan,
            "pearson_low_half": np.nan, "pearson_high_half": np.nan, "pearson_rising": 0.9,
            "pearson_falling": 0.5, "linear_slope": np.nan, "linear_r2": np.nan, "pctile_slope": np.nan}
    assert "hysteresis" in SensorROIAnalysis._narrative({**base, "code": "00060"})
    assert "hysteresis" not in SensorROIAnalysis._narrative({**base, "code": "00065"})


def test_temperature_note():
    s = {"code": "00010", "pearson": 0.1, "spearman": 0.1, "log_pearson": np.nan, "loglog_slope": np.nan,
         "loglog_r2": np.nan, "pearson_low_half": np.nan, "pearson_high_half": np.nan, "pearson_rising": np.nan,
         "pearson_falling": np.nan, "linear_slope": np.nan, "linear_r2": np.nan, "pctile_slope": np.nan}
    text = SensorROIAnalysis._narrative(s)
    assert "little direct relationship with water temperature" in text and "seasonal" in text


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_timestamps_from_capture_columns_then_sensor_time_then_order():
    df = feature_frame(3)
    assert SensorROIAnalysis._timestamps(df).iloc[1] == pd.Timestamp("2026-07-01 12:15")
    df2 = pd.DataFrame({"Sensor Time (UTC)": ["2026-07-01 12:00:00", "bad"]})
    assert SensorROIAnalysis._timestamps(df2).iloc[0] == pd.Timestamp("2026-07-01 12:00")
    assert list(SensorROIAnalysis._timestamps(pd.DataFrame({"x": [1, 2]}))) == [0, 1]


def test_feature_columns_exclude_sensors_area_and_bookkeeping():
    assert SensorROIAnalysis.feature_columns(feature_frame(), "ROI Area Percentage") == ["ROI Intensity"]


@pytest.mark.parametrize("col, expected", [
    (STAGE, "Gage height, feet 00065"),
    ("Discharge: cubic/feet*second? [94480_00060]", "Discharge cubicfeetsecond 00060"),
    ("A very long parameter description that runs on [1_00010]", "A very long parameter de 00010"),
    ("[94479_00065]", "00065"),
])
def test_sheet_title(col, expected):
    title = SensorROIAnalysis._sheet_title(col, set())
    assert title == expected and len(title) <= 31


def test_sheet_titles_are_unique():
    used = set()
    titles = [SensorROIAnalysis._sheet_title(STAGE, used) for _ in range(3)]
    assert titles == ["Gage height, feet 00065", "Gage height, feet 00065 (2)", "Gage height, feet 00065 (3)"]


# ----------------------------------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------------------------------
def test_write_report_workbook(sra, tmp_path):
    out = sra.write_report(feature_frame(), str(tmp_path / "r.xlsx"))
    wb = load_workbook(out)
    assert wb.sheetnames == ["Assessment", "Gage height, feet 00065", "Discharge, cubic feet pe 00060",
                             "Temperature, water 00010", "ROI Features"]
    ws = wb["Assessment"]
    assert [ws.cell(r, 1).value for r in (2, 3, 4)] == [STAGE, FLOW, TEMP]
    assert ws.cell(2, 4).value == pytest.approx(1.0)
    stage = wb["Gage height, feet 00065"]
    assert [c.value for c in stage[1]][:5] == ["Index", "Timestamp", "ROI Area Percentage", STAGE, "Image Filename"]
    assert stage.cell(2, 2).value == "2026-07-01 12:00:00"          # rows are in time order
    assert stage.cell(2, 5).value == "SITE___2026-07-01T12-00-00Z.jpg"
    assert stage.cell(1, 7).value == "Linear fit: fitted ROI area (%)"
    assert len(stage._charts) == 2
    assert len(wb["Discharge, cubic feet pe 00060"]._charts) == 3
    feat = wb["ROI Features"]
    rows = [[c.value for c in r] for r in feat.iter_rows(min_row=4)]
    assert [r[1] for r in rows] == ["ROI Intensity"] * 3
    assert rows[0][4] == pytest.approx(-1.0)


def test_discharge_matching_stage_is_noted(sra, tmp_path):
    df = feature_frame()
    df[FLOW] = 3.0 * df[STAGE] ** 4
    sra.write_report(df, str(tmp_path / "r.xlsx"))
    text = " ".join(str(c.value) for row in load_workbook(tmp_path / "r.xlsx")["Assessment"].iter_rows()
                    for c in row if c.value)
    assert "discharge adds no independent information beyond stage" in text


def test_write_report_finds_area_column_and_writes_pngs(sra, tmp_path):
    df = feature_frame().rename(columns={"ROI Area Percentage": "Water Area Percentage"})
    sra.write_report(df, str(tmp_path / "r.xlsx"), png_dir=str(tmp_path / "png"))
    names = sorted(p.name for p in (tmp_path / "png").iterdir())
    assert len(names) == 6
    assert any(n.endswith("_overlay.png") for n in names) and any(n.endswith("_normalized.png") for n in names)


def test_write_report_errors(sra, tmp_path):
    with pytest.raises(ValueError, match="not found"):
        sra.write_report(pd.DataFrame({STAGE: [1, 2, 3]}), str(tmp_path / "r.xlsx"))
    with pytest.raises(ValueError, match="No sensor parameter columns"):
        sra.write_report(pd.DataFrame({"ROI Area Percentage": [1, 2, 3]}), str(tmp_path / "r.xlsx"))

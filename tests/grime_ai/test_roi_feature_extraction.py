#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""dialogs/ML_image_processing/roi_feature_extraction.py: settings, capture date from filenames, masked texture
features, the feature row, CSV/XLSX export, sensor columns and segmentation pairs.

All images are small generated images with known values.
"""
import json
import os
import sys
import types

import cv2
import numpy as np
import openpyxl
import pandas as pd
import pytest

import GRIME_AI.dialogs.ML_image_processing.roi_feature_extraction as rfe

GREEN = (0, 200, 0)
BROWN = (30, 60, 120)
ALL_TEXTURES = {"texture": {"gabor": {"enabled": True}, "lbp": {"enabled": True},
                            "wavelet": {"enabled": True}, "fourier": {"enabled": True}}}


def pair(folder, name="site_2025_04_15_125153", mask_rows=slice(10, 40)):
    img = np.zeros((40, 40, 3), np.uint8)
    img[:30] = GREEN
    img[30:] = BROWN
    mask = np.zeros((40, 40), np.uint8)
    mask[mask_rows] = 255
    img_path, mask_path = folder / f"{name}.png", folder / f"{name}_mask.png"
    cv2.imwrite(str(img_path), img)
    cv2.imwrite(str(mask_path), mask)
    return str(img_path), str(mask_path)


# ----------------------------------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------------------------------
def test_merged_settings_overlays_without_changing_defaults():
    s = rfe.merged_settings({"clustering": {"method": "gmm"}, "texture": {"lbp": {"enabled": True}}, "new": 1})
    assert s["clustering"]["method"] == "gmm"
    assert s["clustering"]["kmeans_clusters"] == 3
    assert s["texture"]["lbp"] == {"enabled": True, "points": 8, "radius": 1}
    assert s["new"] == 1
    assert rfe.DEFAULT_SETTINGS["clustering"]["method"] == "kmeans"
    assert rfe.merged_settings(None) == rfe.DEFAULT_SETTINGS


@pytest.mark.parametrize("clustering, kwargs, count, text", [
    ({}, {"clusters": 3, "clustering_method": "kmeans"}, 3, "clusters=3"),
    ({"method": "gmm", "gmm_clusters": 5}, {"clusters": 5, "clustering_method": "gmm"}, 5, "clusters=5"),
    ({"method": "meanshift"}, {"clusters": 3, "clustering_method": "meanshift", "bandwidth": None, "quantile": 0.2},
     3, "auto=True, quantile=0.2"),
    ({"method": "meanshift", "meanshift_auto": False},
     {"clusters": 3, "clustering_method": "meanshift", "bandwidth": 15.0, "quantile": None},
     3, "auto=False, bandwidth=15.0"),
])
def test_clustering_settings(clustering, kwargs, count, text):
    settings = {"clustering": clustering}
    assert rfe.clustering_kwargs(settings) == kwargs
    assert rfe.cluster_count(settings) == count
    assert rfe.clustering_params_text(settings) == text


def test_load_and_save_settings(tmp_path, monkeypatch):
    path = tmp_path / "site_config.json"
    monkeypatch.setattr(rfe, "_settings_path", lambda: str(path))
    assert rfe.load_settings() == rfe.DEFAULT_SETTINGS  # no file yet
    path.write_text(json.dumps({"other_tool": {"x": 1}}))
    rfe.save_settings({"clustering": {"method": "gmm"}})
    saved = json.loads(path.read_text())
    assert saved["other_tool"] == {"x": 1}
    assert rfe.load_settings()["clustering"]["method"] == "gmm"


def test_sister_data_folder_and_sensor_files(tmp_path):
    images = tmp_path / "site" / "images"
    data = tmp_path / "site" / "data"
    images.mkdir(parents=True)
    data.mkdir()
    assert rfe.sister_data_folder(str(images) + os.sep) == str(data)
    for i, name in enumerate(["old.csv", "new.CSV", "raw.txt"]):
        (data / name).write_text("x")
        os.utime(data / name, (1000 + i, 1000 + i))
    assert [os.path.basename(p) for p in rfe.sensor_files_in(str(data))] == ["new.CSV", "old.csv"]
    assert rfe.sensor_files_in(str(tmp_path / "nope")) == []
    assert rfe.sensor_files_in("") == []


# ----------------------------------------------------------------------------------------------------------------------
# Capture date and time from filenames
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, expected", [
    ("MO_Missouri_River_at_Hermann___2022-11-14T20-00-30Z.jpg", ("2022-11-14", "20:00:30")),
    ("sevmveblack29ambinc_2025_04_15_125153.jpg", ("2025-04-15", "12:51:53")),
    ("20210615_123456.jpg", ("2021-06-15", "12:34:56")),
    ("20210615123456.jpg", ("2021-06-15", "12:34:56")),
    ("site_2024_05_10.jpg", ("2024-05-10", "n/a")),
    ("MicksSlide_20220610_Forsberg_814.jpg", ("2022-06-10", "n/a")),
    ("no_date.jpg", ("n/a", "n/a")),
])
def test_extract_datetime_from_path(name, expected):
    assert rfe.extract_datetime_from_path(os.path.join("2020_01_01_000000", name)) == expected


# ----------------------------------------------------------------------------------------------------------------------
# Masked texture features
# ----------------------------------------------------------------------------------------------------------------------
def test_crop_to_mask():
    mask = np.zeros((10, 10), bool)
    mask[2:5, 3:8] = True
    g, m = rfe._crop_to_mask(np.arange(100).reshape(10, 10), mask)
    assert g.shape == m.shape == (3, 5) and g[0, 0] == 23
    assert rfe._crop_to_mask(np.zeros((4, 4)), np.zeros((4, 4), bool)) == (None, None)


def test_masked_glcm_constant_region():
    out = rfe.masked_glcm(np.full((10, 10), 80, np.uint8), np.ones((10, 10), bool), 1)
    assert out["contrast"] == 0 and out["homogeneity"] == 1


def test_masked_glcm_checkerboard_ignores_pixels_outside_mask():
    checker = (np.indices((12, 12)).sum(axis=0) % 2 * 255).astype(np.uint8)
    mask = np.zeros((12, 12), bool)
    mask[2:10, 2:10] = True
    noisy = checker.copy()
    noisy[~mask] = np.random.default_rng(0).integers(0, 256, (~mask).sum())
    out = rfe.masked_glcm(noisy, mask, 1)
    # 0 and 90 degree neighbors differ by 255, 45 and 135 degree neighbors are equal: mean contrast 255^2 / 2
    assert out["contrast"] == pytest.approx(255 ** 2 / 2)
    assert out == rfe.masked_glcm(checker, mask, 1)


def test_masked_features_empty_mask_give_nan():
    gray, empty = np.zeros((8, 8), np.uint8), np.zeros((8, 8), bool)
    assert all(np.isnan(v) for v in rfe.masked_glcm(gray, empty, 1).values())
    assert all(np.isnan(v) for pair_ in rfe.masked_gabor(gray, empty, [0.1]).values() for v in pair_)
    assert all(np.isnan(v) for v in rfe.masked_lbp(gray, empty, 8, 1))
    assert all(np.isnan(v) for v in rfe.masked_wavelet(gray, empty, "db1", 2).values())
    assert all(np.isnan(v) for v in rfe.masked_fourier(gray, empty, 5))


def test_masked_gabor_returns_mean_and_variance_per_frequency():
    rng = np.random.default_rng(1)
    out = rfe.masked_gabor(rng.integers(0, 256, (20, 20)).astype(np.uint8), np.ones((20, 20), bool), [0.1, 0.3])
    assert set(out) == {0.1, 0.3}
    assert all(np.isfinite(v) and v >= 0 for pair_ in out.values() for v in pair_)


def test_masked_lbp_is_a_density():
    rng = np.random.default_rng(3)
    hist = rfe.masked_lbp(rng.integers(0, 256, (12, 12)).astype(np.uint8), np.ones((12, 12), bool), 8, 1)
    assert len(hist) == 10 and sum(hist) == pytest.approx(1.0)


def test_masked_lbp_flat_region_uses_real_neighbors():
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True
    hist = rfe.masked_lbp(np.full((20, 20), 50, np.uint8), mask, 8, 1)
    assert hist[8] == 1.0  # every neighbor equals the center: uniform code P


def test_masked_wavelet_constant_region_has_no_detail():
    out = rfe.masked_wavelet(np.full((16, 16), 50, np.uint8), np.ones((16, 16), bool), "db1", 2)
    assert set(out) == {(lvl, b) for lvl in (1, 2) for b in ("cH", "cV", "cD")}
    assert all(v == 0 for v in out.values())


def test_masked_fourier_length_and_tiny_region():
    rng = np.random.default_rng(2)
    assert len(rfe.masked_fourier(rng.integers(0, 256, (16, 16)), np.ones((16, 16), bool), 6)) == 6
    one_row = np.zeros((8, 8), bool)
    one_row[3] = True
    assert all(np.isnan(v) for v in rfe.masked_fourier(np.zeros((8, 8)), one_row, 4))


# ----------------------------------------------------------------------------------------------------------------------
# Header and feature row
# ----------------------------------------------------------------------------------------------------------------------
def test_edge_strength_column():
    assert "ROI Edge Strength" in rfe.BASE_COLUMNS and "ROI Texture" not in rfe.BASE_COLUMNS


def test_texture_features_only_enabled_methods():
    gray = np.random.default_rng(1).integers(0, 255, (40, 40)).astype(np.uint8)
    mask = np.zeros((40, 40), bool)
    mask[5:35, 5:35] = True
    assert list(rfe.texture_features(gray, mask)) == ["glcm"]
    every = rfe.merged_settings(ALL_TEXTURES)
    every["texture"]["glcm"]["enabled"] = True
    tex = rfe.texture_features(gray, mask, every)
    assert list(tex) == ["glcm", "gabor", "lbp", "wavelet", "fourier"]
    assert tex["lbp"] == rfe.masked_lbp(gray, mask, 8, 1)
    assert set(tex["gabor"]) == {0.1, 0.3} and (2, "cD") in tex["wavelet"]
    assert len(tex["fourier"]) == every["texture"]["fourier"]["rings"]
    none = rfe.merged_settings({"texture": {"glcm": {"enabled": False}}})
    assert rfe.texture_features(gray, mask, none) == {}


def test_header_default_and_all_textures():
    default = rfe.RoiFeatureExtractor().header()
    assert default[:len(rfe.BASE_COLUMNS)] == rfe.BASE_COLUMNS
    assert default[-1] == "Status"
    assert len(default) == len(rfe.BASE_COLUMNS) + 18 + 1  # 3 clusters x (HSV + RGB)

    full = rfe.RoiFeatureExtractor(ALL_TEXTURES).header()
    assert len(full) == len(default) + 4 + 10 + 6 + rfe.DEFAULT_RADIAL_RINGS
    assert "Gabor f=0.3 Var" in full and "LBP Bin 9" in full and "Wavelet L2 cD Var" in full


def test_compute_row_ok(tmp_path):
    ex = rfe.RoiFeatureExtractor(dict(ALL_TEXTURES, clustering={"kmeans_clusters": 2}))
    img, mask = pair(tmp_path)
    row = dict(zip(ex.header(), ex.compute_row(img, mask)))
    assert len(row) == len(ex.header())
    assert row["Status"] == "OK"
    assert (row["Capture Date"], row["Capture Time"]) == ("2025-04-15", "12:51:53")
    assert (row["ROI Pixel Count"], row["Image Total Pixels"], row["ROI Area Percentage"]) == \
           ("1200.00", "1600.00", "75.00")
    assert row["Clustering Params"] == "clusters=2"
    rgb = [float(row[f"Cluster 1 {c}"]) for c in "RGB"]
    assert rgb == pytest.approx(GREEN[::-1], abs=2)
    assert all(row[c] != "" for c in ex.header())


def test_compute_row_pads_missing_clusters(tmp_path):
    ex = rfe.RoiFeatureExtractor({"clustering": {"method": "meanshift", "kmeans_clusters": 4}})
    row = dict(zip(ex.header(), ex.compute_row(*pair(tmp_path))))
    assert row["Status"] == "OK"
    assert row["Cluster 2 H"] != "" and row["Cluster 3 H"] == row["Cluster 4 B"] == ""


@pytest.mark.parametrize("case, reason", [
    ("no_mask", "Failed: No mask for this image"),
    ("missing_mask", "Failed: No mask for this image"),
    ("empty_mask", "Failed: Mask is empty"),
    ("bad_mask", "Failed: Mask could not be read"),
    ("missing_image", "Failed: Image file not found"),
])
def test_compute_row_failures(tmp_path, case, reason):
    img, mask = pair(tmp_path)
    if case == "no_mask":
        mask = None
    elif case == "missing_mask":
        mask = str(tmp_path / "gone.png")
    elif case == "empty_mask":
        cv2.imwrite(mask, np.zeros((40, 40), np.uint8))
    elif case == "bad_mask":
        open(mask, "wb").write(b"broken")
    else:
        os.remove(img)
    ex = rfe.RoiFeatureExtractor()
    row = ex.compute_row(img, mask)
    assert len(row) == len(ex.header())
    assert row[-1].startswith(reason)
    assert row[0] == img and row[1] == (mask or "")
    assert all(v == "" for v in row[6:-1])


# ----------------------------------------------------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------------------------------------------------
def test_export_pairs_csv_and_xlsx(tmp_path):
    good = pair(tmp_path, "a_2025_04_15_125153")
    bad = (good[0], None)
    progress = []
    out = rfe.export_pairs([good, bad], str(tmp_path / "out"), prefix="run",
                           progress_callback=lambda d, t: progress.append((d, t)))
    assert (out["rows_ok"], out["rows_failed"], out["cancelled"]) == (1, 1, False)
    assert progress == [(1, 2), (2, 2)]
    df = pd.read_csv(out["csv_path"])
    assert list(df.columns) == out["header"] and len(df) == 2
    assert os.path.basename(out["csv_path"]) == "run_roi_features.csv"

    ws = openpyxl.load_workbook(out["xlsx_path"]).active
    header = [c.value for c in ws[1]]
    image_cell = ws.cell(row=2, column=header.index("Image Path") + 1)
    assert image_cell.value == "a_2025_04_15_125153.png" and image_cell.hyperlink.target == good[0]
    assert ws.cell(row=2, column=header.index("ROI Pixel Count") + 1).value == 1200.0
    assert ws.cell(row=2, column=header.index("Capture Date") + 1).value == "2025-04-15"


def test_export_pairs_cancel_and_no_excel(tmp_path):
    p = pair(tmp_path)
    out = rfe.export_pairs([p, p, p], str(tmp_path / "out"), {"output": {"excel": False}}, prefix="r",
                           cancel_callback=iter([False, True]).__next__)
    assert out["cancelled"] is True and out["rows_ok"] == 1 and out["xlsx_path"] is None
    assert len(pd.read_csv(out["csv_path"])) == 1


def test_export_datasets_combines_datasets(tmp_path):
    a = pair(tmp_path, "a_2025_04_15_125153")
    b = pair(tmp_path, "b_2025_04_15_125213")
    out = rfe.export_datasets([([a], ""), ([b, (b[0], None)], None)], str(tmp_path / "out"), prefix="r")
    assert (out["rows_ok"], out["rows_failed"]) == (2, 1)
    assert out["sensor_columns"] == []
    assert len(pd.read_csv(out["csv_path"])) == 3 and os.path.exists(out["xlsx_path"])


def test_export_datasets_cancel_before_any_row(tmp_path):
    out = rfe.export_datasets([([pair(tmp_path)], None)], str(tmp_path / "out"), prefix="r",
                              cancel_callback=lambda: True)
    assert out["cancelled"] and out["rows"] == [] and out["xlsx_path"] is None


@pytest.fixture
def fake_correlator(monkeypatch):
    class SensorImageCorrelator:
        def sensor_values_for_images(self, image_paths, sensor_file, tolerance_minutes=None):
            SensorImageCorrelator.tolerance = tolerance_minutes
            return pd.DataFrame({"Discharge (ft3/s)": [100.0 + i for i in range(len(image_paths))]})

    module = types.ModuleType("appcore.SensorImageCorrelator")
    module.SensorImageCorrelator = SensorImageCorrelator
    monkeypatch.setitem(sys.modules, "appcore.SensorImageCorrelator", module)
    return SensorImageCorrelator


def test_export_datasets_adds_sensor_columns(tmp_path, fake_correlator):
    sensor = tmp_path / "nwis.csv"
    sensor.write_text("x")
    out = rfe.export_datasets([([pair(tmp_path)], str(sensor))], str(tmp_path / "out"),
                              {"sensor": {"tolerance_minutes": 15}}, prefix="r")
    assert out["sensor_columns"] == ["Discharge (ft3/s)"]
    assert fake_correlator.tolerance == 15
    assert pd.read_csv(out["csv_path"])["Discharge (ft3/s)"].tolist() == [100.0]


def test_with_sensor_columns_failure_returns_rows_unchanged(tmp_path, monkeypatch):
    module = types.ModuleType("appcore.SensorImageCorrelator")
    monkeypatch.setitem(sys.modules, "appcore.SensorImageCorrelator", module)  # no class: import fails
    sensor = tmp_path / "nwis.csv"
    sensor.write_text("x")
    df = pd.DataFrame({"Image Path": ["a.jpg"]})
    assert rfe._with_sensor_columns(df, str(sensor), rfe.merged_settings()) is df


# ----------------------------------------------------------------------------------------------------------------------
# segmentation_pairs
# ----------------------------------------------------------------------------------------------------------------------
def test_segmentation_pairs(tmp_path):
    images, out1, out2 = tmp_path / "in", tmp_path / "o1", tmp_path / "o2"
    for d in (images, out1, out2):
        d.mkdir()
    for name in ("a.jpg", "b.PNG", "c.jpeg", "a_mask.png", "a_overlay.jpg", "notes.txt"):
        (images / name).write_bytes(b"x")
    (out1 / "a_mask.png").write_bytes(b"x")
    (out2 / "b_mask.png").write_bytes(b"x")

    pairs = rfe.segmentation_pairs(str(images), [str(out1), str(out2)])
    assert [(os.path.basename(i), m and os.path.relpath(m, tmp_path)) for i, m in pairs] == [
        ("a.jpg", os.path.join("o1", "a_mask.png")), ("b.PNG", os.path.join("o2", "b_mask.png")), ("c.jpeg", None)]
    assert len(rfe.segmentation_pairs(str(images), str(out1), include_missing=False)) == 1
    assert [os.path.basename(i) for i, _ in rfe.segmentation_pairs(str(images), str(out1), {"c.jpeg"})] == ["c.jpeg"]

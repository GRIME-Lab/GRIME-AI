#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Oct 29, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Greenness edge-case test images: the generator's files and expected values, checked against get_greenness."""
import os

import numpy as np
import openpyxl
import pytest
from PIL import Image

from GRIME_AI.GreenImageGenerator import GreenImageGenerator
from GRIME_AI.vegetation_indices import GreennessIndex, Vegetation_Indices

EXPECTED_CASES = {
    "rgb_reference": ("RGB", 3), "rgba_4channel": ("RGBA", 4), "grayscale_1channel": ("L", 1),
    "single_row": ("RGB", 3), "single_column": ("RGB", 3), "all_black": ("RGB", 3),
    "zero_red": ("RGB", 3), "zero_red_and_green": ("RGB", 3),
}


@pytest.fixture(scope="module")
def edge_cases(tmp_path_factory):
    """Generate the edge-case images once; return (folder, list of spreadsheet rows as dicts)."""
    out = tmp_path_factory.mktemp("green_images")
    gen = GreenImageGenerator(out_dir=str(out), width=64, height=48)
    gen.generate_edge_case_images()
    folder = out / "edge_cases"
    xlsx = [f for f in os.listdir(folder) if f.endswith(".xlsx")]
    assert len(xlsx) == 1
    rows = list(openpyxl.load_workbook(folder / xlsx[0]).active.iter_rows(values_only=True))
    return folder, [dict(zip(rows[0], r)) for r in rows[1:]]


def test_every_case_is_generated(edge_cases):
    folder, rows = edge_cases
    assert {r["case"] for r in rows} == set(EXPECTED_CASES)
    for r in rows:
        assert (folder / r["filename"]).is_file()
        assert r["filename"].endswith(".png")


def test_image_modes_and_sizes(edge_cases):
    folder, rows = edge_cases
    for r in rows:
        img = Image.open(folder / r["filename"])
        mode, channels = EXPECTED_CASES[r["case"]]
        assert (img.mode, len(img.getbands())) == (mode, channels) == (r["PIL_mode"], r["channels"])
        assert img.size == (r["width"], r["height"])
    sizes = {r["case"]: (r["width"], r["height"]) for r in rows}
    assert sizes["single_row"][1] == 1 and sizes["single_column"][0] == 1


def test_expected_values_match_get_greenness(edge_cases):
    """The spreadsheet's expected GCC, NDVI and RGI equal what GRIME AI computes from each image."""
    folder, rows = edge_cases
    vi = Vegetation_Indices()
    for r in rows:
        image = np.array(Image.open(folder / r["filename"]))
        for name, column in ((Vegetation_Indices.GCC, "expected_GCC"),
                             (Vegetation_Indices.NDVI, "expected_NDVI"),
                             (Vegetation_Indices.RGI, "expected_RGI")):
            got = vi.get_greenness(GreennessIndex(name), image).get_value()
            assert got == pytest.approx(r[column], abs=1e-4), f"{r['case']} {name}"


def test_reference_color_detects_red_blue_swap():
    """Red and blue differ in the reference color, so reading it in BGR order changes NDVI and RGI."""
    r, g, b = GreenImageGenerator.EDGE_REFERENCE_RGB
    assert r != b
    assert GreenImageGenerator.expected_indices((r, g, b))[1:] != GreenImageGenerator.expected_indices((b, g, r))[1:]


@pytest.mark.parametrize("rgb, expected", [
    (None, (-999.0, -999.0, -999.0)),
    ((0, 0, 0), (0.0, -999.0, -999.0)),
    ((0, 255, 0), (1.0, 1.0, -999.0)),
    ((40, 100, 60), (0.5, 0.4286, 2.5)),
])
def test_expected_indices(rgb, expected):
    assert GreenImageGenerator.expected_indices(rgb) == pytest.approx(expected)


# ----------------------------------------------------------------------------------------------------------------------
# Solid, splotch and mask images
# ----------------------------------------------------------------------------------------------------------------------
def small_generator(tmp_path, **kw):
    args = dict(out_dir=str(tmp_path), width=64, height=64, num_splotch=2, splotch_rad=(4, 8), noise_amplitude=10)
    args.update(kw)
    g = GreenImageGenerator(**args)
    g.make_dirs()
    return g


def sheet_rows(folder):
    xlsx = [f for f in os.listdir(folder) if f.endswith(".xlsx")]
    assert len(xlsx) == 1
    rows = list(openpyxl.load_workbook(os.path.join(folder, xlsx[0])).active.iter_rows(values_only=True))
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def test_helpers():
    assert GreenImageGenerator.hsv_to_rgb8(120, 1.0, 1.0) == (0, 255, 0)
    from datetime import datetime
    assert GreenImageGenerator.timestamp_suffix(datetime(2026, 7, 1, 12, 0), 75) == "_2026_07_01_131500"


def test_make_dirs(tmp_path):
    small_generator(tmp_path)
    assert sorted(os.listdir(tmp_path)) == ["edge_cases", "masks", "solids", "splotches"]


def test_flat_solids(tmp_path):
    g = small_generator(tmp_path)
    g.generate_solid_images("flat")
    folder = os.path.join(g.solid_dir, "flat")
    rows = sheet_rows(folder)
    assert len(rows) == 65 and len([f for f in os.listdir(folder) if f.endswith(".jpg")]) == 65
    first = rows[0]
    assert first["base_RGB"] == "(0, 255, 0)" and first["GCC"] == 1.0 and first["ExG"] == 510
    img = np.asarray(Image.open(os.path.join(folder, rows[5]["filename"])))
    base = eval(rows[5]["base_RGB"])
    assert np.abs(img.astype(int) - base).max() <= 2          # JPEG at quality 100 stays within 2 levels
    from GRIME_AI.GreenImageGenerator import TEST_IMAGE_PREFIX
    assert all(r["filename"].startswith(TEST_IMAGE_PREFIX + "_") for r in rows)


def test_textured_solids_report_measured_color(tmp_path):
    g = small_generator(tmp_path)
    g.generate_solid_images("textured")
    rows = sheet_rows(os.path.join(g.solid_dir, "textured"))
    stds = [eval(r["std_RGB"]) for r in rows]
    assert all(max(s) > 0 for s in stds[1:])                 # texture gives every image some spread
    r = rows[10]
    mean = eval(r["mean_RGB"])
    assert r["GCC"] == pytest.approx(mean[1] / sum(mean), abs=1e-4)


@pytest.mark.parametrize("background, splotch", [("flat", "flat"), ("textured", "textured")])
def test_splotch_images(tmp_path, background, splotch):
    g = small_generator(tmp_path)
    g.generate_splotch_images(background, splotch)
    folder = os.path.join(g.splotch_dir, f"{background}_{splotch}")
    rows = sheet_rows(folder)
    assert len(rows) == 2 and all(os.path.isfile(os.path.join(folder, r["filename"])) for r in rows)
    assert rows[0]["Base"] == "(160, 82, 45)"
    assert ("Background Mean RGB" in rows[0]) == (background == "textured")
    assert ("Splotch 1 Mean RGB" in rows[0]) == (splotch == "textured")
    rgb = eval(rows[0]["Splotch 1 RGB"])
    assert rgb[1] >= max(rgb[0], rgb[2])                       # splotches are green


def test_mask_images(tmp_path):
    g = small_generator(tmp_path)
    g.generate_mask_images()
    names = sorted(os.listdir(g.mask_dir))
    assert len(names) == 12 and {os.path.splitext(n)[1] for n in names} == {".png", ".jpg", ".tif"}
    white = next(n for n in names if n.startswith("mask_1c_white") and n.endswith(".png"))
    assert np.asarray(Image.open(os.path.join(g.mask_dir, white))).min() == 255


def test_generate_all(tmp_path):
    g = GreenImageGenerator(out_dir=str(tmp_path), width=64, height=64, num_splotch=1, splotch_rad=(4, 8))
    g.generate_all()
    assert sorted(os.listdir(g.splotch_dir)) == ["flat_flat", "flat_textured", "textured_flat", "textured_textured"]
    assert sorted(os.listdir(g.solid_dir)) == ["flat", "textured"]
    assert len(os.listdir(g.edge_case_dir)) == len(EXPECTED_CASES) + 1

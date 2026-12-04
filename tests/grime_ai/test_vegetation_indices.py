#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Oct 29, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Greenness indices computed on synthetic solid-color images, where the exact answer is known."""
import numpy as np
import pytest

from GRIME_AI.vegetation_indices import GreennessIndex, Vegetation_Indices


def solid_rgb(r, g, b, size=(32, 32)):
    img = np.zeros((*size, 3), dtype=np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = r, g, b
    return img


@pytest.fixture
def vi():
    return Vegetation_Indices()


@pytest.mark.parametrize("rgb, expected", [
    ((0, 255, 0), 1.0),            # pure green
    ((255, 0, 0), 0.0),            # pure red
    ((128, 128, 128), 1.0 / 3.0),  # neutral gray
    ((50, 100, 50), 0.5),
])
def test_gcc_solid_color(vi, rgb, expected):
    result = vi.get_greenness(GreennessIndex(Vegetation_Indices.GCC), solid_rgb(*rgb))
    assert result.get_value() == pytest.approx(expected, abs=1e-9)


def test_gcc_black_image_is_zero(vi):
    """An all-black image has no signal; GCC is defined as 0 rather than dividing by zero."""
    assert vi.compute_GCC(0.0, 0.0, 0.0) == 0.0


def test_gcc_independent_of_image_size(vi):
    small = vi.get_greenness(GreennessIndex(Vegetation_Indices.GCC), solid_rgb(30, 90, 60, (8, 8)))
    large = vi.get_greenness(GreennessIndex(Vegetation_Indices.GCC), solid_rgb(30, 90, 60, (200, 300)))
    assert small.get_value() == pytest.approx(large.get_value(), abs=1e-12)


def test_gli_formula(vi):
    r, g, b = 40.0, 120.0, 60.0
    expected = (2 * g - r - b) / (2 * g + r + b)
    assert vi.compute_GLI(r, g, b) == pytest.approx(expected)


def test_exg_formula_uses_chromatic_coordinates(vi):
    r, g, b = 40.0, 120.0, 40.0
    total = r + g + b
    expected = 2 * g / total - (r / total + b / total)
    assert vi.compute_ExG(r, g, b) == pytest.approx(expected)


def test_vari_formula(vi):
    r, g, b = 40.0, 120.0, 30.0
    expected = (g - r) / (g + r - b)
    assert vi.compute_Visible_Atmospherically_Resistant_Vegetation_Index(g, r, b) == pytest.approx(expected)



def test_grayscale_image_returns_failure_value(vi):
    """An image without three color channels records -999 instead of crashing,
    and never keeps the previous image's value."""
    gi = GreennessIndex(Vegetation_Indices.GCC, value=0.42)
    vi.get_greenness(gi, np.zeros((4, 4), dtype=np.uint8))
    assert gi.get_value() == -999.0


def test_rgba_image_ignores_alpha(vi):
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[..., :3] = (40, 100, 60)
    rgba[..., 3] = 128
    rgb = rgba[..., :3].copy()
    for name in (Vegetation_Indices.GCC, Vegetation_Indices.NDVI, Vegetation_Indices.RGI):
        assert vi.get_greenness(GreennessIndex(name), rgba).get_value() == \
            pytest.approx(vi.get_greenness(GreennessIndex(name), rgb).get_value())


@pytest.mark.parametrize("shape", [(1, 64), (64, 1), (1, 1)])
def test_one_pixel_wide_images(vi, shape):
    result = vi.get_greenness(GreennessIndex(Vegetation_Indices.GCC), solid_rgb(40, 100, 60, shape))
    assert result.get_value() == pytest.approx(0.5)


@pytest.mark.parametrize("rgb, name", [
    ((0, 0, 0), Vegetation_Indices.NDVI),       # G + R = 0
    ((0, 0, 0), Vegetation_Indices.RGI),        # R = 0
    ((0, 255, 0), Vegetation_Indices.RGI),      # R = 0
    ((0, 0, 255), Vegetation_Indices.NDVI),     # G + R = 0
])
def test_zero_denominator_records_failure_value(vi, rgb, name):
    gi = GreennessIndex(name, value=0.42)
    vi.get_greenness(gi, solid_rgb(*rgb))
    assert gi.get_value() == -999.0


def test_ndvi_and_rgi_reference_values(vi):
    img = solid_rgb(40, 100, 60)
    assert vi.get_greenness(GreennessIndex(Vegetation_Indices.NDVI), img).get_value() == pytest.approx(60 / 140)
    assert vi.get_greenness(GreennessIndex(Vegetation_Indices.RGI), img).get_value() == pytest.approx(2.5)


# ----------------------------------------------------------------------------------------------------------------------
# Every index, through get_greenness
# ----------------------------------------------------------------------------------------------------------------------
ALL_INDEX_NAMES = [v for k, v in vars(Vegetation_Indices).items() if isinstance(v, str) and k == v]

# Reference values for a solid (R, G, B) = (40, 100, 60) image, written from each published formula.
# Lower-case r, g, b are chromatic coordinates (channel / (R + G + B)).
R, G, B = 40.0, 100.0, 60.0
r, g, b = R / 200.0, G / 200.0, B / 200.0
REFERENCE = {
    "BCC": b,
    "BGI": B / G,
    "BI": ((R ** 2 + G ** 2 + B ** 2) / 3) ** 0.5,
    "BRVI": (B - R) / (B + R),
    "CIVE": 0.441 * r - 0.881 * g + 0.385 * b + 18.78745,
    "ExB": 1.4 * b - g,
    "ExG": 2 * g - r - b,
    "ExGR": (2 * g - r - b) - (1.4 * r - g),
    "ExR": 1.4 * r - g,
    "GCC": g,
    "GLI": (2 * G - R - B) / (2 * G + R + B),
    "GR": G / R,
    "GRVI": (G - R) / (G + R),
    "HI": (2 * R - G - B) / (G - B),
    "HUE": float(np.arctan(2 * (B - G - R) / (30.5 * (G - R)))),
    "IKAW": (R - B) / (R + B),
    "IOR": R / B,
    "IPCA": 0.994 * abs(R - B) + 0.961 * abs(G - B) + 0.914 * abs(G - R),
    "MGRVI": (G ** 2 - R ** 2) / (G ** 2 + R ** 2),
    "MPRI": (G - R) / (G + R),
    "MVARI": (G - B) / (G + R - B),
    "NDI": 128 * ((G - R) / (G + R) + 1),
    "NDVI": (G - R) / (G + R),
    "NGBDI": (G - B) / (G + B),
    "NGRDI": (G - R) / (G + R),
    "RCC": r,
    "RGBVI": (G ** 2 - B * R) / (G ** 2 + B * R),
    "RGI": G / R,
    "PRI": R / G,
    "SAVI": 1.5 * (G - R) / (G + R + 0.5),
    "SCI": (R - G) / (R + G),
    "SI": (R - B) / (R + B),
    "TGI": G - 0.39 * R - 0.61 * B,
    "VARI": (G - R) / (G + R - B),
    "VDVI": (2 * G - R - B) / (2 * G + R + B),
    "VEG": G / (R ** 0.667 * B ** 0.333),
    "VIgreen": (G - R) / (G + R),
    "vNDVI": 0.5268 * r ** -0.1294 * g ** 0.3389 * b ** -0.3118,
    "WI": (G - B) / (R - G),
}


def test_reference_table_covers_every_index():
    assert set(REFERENCE) == set(ALL_INDEX_NAMES)


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_every_index_matches_its_formula(vi, name):
    value = vi.get_greenness(GreennessIndex(name), solid_rgb(40, 100, 60)).get_value()
    assert value == pytest.approx(REFERENCE[name], rel=1e-9)


@pytest.mark.parametrize("name", ALL_INDEX_NAMES)
def test_every_index_is_independent_of_image_size(vi, name):
    """Indices are compared across ROIs of different sizes, so none may depend on the pixel count."""
    small = vi.get_greenness(GreennessIndex(name), solid_rgb(40, 100, 60, (4, 4))).get_value()
    large = vi.get_greenness(GreennessIndex(name), solid_rgb(40, 100, 60, (300, 200))).get_value()
    assert small == pytest.approx(large, rel=1e-12)


def test_vndvi_is_higher_for_greener_pixels(vi):
    green = vi.get_greenness(GreennessIndex(Vegetation_Indices.vNDVI), solid_rgb(40, 150, 40)).get_value()
    gray = vi.get_greenness(GreennessIndex(Vegetation_Indices.vNDVI), solid_rgb(100, 100, 100)).get_value()
    assert green > gray > 0


def test_inside_pixel_strip_gives_same_value_as_patch(vi):
    """Feature export passes polygon ROIs as an (N, 1, 3) strip of inside pixels."""
    patch = solid_rgb(40, 100, 60, (6, 7))
    strip = patch.reshape(-1, 1, 3)
    for name in ALL_INDEX_NAMES:
        assert vi.get_greenness(GreennessIndex(name), strip).get_value() == \
            pytest.approx(vi.get_greenness(GreennessIndex(name), patch).get_value(), rel=1e-12), name


def test_empty_image_records_failure_value(vi):
    gi = GreennessIndex(Vegetation_Indices.GCC, value=0.42)
    vi.get_greenness(gi, np.zeros((0, 0, 3), np.uint8))
    assert gi.get_value() == -999.0


def test_unknown_index_name_is_returned_unchanged(vi):
    gi = vi.get_greenness(GreennessIndex("NOT_AN_INDEX"), solid_rgb(40, 100, 60))
    assert gi.get_name() == "NOT_AN_INDEX" and gi.get_value() == -999.0


def test_greenness_index_accessors():
    gi = GreennessIndex("GCC")
    assert gi.get_value() == -999.999 and repr(gi) == "GreennessIndex(name='GCC', value=-999.999)"
    gi.set_value(0.5)
    assert gi.get_value() == 0.5

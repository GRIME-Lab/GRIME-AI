#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Edge and feature detection (Canny, Sobel, Laplacian of Gaussian, SIFT, ORB) on synthetic images with known
edges, and the conversion of results to images for display."""
import cv2
import numpy as np
import pytest

from GRIME_AI.constants import edgeMethodsClass
from GRIME_AI.ProcessImage import (ProcessImage, _gray_to_pixmap, _rgb_to_pixmap, _to_u8, calcOrb, calcSIFT,
                                   imageAlignment, laplace_of_gaussian)


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def pi():
    return ProcessImage()


def step(h=40, w=60, col=30, lo=20, hi=220):
    """Gray image: dark left, bright right; the only edge is the vertical line at `col`."""
    g = np.full((h, w), lo, np.uint8)
    g[:, col:] = hi
    return g


def scene(seed=0, h=120, w=160):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


class Settings:
    def __init__(self, low, high, kernel=None):
        self.low, self.high = low, high
        if kernel is not None:
            self.canny_kernel = kernel

    def getCannyThresholdLow(self):
        return self.low

    def getCannyThresholdHigh(self):
        return self.high


# ----------------------------------------------------------------------------------------------------------------------
# Canny
# ----------------------------------------------------------------------------------------------------------------------
def test_canny_finds_the_step_edge_only(pi):
    edges = pi.canny_edges(step(), Settings(50, 150))
    cols = np.unique(np.nonzero(edges)[1])
    assert set(cols) <= {29, 30} and edges[:, 29:31].any(axis=1).all()


def test_canny_swaps_reversed_thresholds(pi):
    g = step()
    np.testing.assert_array_equal(pi.canny_edges(g, Settings(150, 50)), pi.canny_edges(g, Settings(50, 150)))


def test_canny_uses_the_edge_dialog_kernel(pi, monkeypatch):
    seen = {}
    real = cv2.Canny

    def spy(img, lo, hi, apertureSize=3, L2gradient=False):
        seen["k"] = apertureSize
        return real(img, lo, hi, apertureSize=apertureSize, L2gradient=L2gradient)

    monkeypatch.setattr(cv2, "Canny", spy)
    s = edgeMethodsClass()
    s.cannyKernel = 5
    pi.canny_edges(step(), s)
    assert seen["k"] == 5
    pi.canny_edges(step(), Settings(50, 150, kernel=7))
    assert seen["k"] == 7
    pi.canny_edges(step(), Settings(50, 150, kernel=4))     # not 3, 5 or 7
    assert seen["k"] == 3


def test_process_canny_pixmap_and_overlay_leave_input_unchanged(pi, qapp):
    rgb = cv2.cvtColor(step(), cv2.COLOR_GRAY2RGB)
    before = rgb.copy()
    pix = pi.processCanny(rgb, step(), Settings(50, 150))
    assert (pix.width(), pix.height()) == (60, 40)
    pix = pi.processCanny(rgb, step(), Settings(50, 150), overlay_contours=True)
    assert not pix.isNull()
    np.testing.assert_array_equal(rgb, before)


def test_threshold_range(pi):
    assert pi.getThresholdRange(100) == pytest.approx((67.0, 133.0))


# ----------------------------------------------------------------------------------------------------------------------
# Sobel
# ----------------------------------------------------------------------------------------------------------------------
def test_sobel_on_a_ramp():
    """A horizontal ramp of 1 per column has gx = 8 inside (3x3 Sobel weights sum to 8) and gy = 0."""
    ramp = np.tile(np.arange(20, dtype=np.uint8), (10, 1))
    gx, gy, mag = ProcessImage().sobel_components(ramp, 3)
    assert np.allclose(gx[1:-1, 1:-1], 8) and np.allclose(gy, 0) and np.allclose(mag[1:-1, 1:-1], 8)


def test_sobel_invalid_kernel_falls_back_to_3():
    g = step()
    a = ProcessImage().sobel_components(g, 4)
    b = ProcessImage().sobel_components(g, 3)
    np.testing.assert_array_equal(a[2], b[2])


@pytest.mark.parametrize("method", [edgeMethodsClass.SOBEL_X, edgeMethodsClass.SOBEL_Y, edgeMethodsClass.SOBEL_XY])
def test_process_sobel(pi, qapp, method):
    pix = pi.processSobel(step(), 3, method)
    assert (pix.width(), pix.height()) == (60, 40)


def test_process_sobel_unknown_method_is_empty(pi, qapp):
    assert pi.processSobel(step(), 3, 99).isNull()


def test_gradient_magnitude(pi):
    assert pi.getGradientMagnitude(step().astype(np.float32)).max() > 0


# ----------------------------------------------------------------------------------------------------------------------
# Display conversion
# ----------------------------------------------------------------------------------------------------------------------
def test_to_u8_keeps_both_edge_polarities():
    arr = np.array([[-300.0, -5.0, 0.0, 5.0, 300.0]])
    np.testing.assert_array_equal(_to_u8(arr), [[255, 5, 0, 5, 255]])
    assert _to_u8(None) is None
    u = np.zeros((2, 2), np.uint8)
    assert _to_u8(u).dtype == np.uint8


def test_pixmaps_copy_the_buffer(qapp):
    rgb = np.zeros((10, 12, 3), np.uint8)
    rgb[..., 0] = 200
    pix = _rgb_to_pixmap(rgb)
    rgb[:] = 0
    color = pix.toImage().pixelColor(0, 0)
    assert (color.red(), color.green(), color.blue()) == (200, 0, 0)    # red stays red after the array changes
    assert _gray_to_pixmap(np.zeros((0, 0))).isNull() and _rgb_to_pixmap(np.zeros((0, 0, 3))).isNull()
    assert not _gray_to_pixmap(rgb).isNull() and not _rgb_to_pixmap(np.zeros((4, 4), np.uint8)).isNull()


# ----------------------------------------------------------------------------------------------------------------------
# Laplacian of Gaussian
# ----------------------------------------------------------------------------------------------------------------------
def test_log_marks_the_step_edge():
    out = laplace_of_gaussian(step())
    assert out.shape == (38, 58)                     # one-pixel border trimmed
    strong = np.unique(np.nonzero(out > out.max() / 2)[1])
    np.testing.assert_array_equal(strong, [28, 29])  # columns 29 and 30 of the full image
    assert out[:, :20].max() == 0 and out[:, 35:].max() == 0


def test_log_flat_image_has_no_edges_and_pad_keeps_size():
    assert not laplace_of_gaussian(np.full((20, 30), 90, np.uint8)).any()
    assert laplace_of_gaussian(step(), pad=True).shape == (40, 60)


def test_laplacian_response_and_pixmap(pi, qapp):
    assert pi.laplacian_response(np.zeros((0, 0), np.uint8)) is None
    rgb = cv2.cvtColor(step(), cv2.COLOR_GRAY2RGB)
    assert pi.laplacian_response(rgb).shape == (38, 58)
    assert pi.laplacian_response(step(), use_log=False).dtype == np.float64
    assert not pi.processLaplacian(rgb).isNull()
    assert not pi.processLaplacian(step(), use_log=False).isNull()
    assert pi.processLaplacian(np.zeros((0, 0), np.uint8)).isNull()


# ----------------------------------------------------------------------------------------------------------------------
# SIFT, ORB, alignment
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("draw", [lambda img, g: calcSIFT(img, g), lambda img, g: calcOrb(img, g, 200)])
def test_keypoints_are_drawn_on_a_copy(draw):
    img = scene()
    before = img.copy()
    out = draw(img, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    assert out.shape == img.shape and not np.array_equal(out, img)
    np.testing.assert_array_equal(img, before)


def test_keypoints_on_gray_input():
    g = cv2.cvtColor(scene(), cv2.COLOR_RGB2GRAY)
    assert calcSIFT(g, g).shape == (120, 160, 3)
    assert calcOrb(g, None, 0).shape == (120, 160, 3)


def test_process_sift_and_orb(pi, qapp):
    img = scene()
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    assert pi.processSIFT(img, gray).width() == 160
    assert pi.processORB(img, gray, object()).width() == 160


def test_image_alignment_recovers_a_shift(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # the function also writes output.jpg to the current folder
    ref = scene(3, 240, 320)
    moved = np.zeros_like(ref)
    moved[:, 10:] = ref[:, :-10]
    cv2.imwrite(str(tmp_path / "ref.png"), ref)
    cv2.imwrite(str(tmp_path / "moved.png"), moved)
    aligned = imageAlignment(str(tmp_path / "ref.png"), str(tmp_path / "moved.png"))
    diff = np.abs(aligned[20:-20, 20:-20].astype(int) - ref[20:-20, 20:-20].astype(int))
    assert diff.mean() < 5

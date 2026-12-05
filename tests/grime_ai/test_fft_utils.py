#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Oct 29, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""FFT utilities used for blur triage and texture features."""
import cv2
import numpy as np
import pytest

from GRIME_AI.utils import fft_utils as fu


def test_spectrum_rejects_color_image():
    with pytest.raises(ValueError):
        fu.fft_spectrum(np.zeros((16, 16, 3)))


def test_spectrum_has_zero_dc(textured_image):
    magnitude, radius = fu.fft_spectrum(textured_image)
    assert magnitude.shape == textured_image.shape
    assert np.all(magnitude[radius == 0.0] == 0.0)


def test_blur_score_of_flat_image_is_zero():
    assert fu.fft_blur_score(np.full((64, 64), 128, dtype=np.uint8)) == 0.0


def test_blur_score_is_between_zero_and_one(textured_image):
    score = fu.fft_blur_score(textured_image)
    assert 0.0 <= score <= 1.0


def test_blurred_image_scores_lower_than_sharp(textured_image):
    blurred = cv2.GaussianBlur(textured_image, (0, 0), 4)
    assert fu.fft_blur_score(blurred) < fu.fft_blur_score(textured_image)


def test_blur_score_independent_of_brightness_scaling(textured_image):
    darker = (textured_image.astype(np.float64) * 0.5)
    assert fu.fft_blur_score(darker) == pytest.approx(fu.fft_blur_score(textured_image), rel=1e-9)


def test_radial_profile_length(textured_image):
    profile = fu.fft_radial_profile(textured_image, num_bins=16)
    assert profile.shape == (16,)
    assert np.all(profile >= 0)


def test_ring_power_scores_match_direct_score(textured_image):
    """Scoring from ring powers at a ring boundary equals the direct score at that frequency."""
    num_bins = fu.DEFAULT_RADIAL_RINGS
    ring = 4
    powers = fu.fft_ring_power(textured_image, num_bins=num_bins)[None, :]
    from_rings = fu.blur_scores_at(powers, ring)[0]
    direct = fu.fft_blur_score(textured_image, cutoff=ring / num_bins * fu.NYQUIST)
    assert from_rings == pytest.approx(direct, rel=1e-6)


def test_flag_blurry_flags_outliers():
    scores = np.array([0.80, 0.82, 0.79, 0.81, 0.80, 0.83, 0.78, 0.81, 0.10])
    flags, threshold = fu.flag_blurry(scores)
    assert flags[-1]
    assert not flags[:-1].any()
    assert scores[-1] < threshold < scores[:-1].min()


def test_choose_cutoff_falls_back_with_too_few_images(textured_image):
    powers = np.array([fu.fft_ring_power(textured_image)] * (fu.MIN_IMAGES_FOR_AUTO_CUTOFF - 1))
    cutoff, cutoff_ring, _ = fu.choose_blur_cutoff(powers)
    assert cutoff == fu.DEFAULT_BLUR_CUTOFF
    assert cutoff_ring is None


# ----------------------------------------------------------------------------------------------------------------------
# Blur calibration from ring powers
# ----------------------------------------------------------------------------------------------------------------------
NUM_RINGS = 8


def ring_powers(n, high_fraction, spread=0.0, seed=0):
    """Rows of ring power: the top half of the rings hold `high_fraction` of the total (plus noise)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        f = np.clip(high_fraction + rng.normal(0, spread), 0.01, 0.99)
        row = np.r_[np.full(NUM_RINGS // 2, (1 - f) / (NUM_RINGS // 2)), np.full(NUM_RINGS // 2, f / (NUM_RINGS // 2))]
        rows.append(row)
    return np.array(rows)


def test_blur_scores_at():
    p = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(fu.blur_scores_at(p, 1), [0.75, 0.0])
    np.testing.assert_allclose(fu.blur_scores_at(p, 2), [0.5, 0.0])


def test_choose_cutoff_finds_the_boundary_that_separates_blurry_images():
    sharp = ring_powers(40, 0.6, spread=0.01)
    blurry = ring_powers(4, 0.1, spread=0.01, seed=1)
    cutoff, ring, separations = fu.choose_blur_cutoff(np.vstack([sharp, blurry]))
    assert ring is not None and separations.shape == (NUM_RINGS,) and np.isnan(separations[0])
    assert cutoff == ring / NUM_RINGS * fu.NYQUIST
    assert ring == int(np.nanargmax(separations))


def test_choose_cutoff_with_no_spread_falls_back():
    cutoff, ring, separations = fu.choose_blur_cutoff(ring_powers(40, 0.5))
    assert (cutoff, ring) == (fu.DEFAULT_BLUR_CUTOFF, None) and np.isnan(separations).all()


def test_choose_cutoff_needs_a_2d_array():
    assert fu.choose_blur_cutoff(np.ones(50)) == (fu.DEFAULT_BLUR_CUTOFF, None, None)


def test_calibrate_blur_bounds_separated_sets():
    good, blurry = ring_powers(20, 0.6, 0.02), ring_powers(20, 0.1, 0.02, seed=1)
    cal = fu.calibrate_blur_bounds(good, blurry, k=3.0)
    assert cal["num_bins"] == NUM_RINGS and 1 <= cal["cutoff_ring"] < NUM_RINGS
    assert cal["cutoff"] == cal["cutoff_ring"] / NUM_RINGS * fu.NYQUIST
    assert cal["good_median"] > cal["good_bound"] > cal["blurry_bound"] > cal["blurry_median"]
    assert cal["overlap"] is False


def test_calibrate_blur_bounds_overlap():
    cal = fu.calibrate_blur_bounds(ring_powers(20, 0.5, 0.1), ring_powers(20, 0.45, 0.1, seed=1))
    assert cal["overlap"] is True


def test_calibrate_blur_bounds_without_spread_uses_the_gap():
    cal = fu.calibrate_blur_bounds(ring_powers(5, 0.6), ring_powers(5, 0.2))
    assert cal["good_bound"] == cal["good_median"] and cal["blurry_bound"] == cal["blurry_median"]


@pytest.mark.parametrize("good, blurry", [
    (ring_powers(5, 0.2), ring_powers(5, 0.6)),          # "blurry" images are the sharper ones
    (np.ones((0, NUM_RINGS)), ring_powers(5, 0.2)),
    (ring_powers(5, 0.6), np.ones((5, NUM_RINGS + 1))),
    (np.ones(NUM_RINGS), ring_powers(5, 0.2)),
])
def test_calibrate_blur_bounds_cannot_separate(good, blurry):
    assert fu.calibrate_blur_bounds(good, blurry) is None


CAL = {"overlap": False, "good_median": 0.6, "blurry_median": 0.1, "good_bound": 0.5, "blurry_bound": 0.2}


def test_calibrated_threshold_with_overlap_uses_the_medians_midpoint():
    thr, text = fu.calibrated_blur_threshold([0.4] * 50, {**CAL, "overlap": True})
    assert thr == pytest.approx(0.35) and "overlap" in text


def test_calibrated_threshold_with_few_images_uses_the_bounds_midpoint():
    thr, text = fu.calibrated_blur_threshold([0.4] * 3, CAL)
    assert thr == pytest.approx(0.35) and "too few images" in text


@pytest.mark.parametrize("center, expected", [(0.9, 0.5), (0.1, 0.2), (0.45, None)])
def test_calibrated_threshold_keeps_the_folder_threshold_within_the_bounds(center, expected):
    scores = center + np.r_[np.linspace(-0.01, 0.01, fu.MIN_IMAGES_FOR_AUTO_CUTOFF)]
    thr, text = fu.calibrated_blur_threshold(scores, CAL)
    _, folder_thr = fu.flag_blurry(scores)
    assert thr == pytest.approx(expected if expected is not None else folder_thr)
    assert "within calibrated bounds" in text


def test_calibrated_threshold_with_identical_scores_uses_the_bounds_midpoint():
    thr, _ = fu.calibrated_blur_threshold([0.4] * fu.MIN_IMAGES_FOR_AUTO_CUTOFF, CAL)
    assert thr == pytest.approx(0.35)


def test_flag_blurry_without_spread_flags_nothing():
    flags, threshold = fu.flag_blurry([0.5, 0.5, 0.5])
    assert not flags.any() and threshold is None


def test_radial_profile_of_tiny_image_has_empty_rings():
    profile = fu.fft_radial_profile(np.random.default_rng(0).random((4, 4)), num_bins=64)
    assert profile.shape == (64,) and (profile == 0).any()

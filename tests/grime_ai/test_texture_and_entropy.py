#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Oct 29, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Texture features and Shannon entropy on images with analytically known values."""
import numpy as np
import pytest

from GRIME_AI.ROI_Analyzer import ROI_Analyzer
from GRIME_AI.Texture import (FourierTexture, GaborTexture, GLCMTexture, LBPTexture, WaveletTexture,
                              haralick_features, laws_texture_features)


def test_entropy_of_constant_image_is_zero():
    assert ROI_Analyzer.calculate_shannon_entropy(np.full(1000, 77, dtype=np.uint8)) == 0.0


def test_entropy_of_two_equal_levels_is_one_bit():
    pixels = np.array([0] * 500 + [255] * 500, dtype=np.uint8)
    assert ROI_Analyzer.calculate_shannon_entropy(pixels) == pytest.approx(1.0)


def test_entropy_of_all_256_levels_is_eight_bits():
    pixels = np.repeat(np.arange(256, dtype=np.uint8), 10)
    assert ROI_Analyzer.calculate_shannon_entropy(pixels) == pytest.approx(8.0)


def test_entropy_of_empty_region_is_zero():
    assert ROI_Analyzer.calculate_shannon_entropy(np.array([], dtype=np.uint8)) == 0.0


def test_glcm_features_of_constant_image():
    features = GLCMTexture().compute_features(np.full((32, 32), 100, dtype=np.uint8))
    assert set(features) == {"contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"}
    assert features["contrast"] == pytest.approx(0.0)
    assert features["dissimilarity"] == pytest.approx(0.0)
    assert features["homogeneity"] == pytest.approx(1.0)
    assert features["energy"] == pytest.approx(1.0)


def test_glcm_contrast_of_checkerboard():
    """Neighbouring pixels always differ by 255 horizontally and vertically."""
    board = (np.indices((32, 32)).sum(axis=0) % 2 * 255).astype(np.uint8)
    features = GLCMTexture(angles=[0.0, np.pi / 2]).compute_features(board)
    assert features["contrast"] == pytest.approx(255.0 ** 2)


def test_glcm_accepts_color_image(rng):
    features = GLCMTexture().compute_features(rng.random((32, 32, 3)))
    assert np.isfinite(list(features.values())).all()


def test_lbp_histogram_is_a_density(textured_image):
    hist = LBPTexture().compute_features(textured_image)
    assert hist.sum() == pytest.approx(1.0)


def test_fourier_texture_length(textured_image):
    assert FourierTexture(num_bins=8).compute_features(textured_image).shape == (8,)


def test_glcm_casts_other_gray_types():
    image = np.tile(np.array([[10, 200], [200, 10]], dtype=np.int32), (8, 8))
    features = GLCMTexture().compute_features(image)
    assert features["contrast"] > 0


def test_lbp_histograms_of_different_images_line_up(textured_image):
    flat = np.full((32, 32), 90, np.uint8)
    for method, bins in (("uniform", 10), ("default", 256), ("ror", 256), ("nri_uniform", 59)):
        t = LBPTexture(P=8, R=1, method=method)
        assert len(t.compute_features(textured_image)) == len(t.compute_features(flat)) == bins
    assert LBPTexture(method="var").compute_features(textured_image).sum() > 0


def test_lbp_accepts_color_image(rng):
    assert LBPTexture().compute_features(rng.random((32, 32, 3))).sum() == pytest.approx(1.0)


def test_gabor_features(rng, textured_image):
    features = GaborTexture(frequencies=[0.2], thetas=[0.0, np.pi / 2]).compute_features(textured_image[:64, :64])
    assert sorted(features) == ["freq_0.2_theta_0.00_mean", "freq_0.2_theta_0.00_var",
                                "freq_0.2_theta_1.57_mean", "freq_0.2_theta_1.57_var"]
    assert len(GaborTexture(frequencies=[0.2], thetas=[0.0]).compute_features(rng.random((32, 32, 3)))) == 2


def test_wavelet_features_by_level(rng, textured_image):
    features = WaveletTexture(level=2).compute_features(textured_image)
    assert len(features) == 12 and "level_2_cH_mean" in features and "level_1_cD_var" in features
    assert features["level_1_cD_var"] > 0
    assert len(WaveletTexture(level=1).compute_features(rng.random((16, 16, 3)))) == 6


def test_fourier_texture_of_color_image(rng):
    assert FourierTexture(num_bins=4).compute_features(rng.random((32, 32, 3))).shape == (4,)


def test_laws_features(rng, textured_image):
    features = laws_texture_features(textured_image.astype(np.float64))
    assert len(features) == 25 and all(np.isfinite(v) and v >= 0 for v in features.values())
    assert len(laws_texture_features(rng.random((16, 16, 3)))) == 25


def test_laws_features_of_a_flat_image_are_zero():
    features = laws_texture_features(np.full((16, 16), 7.0))
    assert all(v == 0.0 for v in features.values())


def test_haralick_features(rng, textured_image):
    gray = haralick_features(textured_image)
    color = haralick_features((rng.random((32, 32, 3))))
    assert set(gray) == {"contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"}
    assert gray["contrast"] > 0 and np.isfinite(list(color.values())).all()

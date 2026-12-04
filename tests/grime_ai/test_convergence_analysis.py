#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/convergence_analysis.py: trend fitting, noise, meaningful-improvement projection and early-stopping
bookkeeping, on loss curves built from known formulas."""
import math

import numpy as np
import pytest

from GRIME_AI.ml_core import convergence_analysis as ca

EPOCHS = np.arange(1, 13, dtype=float)


def decay(plateau=0.2, drop=0.8, rate=0.4, noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    return plateau + drop * np.exp(-rate * EPOCHS) + rng.normal(0, noise, EPOCHS.size)


def line(intercept=1.0, slope=-0.02, noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    return intercept + slope * EPOCHS + rng.normal(0, noise, EPOCHS.size)


# ----------------------------------------------------------------------------------------------------------------------
# Minimum epochs and AICc
# ----------------------------------------------------------------------------------------------------------------------
def test_min_epochs_from_term_count():
    assert (ca.MIN_EPOCHS_LINE, ca.MIN_EPOCHS_DECAY) == (5, 6)
    assert ca.min_epochs_for(4) == 7


def test_aicc_formula():
    rss, n, terms = 0.5, 10, 2
    k = terms + 1
    expected = n * math.log(rss / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
    assert ca._aicc(rss, n, terms) == pytest.approx(expected)
    assert math.isfinite(ca._aicc(0.0, n, terms))  # perfect fit does not take log(0)


# ----------------------------------------------------------------------------------------------------------------------
# Trend fitting
# ----------------------------------------------------------------------------------------------------------------------
def test_too_few_epochs():
    assert ca.fit_trend([1, 2, 3, 4], [1.0, 0.9, 0.8, 0.7]) is None
    assert ca.analyze_convergence([1, 2, 3, 4], [1.0, 0.9, 0.8, 0.7], 2.0).enough_epochs is False


def test_five_epochs_fit_line_only():
    trend = ca.fit_trend(EPOCHS[:5], line()[:5])
    assert trend.kind == ca.TREND_LINE


def test_decaying_curve_selected_and_recovered():
    trend = ca.fit_trend(EPOCHS, decay())
    assert trend.kind == ca.TREND_DECAY
    assert trend.params == pytest.approx((0.2, 0.8, 0.4), abs=0.02)
    assert trend.predict(3) == pytest.approx(0.2 + 0.8 * math.exp(-1.2), abs=0.01)


def test_straight_line_selected_and_recovered():
    trend = ca.fit_trend(EPOCHS, line())
    assert trend.kind == ca.TREND_LINE
    assert trend.params == pytest.approx((1.0, -0.02), abs=0.005)
    assert trend.noise == pytest.approx(0.002, rel=0.6)


def test_noise_is_residual_standard_error():
    trend = ca.fit_trend(EPOCHS, line())
    assert trend.noise == pytest.approx(math.sqrt(trend.rss / (trend.n - 2)))


# ----------------------------------------------------------------------------------------------------------------------
# analyze_convergence
# ----------------------------------------------------------------------------------------------------------------------
def test_rising_loss_is_not_decreasing():
    r = ca.analyze_convergence(EPOCHS, line(slope=0.02), 2.0)
    assert r.not_decreasing and r.epochs_to_meaningful_gain is None


def test_line_projection_is_smallest_epoch_count_beyond_threshold():
    r = ca.analyze_convergence(EPOCHS, line(), 2.0)
    slope = r.trend.params[1]
    steps = r.epochs_to_meaningful_gain
    assert -slope * steps > r.threshold >= -slope * (steps - 1)
    assert r.projected_gain == pytest.approx(-slope * steps)
    assert r.threshold == pytest.approx(2.0 * r.noise)


def test_decay_projection_and_level_off():
    r = ca.analyze_convergence(EPOCHS, decay(), 2.0)
    assert not r.levelled_off
    plateau, _, rate = r.trend.params
    remaining = r.trend.predict(EPOCHS[-1]) - plateau
    assert r.remaining_gain == pytest.approx(remaining)
    s = r.epochs_to_meaningful_gain
    assert remaining * (1 - math.exp(-rate * s)) > r.threshold >= remaining * (1 - math.exp(-rate * (s - 1)))
    lo = r.epochs_to_level_off
    assert remaining * math.exp(-rate * lo) <= r.threshold < remaining * math.exp(-rate * (lo - 1))


def test_levelled_off_curve():
    r = ca.analyze_convergence(EPOCHS, decay(rate=1.5, noise=0.01), 2.0)
    assert r.trend.kind == ca.TREND_DECAY and r.levelled_off
    assert r.epochs_to_meaningful_gain is None


def test_zero_sigma_threshold_on_decaying_curve():
    r = ca.analyze_convergence(EPOCHS, decay(), 0.0)
    assert r.epochs_to_meaningful_gain == 1


# ----------------------------------------------------------------------------------------------------------------------
# ImprovementTracker
# ----------------------------------------------------------------------------------------------------------------------
def test_tracker_any_decrease_counts_before_trend():
    t = ca.ImprovementTracker(2.0)
    assert [t.update(e, v) for e, v in enumerate([1.0, 0.99, 1.2, 0.98], 1)] == [True, True, False, True]
    assert t.last_threshold is None and t.epochs_without_improvement == 0


def test_tracker_requires_meaningful_drop_once_trend_exists():
    t = ca.ImprovementTracker(2.0)
    losses = [float(v) for v in decay(rate=1.5, noise=0.01)]
    results = [t.update(e, v) for e, v in zip(EPOCHS, losses)]
    assert results[0] is True
    assert t.last_threshold is not None
    assert not results[-1] and t.epochs_without_improvement >= 1
    assert t.reference_loss in losses

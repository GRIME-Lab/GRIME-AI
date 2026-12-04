#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Training graphs, rule-based training diagnostics, recommendations for the next run and the PDF report,
on made-up training curves whose diagnosis is known."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pytest

from GRIME_AI.ml_core.model_training_visualization import (MIN_VAL_IMAGES_FOR_METRICS,
                                                            MIN_VAL_IMAGES_FOR_THRESHOLD,
                                                            ModelTrainingVisualization)

STAMP = "2026-12-04_12-00-00"
CATS = [{"id": 2, "name": "water"}, {"id": 1, "name": "gage"}]


@pytest.fixture
def mtv(tmp_path):
    plt.close("all")
    yield ModelTrainingVisualization(str(tmp_path / "models"), STAMP, CATS)
    assert plt.get_fignums() == [], "a figure was left open"


def curves(n=20, train_end=0.95, val_end=0.93, noise=0.0, seed=0):
    """Accuracy rises to a plateau; loss falls and levels off."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, n + 1)
    rise = 1 - np.exp(-t / 3)
    tr_acc = 0.5 + (train_end - 0.5) * rise
    vl_acc = 0.5 + (val_end - 0.5) * rise + rng.normal(0, noise, n)
    tr_loss = 0.1 + 0.9 * np.exp(-t / 3)
    vl_loss = 0.12 + 0.9 * np.exp(-t / 3)
    return [list(map(float, x)) for x in (tr_acc, vl_acc, tr_loss, vl_loss)]


# ----------------------------------------------------------------------------------------------------------------------
# Setup and helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_init_creates_graphs_folder_and_sorts_categories(mtv, tmp_path):
    assert os.path.isdir(tmp_path / "models" / "graphs")
    assert mtv._label_ids == [1, 2] and mtv._class_names == ["gage", "water"]


@pytest.mark.parametrize("site, model, expected", [
    ("KOLA", "SAM2", "KOLA\nSAM2 — Loss"), ("KOLA", None, "KOLA\nLoss"), (None, "SAM2", "SAM2 — Loss"),
    (None, None, "Loss")])
def test_make_title(mtv, site, model, expected):
    assert mtv._make_title("Loss", site, 1e-4, model) == expected


def test_info_box_lists_only_given_values(mtv):
    fig, ax = plt.subplots()
    mtv._add_info_box(ax, lr=1e-4, epochs=10, lora_rank=8)
    assert ax.texts[0].get_text() == "lr: 0.00010\nEpochs: 10\nLoRA rank: 8"
    mtv._add_info_box(ax)
    assert len(ax.texts) == 1
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# Graphs
# ----------------------------------------------------------------------------------------------------------------------
def graphs(tmp_path):
    return sorted(os.listdir(tmp_path / "models" / "graphs"))


def test_accuracy_and_loss_curves(mtv, tmp_path):
    tr_acc, vl_acc, tr_loss, vl_loss = curves()
    ep = list(range(1, 21))
    mtv.plot_accuracy(ep, tr_acc, ep, vl_acc, "KOLA", 1e-4)
    mtv.plot_loss_curves(ep, tr_loss, ep, vl_loss, "KOLA", 1e-4)
    assert graphs(tmp_path) == [f"{STAMP}_KOLA_AccuracyCurves_lr0.00010.png", f"{STAMP}_KOLA_LossCurves_lr0.00010.png"]


def test_curves_with_no_data_write_nothing(mtv, tmp_path):
    mtv.plot_accuracy([], [], [1], [0.5], "KOLA", 1e-4)
    mtv.plot_loss_curves([1], [0.5], [], [], "KOLA", 1e-4)
    assert mtv.plot_miou_curve([], []) is None and mtv.plot_dice_curve([1], []) is None
    assert mtv.plot_iou_curve([], [1]) is None
    assert graphs(tmp_path) == []


def test_loss_curves_are_downsampled(mtv, tmp_path, capsys):
    mtv.max_samples = 10
    ep = list(range(50))
    mtv.plot_loss_curves(ep, [1.0] * 50, ep, [1.0] * 50, "KOLA", 1e-4)
    assert "downsampled train to 10 points" in capsys.readouterr().out


@pytest.mark.parametrize("normalize, tag", [(False, ""), (True, "_norm")])
def test_confusion_matrix(mtv, normalize, tag):
    path = mtv.plot_confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], "KOLA", 1e-4, normalize=normalize,
                                     file_prefix="best", target_label="water", sample_weight=[1, 1, 2, 2])
    assert os.path.basename(path) == f"{STAMP}_KOLA_best_ConfusionMatrix_0.0001{tag}.png"
    assert os.path.isfile(path)


def test_confusion_matrix_with_one_class_present(mtv):
    assert os.path.isfile(mtv.plot_confusion_matrix([0, 0, 0], [0, 0, 0], "KOLA", normalize=True))


@pytest.mark.parametrize("method, suffix", [("plot_precision_recall", "_precision_recall_curve.png"),
                                            ("plot_roc_curve", "_roc_curve.png"),
                                            ("plot_f1_score", "_f1_curve.png")])
def test_score_curves(mtv, method, suffix):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    scores = np.clip(y * 0.6 + rng.random(500) * 0.5, 0, 1)
    path = getattr(mtv, method)(list(y), list(scores), "KOLA", 1e-4, "SAM2", file_prefix="p",
                                sample_weight=list(rng.random(500) + 0.5))
    assert os.path.basename(path) == "p" + suffix and os.path.isfile(path)
    assert getattr(mtv, method)(list(y), list(scores)) is None          # no prefix: nothing saved
    assert getattr(mtv, method)([], []) is None


def test_score_curves_convert_class_ids_to_binary(mtv):
    """Category ids (e.g. 0 and 2) are treated as background and target."""
    y = [0, 2, 0, 2, 2, 0]
    s = [0.1, 0.9, 0.2, 0.8, 0.7, 0.3]
    assert mtv.plot_roc_curve(y, s, file_prefix="ids")


def test_epoch_metric_curves_truncate_mismatched_lengths(mtv, capsys):
    for method, name in (("plot_miou_curve", "miou"), ("plot_dice_curve", "dice"), ("plot_iou_curve", "iou")):
        path = getattr(mtv, method)([1, 2, 3, 4], [0.5, 0.6, 0.7], site_name="KOLA", lr=1e-4)
        assert os.path.basename(path) == f"{name}_{name}_curve.png"
    assert capsys.readouterr().out.count("truncating to the smaller length") == 3


# ----------------------------------------------------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------------------------------------------------
def findings(result, severity=None):
    return [m for s, m in result["findings"] if severity is None or s == severity]


def test_insufficient_data(mtv):
    r = mtv.analyze_training_results([], [0.5], [1.0], [1.0])
    assert r["severity"] == "warning" and r["recommendations"] == []
    assert "Insufficient data" in r["summary"]


def test_good_convergence(mtv):
    r = mtv.analyze_training_results(*curves(), site_name="KOLA", lr=1e-4, num_val_images=100,
                                     lr_scheduler_enabled=True, config={"early_stopping": True})
    assert r["severity"] == "good"
    assert any("Good convergence" in f for f in findings(r))
    assert "Overall Status:   GOOD" in r["report_text"] and "Site:             KOLA" in r["report_text"]


def test_overfitting(mtv):
    tr_acc, vl_acc, tr_loss, vl_loss = curves(train_end=0.99, val_end=0.85)
    r = mtv.analyze_training_results(tr_acc, vl_acc, tr_loss, vl_loss, num_val_images=100, num_train_images=50,
                                     config={"weight_decay": 0.01})
    assert any("Severe overfitting" in f for f in findings(r, "critical"))
    rec = {x["key"]: x for x in r["recommendations"]}
    assert rec["weight_decay"]["suggested"] == 0.05 and rec["training images"]["suggested"] == ">= 200"


def test_underfitting_with_low_learning_rate(mtv):
    tr_acc, vl_acc, tr_loss, vl_loss = curves(n=8, train_end=0.62, val_end=0.6)
    r = mtv.analyze_training_results(tr_acc, vl_acc, tr_loss, vl_loss, lr=1e-5, num_val_images=100,
                                     config={"number_of_epochs": 8})
    assert any("Underfitting" in f for f in findings(r, "critical"))
    rec = {x["key"]: x for x in r["recommendations"]}
    assert rec["learningRates"]["suggested"] == [1e-4] and rec["number_of_epochs"]["suggested"] == 30
    assert any("3e-4 or 1e-3" in s for s in r["suggestions"])


def test_overfit_and_underfit_together_is_a_pipeline_mismatch(mtv):
    tr_acc, vl_acc, tr_loss, vl_loss = curves(train_end=0.98, val_end=0.55)
    r = mtv.analyze_training_results(tr_acc, vl_acc, tr_loss, vl_loss, lr=1e-5, num_val_images=100)
    assert any("pipeline mismatch" in f for f in findings(r))
    assert not any(x["key"] == "learningRates" for x in r["recommendations"])


def test_instability(mtv):
    r = mtv.analyze_training_results(*curves(noise=0.05, seed=3), num_val_images=100)
    assert any("Unstable validation" in f for f in findings(r, "warning"))


def test_loss_divergence(mtv):
    tr_acc, vl_acc, _, _ = curves()
    tr_loss = list(np.linspace(1.0, 0.1, 20))
    vl_loss = list(np.linspace(0.5, 0.3, 10)) + list(np.linspace(0.3, 0.6, 10))
    r = mtv.analyze_training_results(tr_acc, vl_acc, tr_loss, vl_loss, num_val_images=100)
    assert any("Loss divergence" in f for f in findings(r, "critical"))


def test_dice_is_used_when_train_and_val_dice_are_given(mtv):
    tr_acc, vl_acc, tr_loss, vl_loss = curves()
    r = mtv.analyze_training_results(tr_acc, vl_acc, tr_loss, vl_loss, num_val_images=100,
                                     train_dice=[0.5] * 20, val_dice=[0.4] * 20)
    assert "Diagnostics on:   Dice" in r["report_text"]
    assert any("Underfitting: peak validation Dice" in f for f in findings(r))


def test_low_iou_and_dice_findings(mtv):
    r = mtv.analyze_training_results(*curves(), num_val_images=100, miou_values=[0.4], dice_values=[0.5])
    crit = findings(r, "critical")
    assert any("Pooled IoU is very low" in f for f in crit) and any("Dice score is low" in f for f in crit)


def test_small_validation_set(mtv):
    r = mtv.analyze_training_results(*curves(), num_val_images=MIN_VAL_IMAGES_FOR_THRESHOLD - 1,
                                     num_train_images=40, val_best_threshold=0.3)
    rec = r["recommendations"][0]
    assert rec["key"] == "validation images" and "F1-optimal threshold" in rec["reason"]
    r = mtv.analyze_training_results(*curves(), num_val_images=MIN_VAL_IMAGES_FOR_METRICS - 1)
    assert any(x["key"] == "val_split" for x in r["recommendations"])


def test_threshold_offset_matters_only_with_a_dice_gain(mtv):
    base = dict(num_val_images=100, val_best_threshold=0.3)
    r = mtv.analyze_training_results(*curves(), val_threshold_dice_gain=0.05, **base)
    assert any("train_prompt_mode" in x["key"] for x in r["recommendations"]) and r["severity"] == "warning"
    r = mtv.analyze_training_results(*curves(), val_threshold_dice_gain=0.005, **base)
    assert not any("train_prompt_mode" in x["key"] for x in r["recommendations"])


def test_settings_recommendations(mtv):
    cfg = {"early_stopping": False, "number_of_epochs": 30}
    r = mtv.analyze_training_results(*curves(), num_val_images=100, config=cfg)
    assert {"key": "early_stopping", "current": False, "suggested": True} == \
        {k: v for k, v in r["recommendations"][0].items() if k in ("key", "current", "suggested")}
    cfg = {"early_stopping": True, "patience": 4, "lr_scheduler_patience": 4}
    r = mtv.analyze_training_results(*curves(), num_val_images=100, config=cfg, lr_scheduler_enabled=True)
    rec = next(x for x in r["recommendations"] if x["key"] == "lr_scheduler_patience")
    assert rec["suggested"] == 2


def test_still_improving_recommends_more_epochs(mtv):
    n = 12
    tr_acc, vl_acc, _, _ = curves(n=n)
    loss = list(np.linspace(1.0, 0.4, n))
    r = mtv.analyze_training_results(tr_acc, vl_acc, loss, loss, num_val_images=100,
                                     config={"number_of_epochs": n}, seconds_per_epoch=30)
    rec = next(x for x in r["recommendations"] if x["key"] == "number_of_epochs")
    assert rec["suggested"] > n and "still decreasing" in rec["reason"] and "(about 30 s)" in rec["reason"]


# ----------------------------------------------------------------------------------------------------------------------
# PDF report
# ----------------------------------------------------------------------------------------------------------------------
def test_save_training_report_pdf(mtv, tmp_path):
    ep = list(range(1, 21))
    tr_acc, vl_acc, tr_loss, vl_loss = curves()
    mtv.plot_loss_curves(ep, tr_loss, ep, vl_loss, "KOLA", 1e-4)
    graph = os.path.join(mtv.graphs_folder, os.listdir(mtv.graphs_folder)[0])
    r = mtv.save_training_report(tr_acc, vl_acc, tr_loss, vl_loss, site_name="KOLA", lr=1e-4,
                                 dice_values=[0.8] * 20, graph_paths=[graph, "missing.png"], model_type="SAM2",
                                 num_train_images=100, num_val_images=60, best_epoch=12, early_stopped=True,
                                 early_stop_epoch=20, training_time_seconds=3725, blob_radius_pct=2.5,
                                 best_eval={"epoch": 12, "dice": 0.8, "precision": 0.8, "recall": 0.8,
                                            "dice_at_f1_optimal_threshold": 0.81, "f1_optimal_threshold": 0.45},
                                 platform={"device": "cpu"})
    pdf = tmp_path / "models" / f"{STAMP}_KOLA_Training_Report_lr0.00010.pdf"
    assert pdf.is_file() and pdf.read_bytes().startswith(b"%PDF")
    assert r["severity"] in ("good", "warning", "critical")


def test_save_training_report_with_no_epochs(mtv, tmp_path):
    r = mtv.save_training_report([], [], [], [], site_name="KOLA")
    assert r["severity"] == "critical" and "cancelled" in r["summary"]
    assert not any(p.suffix == ".pdf" for p in (tmp_path / "models").iterdir())

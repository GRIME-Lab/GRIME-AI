#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/holdout_evaluator.py: holdout-season image selection, prompts, metrics, overlays, CSV and PDF report.

The SAM 2 model itself is not run; every step around it is tested. Images use real USGS names
(Missouri River at Hermann) so seasons come from the file names. Skipped when torch is not installed.
"""
import csv
import importlib.util
import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from GRIME_AI.ml_core.holdout_evaluator import HoldoutEvaluator  # noqa: E402

SITE = "MO_Missouri_River_at_Hermann___"
WINTER = SITE + "2023-01-01T19-00-25Z.jpg"
WINTER_NO_WATER = SITE + "2022-12-27T17-06-05Z.jpg"
SUMMER = SITE + "2023-07-02T14-00-32Z.jpg"


def evaluator(tmp_path, seasons=("Winter",), **kw):
    return HoldoutEvaluator("model.torch", [], [], list(seasons), "Water", str(tmp_path / "out"), **kw)


@pytest.fixture
def usgs_dataset(tmp_path):
    """Three 20x20 images: winter with water, winter with soil only, summer with water."""
    folder = tmp_path / "images"
    folder.mkdir()
    images, anns = [], []
    for i, (name, cat) in enumerate([(WINTER, 1), (WINTER_NO_WATER, 2), (SUMMER, 1)], 1):
        cv2.imwrite(str(folder / name), np.zeros((20, 20, 3), np.uint8))
        images.append({"id": i, "file_name": name, "width": 20, "height": 20})
        anns.append({"id": i, "image_id": i, "category_id": cat, "iscrowd": 0, "area": 100, "bbox": [0, 0, 10, 10],
                     "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]]})
    ann_path = folder / "instances_default.json"
    ann_path.write_text(json.dumps({"images": images, "annotations": anns,
                                    "categories": [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}]}))
    return folder, ann_path


# ----------------------------------------------------------------------------------------------------------------------
# Setup and image selection
# ----------------------------------------------------------------------------------------------------------------------
def test_init_creates_output_folder(tmp_path):
    ev = evaluator(tmp_path)
    assert ev.output_dir == tmp_path / "out" / "Holdout_Validation" and ev.output_dir.is_dir()
    assert len(ev.timestamp) == 15


@pytest.mark.parametrize("seasons, expected", [(["Winter"], [(WINTER, "Winter")]),
                                               (["Summer"], [(SUMMER, "Summer")]),
                                               (["Winter", "Summer"], [(WINTER, "Winter"), (SUMMER, "Summer")]),
                                               (["Spring"], [])])
def test_collect_eval_pairs(tmp_path, usgs_dataset, seasons, expected):
    folder, ann_path = usgs_dataset
    ev = evaluator(tmp_path, seasons)
    dataset = ev.dataset_util.load_images_and_annotations([str(folder)], [str(ann_path)], "Water")
    index = ev.dataset_util.build_annotation_index(dataset)
    pairs = ev._collect_eval_pairs(dataset, index, target_id=1)
    assert sorted((p.name, s) for p, _, s in pairs) == sorted(expected)
    assert all(m.sum() > 0 for _, m, _ in pairs)  # the winter image with soil only is left out


def test_build_centroid_prompt(tmp_path):
    mask = np.zeros((10, 10), np.uint8)
    mask[2:4, 6:10] = 1
    coords, labels = evaluator(tmp_path)._build_centroid_prompt(mask)
    assert coords.tolist() == [[7.5, 2.5]] and labels.tolist() == [1]
    assert evaluator(tmp_path)._build_centroid_prompt(np.zeros((4, 4))) == (None, None)


# ----------------------------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------------------------
def test_compute_metrics_known_counts(tmp_path):
    pred = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
    true = torch.tensor([1, 1, 0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
    m = evaluator(tmp_path)._compute_metrics(pred, true)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 6)
    assert (m["precision"], m["recall"], m["dice"], m["iou"], m["accuracy"]) == (0.6667, 0.6667, 0.6667, 0.5, 0.8)
    assert m["f1"] == m["dice"]


def test_compute_metrics_empty_prediction_and_truth(tmp_path):
    m = evaluator(tmp_path)._compute_metrics(torch.zeros(4), torch.zeros(4))
    assert (m["dice"], m["iou"], m["accuracy"]) == (0.0, 0.0, 1.0)


def test_aggregate(tmp_path):
    results = [{"accuracy": 1.0, "precision": 0.5, "recall": 0.5, "dice": 0.5, "iou": 0.25, "f1": 0.5},
               {"accuracy": 0.5, "precision": 1.0, "recall": 0.0, "dice": 0.0, "iou": 0.0, "f1": 0.0}]
    agg = evaluator(tmp_path, ["Winter", "Summer"])._aggregate(results)
    assert agg == {"accuracy": 0.75, "precision": 0.75, "recall": 0.25, "dice": 0.25, "iou": 0.125, "f1": 0.25,
                   "n_images": 2, "seasons": ["Winter", "Summer"]}


# ----------------------------------------------------------------------------------------------------------------------
# Output files
# ----------------------------------------------------------------------------------------------------------------------
def test_save_overlay_colors(tmp_path):
    ev = evaluator(tmp_path)
    true = torch.zeros(1, 1, 200, 400)
    pred = torch.zeros(1, 1, 200, 400)
    true[..., 150:, :100] = 1
    pred[..., 150:, :50] = 1            # true positive
    pred[..., 150:, 200:250] = 1        # false positive
    ev._save_overlay(np.full((200, 400, 3), 100, np.uint8), pred, true, WINTER, 0)
    files = list((ev.output_dir / "overlays").iterdir())
    assert [f.name for f in files] == [f"{ev.timestamp}_{WINTER[:-4]}_overlay.png"]
    panel = cv2.imread(str(files[0]))
    assert panel.shape == (200, 800, 3)
    right = panel[:, 400:]
    assert right[180, 20].argmax() == 1   # TP: green
    assert right[180, 220].argmax() == 2  # FP: red (BGR)
    assert right[180, 70, 0] > right[180, 70, 2]  # FN: cyan, more blue than red


def test_save_csv(tmp_path):
    ev = evaluator(tmp_path, ["Winter"])
    row = {"filename": WINTER, "season": "Winter", "accuracy": 0.8, "precision": 0.6667, "recall": 0.6667,
           "dice": 0.6667, "iou": 0.5, "f1": 0.6667, "tp": 2, "fp": 1, "fn": 1, "tn": 6, "path": "x"}
    path = ev._save_csv([row], ev._aggregate([row]), "MO_Hermann")
    assert path.name == f"{ev.timestamp}_MO_Hermann_holdout_metrics.csv"
    rows = list(csv.DictReader(open(path)))
    assert rows[0]["filename"] == WINTER and rows[0]["tp"] == "2" and "path" not in rows[0]
    assert rows[1]["filename"] == "AGGREGATE" and rows[1]["season"] == "Winter" and rows[1]["tp"] == ""


def test_save_report_pdf(tmp_path):
    pytest.importorskip("fpdf")
    ev = evaluator(tmp_path, ["Winter", "Summer"])
    results = [dict(season=s, accuracy=0.9, precision=0.8, recall=0.7, dice=0.75, iou=0.6, f1=0.75)
               for s in ("Winter", "Summer")]
    ev._save_report(ev._aggregate(results), results, "MO_Hermann", [], ev.output_dir / "metrics.csv")
    pdf = ev.output_dir / f"{ev.timestamp}_MO_Hermann_holdout_report.pdf"
    assert pdf.read_bytes().startswith(b"%PDF")


def test_run_requires_sam2(tmp_path):
    if importlib.util.find_spec("sam2") and importlib.util.find_spec("hydra"):
        pytest.skip("sam2 is installed")
    with pytest.raises(ImportError, match="sam2"):
        evaluator(tmp_path).run()

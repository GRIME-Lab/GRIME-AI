#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/holdout_evaluator.py: holdout-season image selection, prompts, metrics, overlays, CSV and PDF report, and
the full run against a checkpoint.

The full run uses a stand-in for sam2, hydra and omegaconf: a small predictor whose output is set by each test, so
the checkpoint loading, model build, per-image loop, skips, cancel and progress bar are all exercised without SAM 2. Images use real USGS names
(Missouri River at Hermann) so seasons come from the file names. Skipped when torch is not installed.
"""
import csv
import importlib.machinery
import importlib.util
import json
import sys
import types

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


# ----------------------------------------------------------------------------------------------------------------------
# Full run with a stand-in SAM 2
# ----------------------------------------------------------------------------------------------------------------------
class FakeModel:
    def __init__(self, log):
        self.log = log

    def load_state_dict(self, state, strict=True):
        self.log["loaded"] = (sorted(state), strict)

    def to(self, device):
        self.log["device"] = str(device)
        return self

    def eval(self):
        self.log["eval"] = True


class FakePredictor:
    """Answers predict() with log["answer"](image): (masks, scores, low_res_logits) or an exception to raise."""

    def __init__(self, log):
        self.log = log
        self.image = None

    def set_image(self, image):
        self.image = image
        self.log["images"].append(image.shape)

    def predict(self, point_coords, point_labels, multimask_output):
        self.log["prompts"].append((point_coords.tolist(), point_labels.tolist(), multimask_output))
        answer = self.log["answer"](self.image)
        if isinstance(answer, Exception):
            raise answer
        return answer


def predict_all(image):
    """Every pixel predicted as water, at a quarter of the image size (low-res logits)."""
    h, w = image.shape[:2]
    return np.ones((1, h, w), bool), np.array([0.9]), np.full((1, h // 4, w // 4), 10.0, np.float32)


class FakeProgress:
    def __init__(self):
        self.calls = []

    def setWindowTitle(self, title):
        self.calls.append(("title", title))

    def setRange(self, lo, hi):
        self.calls.append(("range", lo, hi))

    def setValue(self, value):
        self.calls.append(("value", value))

    def values(self):
        return [c[1] for c in self.calls if c[0] == "value"]


@pytest.fixture
def fake_sam2(tmp_path, monkeypatch):
    log = {"images": [], "prompts": [], "answer": predict_all}
    pkg = tmp_path / "fake_sam2" / "sam2"
    (pkg / "configs" / "sam2.1").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")

    class OmegaConf:
        @staticmethod
        def load(path):
            log["cfg_file"] = path
            return types.SimpleNamespace(model={"_target_": "sam2.SAM2Base", "image_size": 1024, "device": "cuda",
                                                "no_obj_embed_spatial": True,
                                                "use_signed_tpos_enc_to_obj_ptrs": True})

        @staticmethod
        def to_container(cfg, resolve=True):
            return dict(cfg)

        @staticmethod
        def create(cfg):
            log["cfg"] = cfg
            return cfg

    def instantiate(cfg, _recursive_=True):
        return FakeModel(log)

    sam2 = types.ModuleType("sam2")
    sam2.__spec__ = importlib.machinery.ModuleSpec("sam2", None, origin=str(pkg / "__init__.py"))
    predictor = types.ModuleType("sam2.sam2_image_predictor")
    predictor.SAM2ImagePredictor = lambda model: FakePredictor(log)
    omegaconf = types.ModuleType("omegaconf")
    omegaconf.OmegaConf = OmegaConf
    hydra = types.ModuleType("hydra")
    hydra_utils = types.ModuleType("hydra.utils")
    hydra_utils.instantiate = instantiate
    hydra.utils = hydra_utils
    for name, module in [("sam2", sam2), ("sam2.sam2_image_predictor", predictor), ("omegaconf", omegaconf),
                         ("hydra", hydra), ("hydra.utils", hydra_utils)]:
        monkeypatch.setitem(sys.modules, name, module)
    log["pkg"] = pkg
    return log


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "Hermann_sam2.torch"
    torch.save({"site_name": "MO_Hermann", "categories": [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}],
                "blob_filter_radius": 0.01, "model_state_dict": {"image_encoder.w": torch.zeros(2)}}, path)
    return path


def truth_masks(ev):
    """Ground-truth water masks by file name, as the evaluator builds them."""
    dataset = ev.dataset_util.load_images_and_annotations(ev.image_dirs, ev.annotation_paths, "Water")
    index = ev.dataset_util.build_annotation_index(dataset)
    return {p.name: m for p, m, _ in ev._collect_eval_pairs(dataset, index, 1)}


def run_evaluator(tmp_path, usgs_dataset, checkpoint, seasons=("Winter", "Summer"), category="Water", **kw):
    folder, ann_path = usgs_dataset
    ev = HoldoutEvaluator(str(checkpoint), [str(folder)], [str(ann_path)], list(seasons), category,
                          str(tmp_path / "out"), **kw)
    return ev, ev.run()


def test_run_end_to_end(tmp_path, usgs_dataset, checkpoint, fake_sam2):
    bar = FakeProgress()
    ev, agg = run_evaluator(tmp_path, usgs_dataset, checkpoint, progressBar=bar)
    assert fake_sam2["cfg_file"] == str(fake_sam2["pkg"] / "configs" / "sam2.1" / "sam2.1_hiera_l.yaml")
    assert fake_sam2["cfg"] == {"_target_": "sam2.SAM2Base", "image_size": 1024}
    assert fake_sam2["loaded"] == (["image_encoder.w"], False) and fake_sam2["eval"]
    assert fake_sam2["images"] == [(20, 20, 3), (20, 20, 3)]
    assert all(labels == [1] and multi is False for _, labels, multi in fake_sam2["prompts"])

    # Every pixel predicted: recall is perfect and precision is the water fraction of the image
    mask = truth_masks(ev)[WINTER]
    water = mask.sum() / mask.size
    assert agg["n_images"] == 2 and agg["seasons"] == ["Winter", "Summer"]
    assert agg["recall"] == 1.0 and agg["precision"] == pytest.approx(water, abs=1e-3)

    out = ev.output_dir
    with open(out / f"{ev.timestamp}_MO_Hermann_holdout_metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["filename"] for r in rows[:2]) == sorted([WINTER, SUMMER]) and rows[2]["filename"] == "AGGREGATE"
    assert {r["season"] for r in rows[:2]} == {"Winter", "Summer"}
    assert len(list((out / "overlays").iterdir())) == 2
    if importlib.util.find_spec("fpdf"):
        assert (out / f"{ev.timestamp}_MO_Hermann_holdout_report.pdf").is_file()
    assert bar.calls[0] == ("title", "Holdout Validation \u2014 MO_Hermann \u2014 Winter, Summer")
    assert ("range", 0, 2) in bar.calls and bar.values() == [0, 0, 1, 2]


def test_run_prediction_matches_truth(tmp_path, usgs_dataset, checkpoint, fake_sam2):
    folder, _ = usgs_dataset
    truth = {}

    def exact(image):
        mask = truth["mask"]
        return mask[None].astype(bool), np.array([0.8]), np.where(mask > 0, 10.0, -10.0)[None].astype(np.float32)

    ev = HoldoutEvaluator(str(checkpoint), [str(folder)], [str(usgs_dataset[1])], ["Winter"], "Water",
                          str(tmp_path / "out"), save_overlays=False)
    truth["mask"] = truth_masks(ev)[WINTER]
    fake_sam2["answer"] = exact
    agg = ev.run()
    assert (agg["dice"], agg["iou"], agg["precision"], agg["recall"], agg["n_images"]) == (1.0, 1.0, 1.0, 1.0, 1)
    assert not (ev.output_dir / "overlays").exists()


def test_run_unknown_category(tmp_path, usgs_dataset, checkpoint, fake_sam2):
    with pytest.raises(ValueError, match=r"'Sky' not found in checkpoint. Available: \['Water', 'Soil'\]"):
        run_evaluator(tmp_path, usgs_dataset, checkpoint, category="Sky")


def test_run_no_images_in_holdout_seasons(tmp_path, usgs_dataset, checkpoint, fake_sam2):
    ev, agg = run_evaluator(tmp_path, usgs_dataset, checkpoint, seasons=["Spring"])
    assert agg is None and fake_sam2["images"] == [] and list(ev.output_dir.iterdir()) == []


def test_run_cancelled(tmp_path, usgs_dataset, checkpoint, fake_sam2):
    folder, ann_path = usgs_dataset
    ev = HoldoutEvaluator(str(checkpoint), [str(folder)], [str(ann_path)], ["Winter", "Summer"], "Water",
                          str(tmp_path / "out"))
    ev.progress_bar_closed = True
    assert ev.run() is None and fake_sam2["images"] == [] and list(ev.output_dir.iterdir()) == []


def test_run_skips_failed_images_and_finishes_progress(tmp_path, usgs_dataset, checkpoint, fake_sam2):
    folder, _ = usgs_dataset
    (folder / WINTER).write_bytes(b"not an image")
    bar = FakeProgress()
    ev, agg = run_evaluator(tmp_path, usgs_dataset, checkpoint, progressBar=bar)
    assert agg["n_images"] == 1 and fake_sam2["images"] == [(20, 20, 3)]
    assert bar.values()[-1] == 2


@pytest.mark.parametrize("answer", [RuntimeError("CUDA out of memory"),
                                    (np.zeros((0, 20, 20), bool), np.array([]), np.zeros((0, 5, 5)))])
def test_run_with_no_usable_prediction_returns_none(tmp_path, usgs_dataset, checkpoint, fake_sam2, answer):
    fake_sam2["answer"] = lambda image: answer
    bar = FakeProgress()
    ev, agg = run_evaluator(tmp_path, usgs_dataset, checkpoint, progressBar=bar)
    assert agg is None and len(fake_sam2["prompts"]) == 2 and bar.values()[-1] == 2
    assert not list(ev.output_dir.glob("*.csv"))


def test_run_skips_image_without_centroid(tmp_path, usgs_dataset, checkpoint, fake_sam2, monkeypatch):
    monkeypatch.setattr(HoldoutEvaluator, "_build_centroid_prompt", lambda self, mask: (None, None))
    ev, agg = run_evaluator(tmp_path, usgs_dataset, checkpoint)
    assert agg is None and fake_sam2["prompts"] == []

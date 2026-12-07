#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/yolo_inference_engine.py: loading a trained YOLO checkpoint and its best.pt, turning detections into one
mask with confidence and class maps (overlapping detections go to the higher score), segmenting a folder (selected
categories, per-class masks, cancel, the counts returned to the segmentation dispatcher), and the saved overlay, mask,
heatmaps, panel, components and COCO file.

Ultralytics is replaced by a stand-in whose detections are set by each test, so which pixels and classes come out is
known. Skipped when torch is not installed.
"""
import csv
import importlib.machinery
import json
import os
import sys
import types

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import GRIME_AI.ml_core.yolo_inference_engine as yi  # noqa: E402

H, W = 40, 60
WATER, SOIL = {"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}


class Detections:
    """What the stand-in model returns for every image: (mask HxW in 0..1, confidence, class index) triples."""
    items = []
    fail = None
    calls = []


class _Masks:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)


class FakeYOLO:
    def __init__(self, path):
        self.path = path

    def __call__(self, image_path, conf=None, iou=None, verbose=False, device=None):
        Detections.calls.append((os.path.basename(image_path), conf, iou, device))
        if Detections.fail:
            raise RuntimeError(Detections.fail)
        if not Detections.items:
            return [types.SimpleNamespace(masks=None, boxes=None)]
        masks = torch.tensor(np.stack([m for m, _, _ in Detections.items]), dtype=torch.float32)
        conf_t = torch.tensor([c for _, c, _ in Detections.items])
        cls_t = torch.tensor([float(k) for _, _, k in Detections.items])
        return [types.SimpleNamespace(masks=_Masks(masks), boxes=types.SimpleNamespace(conf=conf_t, cls=cls_t))]


@pytest.fixture(autouse=True)
def fake_ultralytics(monkeypatch, tmp_path):
    mod = types.ModuleType("ultralytics")
    mod.YOLO = FakeYOLO
    mod.__spec__ = importlib.machinery.ModuleSpec("ultralytics", None, origin=str(tmp_path / "u" / "__init__.py"))
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    monkeypatch.setitem(sys.modules, "ultralytics.nn", types.ModuleType("ultralytics.nn"))
    monkeypatch.setitem(sys.modules, "ultralytics.nn.tasks", types.ModuleType("ultralytics.nn.tasks"))
    Detections.items, Detections.fail, Detections.calls = [], None, []


def band(top, bottom, value=1.0):
    m = np.zeros((H, W), np.float32)
    m[top:bottom] = value
    return m


def save_checkpoint(folder, best=True, **extra):
    weights = folder / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    ckpt = {"categories": [WATER, SOIL], "class_names": {0: "Water", 1: "Soil"}, "num_classes": 2,
            "cat_id_to_yolo": {1: 0, 2: 1}, "site_name": "Hermann", "base_model": "yolo"}
    ckpt.update(extra)
    path = weights / "Hermann_yolo.torch"
    torch.save(ckpt, path)
    if best:
        (weights / "best.pt").write_bytes(b"weights")
    return str(path)


def make_images(folder, names=("b.jpg", "a.png", "notes.txt")):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name.endswith(".txt"):
            (folder / name).write_text("x")
        else:
            cv2.imwrite(str(folder / name), np.full((H, W, 3), 100, np.uint8))
    return str(folder)


def engine(tmp_path, ckpt=None, **kw):
    ckpt = ckpt or save_checkpoint(tmp_path / "model")
    return yi.YOLOInferenceEngine("cpu", ckpt, str(tmp_path / "images"), str(tmp_path / "pred"), **kw)


class Wheel:
    def __init__(self, visible=True):
        self.visible, self.values = visible, []

    def isVisible(self):
        return self.visible

    def setRange(self, *a):
        self.range = a

    def setValue(self, v):
        self.values.append(v)

    def close(self):
        self.visible = False


# ----------------------------------------------------------------------------------------------------------------------
# Loading the model
# ----------------------------------------------------------------------------------------------------------------------
def test_load(tmp_path):
    e = engine(tmp_path, confidence_threshold=0.4, iou_threshold=0.5)
    assert e.predictions_output_path == str(tmp_path / "pred") + " (yolo)"
    assert e.model.path == os.path.join(str(tmp_path / "model" / "weights"), "best.pt")
    assert e.categories == [WATER, SOIL] and e.cat_id_to_yolo == {1: 0, 2: 1} and e.num_classes == 2


def test_best_pt_from_checkpoint_path(tmp_path):
    other = tmp_path / "elsewhere" / "best.pt"
    other.parent.mkdir()
    other.write_bytes(b"w")
    e = engine(tmp_path, save_checkpoint(tmp_path / "model", best=False, best_pt_path=str(other)))
    assert e.model.path == str(other)


def test_categories_rebuilt_from_class_names(tmp_path):
    e = engine(tmp_path, save_checkpoint(tmp_path / "model", categories=[], cat_id_to_yolo={5: 0}))
    assert e.categories == [{"id": 5, "name": "Water"}, {"id": 2, "name": "Soil"}]


@pytest.mark.parametrize("make, error, message", [
    (lambda p: str(p / "missing.torch"), FileNotFoundError, "Model checkpoint not found"),
    (lambda p: save_checkpoint(p / "model", best=False), FileNotFoundError, "best.pt not found"),
])
def test_load_errors(tmp_path, make, error, message):
    with pytest.raises(error, match=message):
        engine(tmp_path, make(tmp_path))


def test_not_a_grime_checkpoint(tmp_path):
    path = tmp_path / "plain.torch"
    torch.save({"model": "x"}, path)
    with pytest.raises(ValueError, match="does not appear to be a"):
        engine(tmp_path, str(path))


def test_ultralytics_not_installed(tmp_path, monkeypatch):
    ckpt = save_checkpoint(tmp_path / "model")
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(ImportError, match="pip install ultralytics"):
        engine(tmp_path, ckpt)


# ----------------------------------------------------------------------------------------------------------------------
# One image
# ----------------------------------------------------------------------------------------------------------------------
def test_overlapping_detections_go_to_the_higher_score(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(tmp_path)
    # Water: mask value 1.0 x confidence 0.3 = 0.3. Soil: mask value 0.9 x confidence 0.9 = 0.81 where they overlap.
    Detections.items = [(band(0, 20), 0.3, 0), (band(10, 30, 0.9), 0.9, 1)]
    combined, conf, cls, _ = e.segment_image(str(tmp_path / "images" / "a.jpg"))
    assert combined[0:30].all() and not combined[30:].any()
    assert (cls[5, 0], cls[15, 0], cls[25, 0], cls[35, 0]) == (0, 1, 1, -1)
    assert conf[5, 0] == pytest.approx(0.3) and conf[15, 0] == pytest.approx(0.81)
    assert Detections.calls[-1] == ("a.jpg", 0.25, 0.45, "cpu")


def test_image_without_detections(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    combined, conf, cls, _ = engine(tmp_path).segment_image(str(tmp_path / "images" / "a.jpg"))
    assert not combined.any() and not conf.any() and (cls == -1).all()


def test_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError, match="Image not found"):
        engine(tmp_path).segment_image(str(tmp_path / "nope.jpg"))


# ----------------------------------------------------------------------------------------------------------------------
# A folder
# ----------------------------------------------------------------------------------------------------------------------
def test_folder_outputs_and_counts(tmp_path):
    make_images(tmp_path / "images")
    e = engine(tmp_path)
    Detections.items = [(band(0, 10), 0.9, 0), (band(20, 30), 0.8, 1)]
    wheel = Wheel()
    result = e.run_yolo_inference(True, True, [WATER, SOIL], wheel)
    out = e.predictions_output_path
    assert result == {"predictor": e, "cancelled": False, "target_category_name": "Water, Soil",
                      "total_images_in_folder": 2, "images_processed": 2, "images_found": 2, "images_not_found": 0,
                      "images_skipped": 0, "skipped_file": None, "output_dir": out}
    assert wheel.visible and wheel.range == (0, 3) and wheel.values == [0, 1]       # the wheel stays open
    for base in ("a", "b"):
        for rel in (f"{base}_overlay.png", f"{base}_mask.png", os.path.join("heatmaps", f"{base}_heatmap_jet.png"),
                    os.path.join("panels", f"{base}_panel.png"), os.path.join("mask components",
                                                                            f"{base}_components.png"),
                    os.path.join("masks_Water", f"{base}_Water_mask.png"),
                    os.path.join("masks_Soil", f"{base}_Soil_mask.png")):
            assert os.path.isfile(os.path.join(out, rel)), rel
    assert os.path.isfile(os.path.join(out, "a.png"))
    soil = cv2.imread(os.path.join(out, "masks_Soil", "a_Soil_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert soil[25].all() and not soil[5].any()
    coco = json.loads(open(os.path.join(out, "predictions.json")).read())
    assert [os.path.basename(i["file_name"]) for i in coco["images"]] == ["a.png", "b.jpg"]


def test_only_selected_category_is_kept(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(tmp_path)
    Detections.items = [(band(0, 10), 0.9, 0), (band(20, 30), 0.8, 1)]
    e.run_yolo_inference(False, True, [SOIL], None)
    mask = cv2.imread(os.path.join(e.predictions_output_path, "a_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert mask[25].all() and not mask[5].any()
    assert not os.path.exists(os.path.join(e.predictions_output_path, "masks_Soil"))


def test_category_index_without_mapping(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(tmp_path, save_checkpoint(tmp_path / "model", cat_id_to_yolo={}))
    Detections.items = [(band(0, 10), 0.9, 0), (band(20, 30), 0.8, 1)]
    e.run_yolo_inference(False, True, [WATER, SOIL], None)
    water = cv2.imread(os.path.join(e.predictions_output_path, "masks_Water", "a_Water_mask.png"), 0)
    assert water[5].all() and not water[25].any()


def test_unknown_category_keeps_all_classes(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(tmp_path)
    Detections.items = [(band(0, 10), 0.9, 0)]
    result = e.run_yolo_inference(False, True, [{"id": 9, "name": "Sky"}], None)
    assert result["images_found"] == 1


def test_no_detection_writes_a_panel_only(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(tmp_path)
    result = e.run_yolo_inference(False, True, [WATER], None)
    out = e.predictions_output_path
    assert (result["images_found"], result["images_not_found"]) == (0, 1)
    assert os.path.isfile(os.path.join(out, "panels", "a_panel.png"))
    assert not os.path.exists(os.path.join(out, "a_overlay.png"))


def test_bad_images_skipped_and_failed_inference_counted(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    (tmp_path / "images" / "broken.jpg").write_bytes(b"not a jpeg")
    e = engine(tmp_path)
    Detections.fail = "CUDA out of memory"
    result = e.run_yolo_inference(False, True, [WATER], None)
    assert (result["images_found"], result["images_not_found"], result["images_processed"]) == (0, 1, 1)
    assert result["images_skipped"] == 1
    with open(result["skipped_file"], newline="") as f:
        assert [r[0] for r in csv.reader(f)] == ["image", "broken.jpg"]


def test_cancel(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg", "b.jpg", "c.jpg"))
    Detections.items = [(band(0, 10), 0.9, 0)]
    calls = iter([False, True, True])
    result = engine(tmp_path).run_yolo_inference(False, True, [WATER], None, cancel_check=lambda: next(calls))
    assert result["cancelled"] and result["images_processed"] == 1
    result = engine(tmp_path).run_yolo_inference(False, True, [WATER], Wheel(visible=False))
    assert result["cancelled"] and result["images_processed"] == 0


def test_heatmap_of_a_flat_map(tmp_path):
    e = engine(tmp_path)
    e._save_heatmaps(np.full((4, 4), 0.5, np.float32), str(tmp_path), "flat")
    assert cv2.imread(str(tmp_path / "heatmaps" / "flat_heatmap_gray.png"), 0).max() == 127

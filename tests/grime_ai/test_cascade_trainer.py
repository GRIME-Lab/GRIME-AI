#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# test_cascade_trainer.py
#
# Tests for appcore/ml_core/cascade_trainer.py (CascadeTrainer). No GPU or
# training needed: SAM2Trainer, MLModelTraining and the models root folder are
# replaced with stand-ins that write small checkpoints the way the real ones
# do. The split check runs the real MultiCocoTargetDataset on a small COCO
# file, and the cascade file, validation CSV and model card are written by the
# real code.
#
# Test images carry their ground truth in the red channel (255 = target), so
# the stand-in cascade engine used for validation scoring returns known masks.
#
#   pytest test_cascade_trainer.py -v

import csv
import json
import os
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from appcore.ml_core.cascade_prompts import prompt_settings_from_config
import appcore.ml_core.cascade_inference_engine as cascade_inference_engine
from appcore.ml_core.cascade_trainer import CascadeTrainer, CascadeTrainingError, CASCADE_FORMAT_VERSION

H, W = 64, 96
SITE = "TestSite"
N_IMAGES, N_VAL = 10, 2
CATEGORIES = [{"id": 1, "name": "water"}, {"id": 2, "name": "sky"}]


# ======================================================================================================================
# Training data: images and one COCO annotation file
# ======================================================================================================================
def _make_dataset(root):
    folder = os.path.join(root, "images")
    os.makedirs(folder)
    coco = {"images": [], "annotations": [], "categories": CATEGORIES}
    for i in range(N_IMAGES):
        name = f"img_{i:03d}.png"
        img = np.zeros((H, W, 3), np.uint8)
        img[20:40, :, 0] = 255                                # water band, in the red channel
        Image.fromarray(img).save(os.path.join(folder, name))
        coco["images"].append({"id": i + 1, "file_name": name, "height": H, "width": W})
        coco["annotations"].append({"id": i + 1, "image_id": i + 1, "category_id": 1, "iscrowd": 0,
                                    "area": 20 * W, "bbox": [0, 20, W, 20],
                                    "segmentation": [[0, 20, W - 1, 20, W - 1, 39, 0, 39]]})
    ann = os.path.join(root, "annotations.json")
    with open(ann, "w") as f:
        json.dump(coco, f)
    return folder, ann


def _site_config(folder, ann, categories=("water",), **extra):
    cfg = {
        "siteName": SITE,
        "Path": [{"directoryPaths": {"folders": [folder], "annotations": [ann]}}],
        "train_model": {"TRAINING_CATEGORIES": [{"label_name": c} for c in categories]},
    }
    cfg.update(extra)
    return cfg


# ======================================================================================================================
# Stand-ins for SAM2Trainer and MLModelTraining
# ======================================================================================================================
class _FakeDatasetUtil:
    @staticmethod
    def load_true_mask(path, annotation_index, mode="binary", target_id=None):
        with Image.open(path) as im:
            return (np.array(im.convert("RGB"))[..., 0] == 255).astype(np.uint8)


class _FakeSAM2Trainer:
    instances = []
    extra_train_image = None          # an image the annotation files do not hold
    target_written = None             # checkpoint target, when a test needs it to differ

    def __init__(self, cfg, parent_widget=None, site_config=None, model_output_folder=None):
        self.site_config = site_config
        self.model_output_folder = model_output_folder
        self.categories = CATEGORIES
        self.dataset_util = _FakeDatasetUtil()
        self.annotation_index = None
        self.sam2_model = object()
        self.best_eval = {"val_iou": 0.8}
        self._best = None
        _FakeSAM2Trainer.instances.append(self)

    def run_training_pipeline(self):
        os.makedirs(self.model_output_folder, exist_ok=True)
        folder = self.site_config["Path"][0]["directoryPaths"]["folders"][0]
        images = [os.path.join(folder, f"img_{i:03d}.png") for i in range(N_IMAGES)]
        self.train_images, self.val_images = images[:-N_VAL], images[-N_VAL:]
        if self.extra_train_image:
            self.train_images.append(os.path.join(folder, self.extra_train_image))
        entry = lambda p: {"root": "root_0", "relative_path": os.path.basename(p),
                           "file_name": os.path.basename(p), "bytes": 0, "sha256": None}
        self.split_manifest = {"schema": "grime-ai/training-split-manifest", "schema_version": "1.0",
                               "site_name": SITE, "dataset_roots": {"root_0": folder},
                               "counts": {"train": len(self.train_images), "val": len(self.val_images)},
                               "train": [entry(p) for p in self.train_images],
                               "val": [entry(p) for p in self.val_images]}
        self.split_manifest_path = os.path.join(self.model_output_folder, "split_manifest.json")
        with open(self.split_manifest_path, "w") as f:
            json.dump(self.split_manifest, f)
        target = self.target_written or self.site_config["train_model"]["TRAINING_CATEGORIES"][0]["label_name"]
        self._best = os.path.join(self.model_output_folder, "sam2_best.torch")
        torch.save({"base_model": "sam2", "target_category_name": target, "categories": CATEGORIES,
                    "prompt_protocol": {"mode": self.site_config["train_prompt_mode"]},
                    "model_state_dict": {"w": torch.zeros(2)}}, self._best)

    def get_best_checkpoint_path(self):
        return self._best


class _FakeMLModelTraining:
    instances = []
    target_written = None

    def __init__(self, cfg, parent_widget=None, site_config=None):
        self.site_config = site_config
        self.split_images = None
        self.segformer_trainer = None
        _FakeMLModelTraining.instances.append(self)

    def build_unique_categories(self, anns):
        return CATEGORIES

    def build_segformer_setup(self):
        return {"epochs": 1}, {"lora_r": 4}

    def run_segformer(self, folders, anns, cfg, split_images=None, **lora_kwargs):
        self.split_images = split_images
        target = self.target_written or self.site_config["train_model"]["TRAINING_CATEGORIES"][0]["label_name"]
        path = os.path.join(self.model_output_folder, "segformer_best.torch")
        torch.save({"base_model": "segformer", "target_category_name": target, "threshold": 0.5,
                    "model_state_dict": {"w": torch.zeros(2)},
                    "optimizer_state_dict": {"big": torch.zeros(4)},
                    "scaler_state_dict": {"scale": 1.0}}, path)
        self.segformer_trainer = types.SimpleNamespace(best_checkpoints=[(0.9, 1, path)])


class _FakeCascadeEngine:
    """Validation scoring stand-in: the cascade returns the ground truth, SegFormer alone returns nothing."""
    fail = False

    def __init__(self, device, cascade_model, input_dir, output_dir, use_tta=False):
        if _FakeCascadeEngine.fail:
            raise RuntimeError("scoring failed on purpose")
        ck = torch.load(cascade_model, map_location="cpu", weights_only=False)
        assert ck["base_model"] == "cascade"

    def predict(self, img):
        gt = (img[..., 0] == 255).astype(np.uint8)
        return {"mask": gt, "segformer_mask": np.zeros_like(gt), "agreement_iou": 0.0}


@pytest.fixture
def stand_ins(monkeypatch, tmp_path):
    for cls in (_FakeSAM2Trainer, _FakeMLModelTraining):
        cls.instances.clear()
        cls.target_written = None
    _FakeSAM2Trainer.extra_train_image = None
    _FakeCascadeEngine.fail = False

    models_root = str(tmp_path / "Models")
    rm = types.ModuleType("appcore.recipe_manager.recipe_manager")
    rm.get_models_root = lambda: models_root
    st = types.ModuleType("appcore.ml_core.sam2_trainer")
    st.SAM2Trainer = _FakeSAM2Trainer
    mt = types.ModuleType("appcore.ml_core.ml_model_training")
    mt.MLModelTraining = _FakeMLModelTraining
    monkeypatch.setitem(sys.modules, "appcore.recipe_manager.recipe_manager", rm)
    monkeypatch.setitem(sys.modules, "appcore.ml_core.sam2_trainer", st)
    monkeypatch.setitem(sys.modules, "appcore.ml_core.ml_model_training", mt)
    monkeypatch.setattr(cascade_inference_engine, "CascadeInferenceEngine", _FakeCascadeEngine)
    return models_root


@pytest.fixture
def config(tmp_path):
    folder, ann = _make_dataset(str(tmp_path / "data"))
    return _site_config(folder, ann)


@pytest.fixture
def trained(stand_ins, config):
    trainer = CascadeTrainer(cfg=None, site_config=config)
    path = trainer.run_training_pipeline()
    return trainer, path


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


# ======================================================================================================================
# Setup
# ======================================================================================================================
@pytest.mark.parametrize("categories", [(), ("water", "sky")])
def test_exactly_one_category_is_required(stand_ins, tmp_path, categories):
    folder, ann = _make_dataset(str(tmp_path / "data"))
    with pytest.raises(CascadeTrainingError, match="one category at a time"):
        CascadeTrainer(site_config=_site_config(folder, ann, categories))


def test_site_config_is_required():
    with pytest.raises(CascadeTrainingError, match="No site configuration"):
        CascadeTrainer()


def test_folder_without_its_annotation_file_is_rejected(stand_ins, config):
    config["Path"][0]["directoryPaths"]["annotations"] = []
    trainer = CascadeTrainer(site_config=config)
    with pytest.raises(CascadeTrainingError, match="1 image folder"):
        trainer.run_training_pipeline()


# ======================================================================================================================
# Training
# ======================================================================================================================
def test_sam2_trains_in_cascade_prompt_mode(trained):
    sam2 = _FakeSAM2Trainer.instances[0]
    assert sam2.site_config["train_prompt_mode"] == "cascade"
    assert sam2.site_config["val_prompt_mode"] == "cascade"
    assert os.path.basename(sam2.model_output_folder) == "sam2"


def test_segformer_trains_on_the_sam2_split(trained):
    sam2, mlt = _FakeSAM2Trainer.instances[0], _FakeMLModelTraining.instances[0]
    assert mlt.split_images == {"train": sam2.train_images, "val": sam2.val_images}
    assert os.path.basename(mlt.model_output_folder) == "segformer"


def test_split_mismatch_stops_before_segformer_trains(stand_ins, config):
    _FakeSAM2Trainer.extra_train_image = "not_annotated.png"
    trainer = CascadeTrainer(site_config=config)
    with pytest.raises(CascadeTrainingError, match=f"found {N_IMAGES - N_VAL} of the {N_IMAGES - N_VAL + 1}"):
        trainer.run_training_pipeline()
    assert _FakeMLModelTraining.instances == []


@pytest.mark.parametrize("which", ["sam2", "segformer"])
def test_checkpoint_for_another_target_is_rejected(stand_ins, config, which):
    (_FakeSAM2Trainer if which == "sam2" else _FakeMLModelTraining).target_written = "sky"
    trainer = CascadeTrainer(site_config=config)
    with pytest.raises(CascadeTrainingError, match="segments 'sky', not 'water'"):
        trainer.run_training_pipeline()


def test_image_listed_twice_in_annotation_file_is_counted_once(stand_ins, config):
    ann = config["Path"][0]["directoryPaths"]["annotations"][0]
    with open(ann) as f:
        coco = json.load(f)
    dup = dict(coco["images"][0], id=999)                     # img_000.png listed a second time
    coco["images"].append(dup)
    coco["annotations"].append(dict(coco["annotations"][0], id=999, image_id=999))
    with open(ann, "w") as f:
        json.dump(coco, f)
    trainer = CascadeTrainer(site_config=config)
    assert os.path.isfile(trainer.run_training_pipeline())


def test_repeated_entry_uses_the_last_one_like_sam2(tmp_path):
    from appcore.ml_core.coco_segmentation_datasets import MultiCocoTargetDataset
    folder, ann = _make_dataset(str(tmp_path / "data"))
    with open(ann) as f:
        coco = json.load(f)
    coco["images"].append(dict(coco["images"][0], id=999))
    coco["annotations"].append(dict(coco["annotations"][0], id=999, image_id=999))
    with open(ann, "w") as f:
        json.dump(coco, f)
    ds = MultiCocoTargetDataset([folder], [ann], "water", input_size=32, split="val",
                                include_images=[os.path.join(folder, "img_000.png")])
    assert len(ds) == 1 and ds.entries[0][1] == 999


# ======================================================================================================================
# The cascade file
# ======================================================================================================================
def test_one_cascade_file_in_the_run_folder(trained, stand_ins):
    trainer, path = trained
    run = f"{trainer.formatted_time}_{SITE}"
    assert path == os.path.join(stand_ins, "cascade", run, f"{run}_water_cascade.torch")
    assert os.path.isfile(path) and not os.path.exists(path + ".tmp")
    assert trainer.get_best_checkpoint_path() == path


def test_cascade_file_contents(trained, config):
    trainer, path = trained
    ck = _load(path)
    assert ck["base_model"] == "cascade"
    assert ck["cascade_format_version"] == CASCADE_FORMAT_VERSION
    assert ck["run_id"] == f"{trainer.formatted_time}_{SITE}"
    assert ck["target_category_name"] == "water"
    assert ck["categories"] == CATEGORIES
    assert ck["prompt_settings"] == prompt_settings_from_config(config)
    assert ck["split_manifest"] == _FakeSAM2Trainer.instances[0].split_manifest
    assert ck["training_split_manifest"] == "split_manifest.json"
    assert ck["sam2"]["base_model"] == "sam2" and "model_state_dict" in ck["sam2"]
    assert ck["segformer"]["base_model"] == "segformer" and "model_state_dict" in ck["segformer"]


def test_segformer_optimizer_state_is_not_saved(trained):
    seg = _load(trained[1])["segformer"]
    assert "optimizer_state_dict" not in seg and "scaler_state_dict" not in seg
    assert seg["threshold"] == 0.5


def test_prompt_settings_from_the_site_config_are_saved(stand_ins, config):
    config["cascade_num_positive_points"] = 5
    config["cascade_flag_iou"] = 0.6
    trainer = CascadeTrainer(site_config=config)
    ck = _load(trainer.run_training_pipeline())
    assert ck["prompt_settings"]["cascade_num_positive_points"] == 5
    assert ck["prompt_settings"]["cascade_flag_iou"] == 0.6


# ======================================================================================================================
# Validation scores and model card
# ======================================================================================================================
def test_validation_scores_written_to_csv_and_model_file(trained):
    trainer, path = trained
    ck = _load(path)
    assert ck["validation"]["images"] == N_VAL
    assert ck["validation"]["mean"]["cascade_dice"] == pytest.approx(1.0)
    assert ck["validation"]["mean"]["segformer_dice"] == pytest.approx(0.0)

    assert os.path.basename(trainer.validation_file) == \
        f"{trainer.formatted_time}_{SITE}_water_cascade_validation.csv"
    with open(trainer.validation_file, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["image", "cascade_dice", "cascade_iou", "segformer_dice", "segformer_iou",
                       "segformer_final_iou"]
    assert [r[0] for r in rows[1:-1]] == [f"img_{i:03d}.png" for i in range(N_IMAGES - N_VAL, N_IMAGES)]
    assert rows[-1][0] == "MEAN" and float(rows[-1][1]) == pytest.approx(1.0)


def test_model_file_kept_when_scoring_fails(stand_ins, config):
    _FakeCascadeEngine.fail = True
    trainer = CascadeTrainer(site_config=config)
    path = trainer.run_training_pipeline()
    assert os.path.isfile(path)
    assert _load(path)["validation"] is None
    assert trainer.validation_file is None


def test_model_card_written_beside_the_model(trained):
    trainer, path = trained
    assert trainer.model_card_path == path.replace("_cascade.torch", "_cascade_model_card.md")
    assert os.path.isfile(trainer.model_card_path)


@pytest.mark.parametrize("pred, gt, dice, iou", [
    ([1, 1, 0, 0], [1, 1, 0, 0], 1.0, 1.0),
    ([1, 1, 0, 0], [0, 0, 1, 1], 0.0, 0.0),
    ([1, 1, 1, 1], [1, 1, 0, 0], 2 / 3, 0.5),
    ([0, 0, 0, 0], [0, 0, 0, 0], 1.0, 1.0),
])
def test_dice_iou(pred, gt, dice, iou):
    d, i = CascadeTrainer._dice_iou(np.array(pred), np.array(gt))
    assert d == pytest.approx(dice) and i == pytest.approx(iou)

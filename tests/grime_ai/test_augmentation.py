#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 8, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# test_augmentation.py
#
# Tests for training augmentation:
#   - appcore/ml_core/augmentation.py (settings, image selection, SAM2 transforms)
#   - SegFormer: maybe_augment() percentage gate, SegFormerConfig defaults
#   - SAM2: SAM2Trainer._augmented_entry()
#   - model card rows
#
#   pytest test_augmentation.py -v

import random

import numpy as np
import pytest
import torch

from appcore.dialogs.ML_image_processing.model_config_manager import ModelConfigManager
from appcore.ml_core.augmentation import (AUGMENTATION_KEYS, augmentation_settings, augmentation_summary,
                                          pick_images_to_augment, draw_params, augment_image_mask,
                                          transform_points, mask_region_centers)

H, W = 120, 160
NO_CHANGE = {"hflip": False, "vflip": False, "angle": 0.0, "brightness": 1.0, "contrast": 1.0}


def _params(**kw):
    p = dict(NO_CHANGE)
    p.update(kw)
    return p


def _on(**kw):
    s = augmentation_settings({"use_augmentation": True})
    s.update(kw)
    return s


def _square(x, y, r=2):
    """Image and mask with one small bright square centered at (x, y)."""
    img = np.zeros((H, W, 3), np.uint8)
    mask = np.zeros((H, W), np.uint8)
    img[y - r:y + r + 1, x - r:x + r + 1] = 255
    mask[y - r:y + r + 1, x - r:x + r + 1] = 1
    return img, mask


# ======================================================================================================================
# Settings
# ======================================================================================================================
def test_defaults_are_off_with_flips_off():
    s = augmentation_settings({})
    assert s["use_augmentation"] is False
    assert s["augmentation_percent"] == 25
    assert s["aug_horizontal_flip"] == 0 and s["aug_vertical_flip"] == 0
    for k in AUGMENTATION_KEYS:
        if k != "use_augmentation":
            assert s[k] == float(ModelConfigManager.get_default(k))


def test_settings_come_from_config_and_missing_values_use_defaults():
    s = augmentation_settings({"use_augmentation": True, "augmentation_percent": 40, "aug_rotation": None})
    assert s["use_augmentation"] and s["augmentation_percent"] == 40
    assert s["aug_rotation"] == float(ModelConfigManager.get_default("aug_rotation"))


def test_summary():
    assert augmentation_summary(None) == "Not recorded"
    assert augmentation_summary(augmentation_settings({})) == "Off"
    text = augmentation_summary(_on(aug_horizontal_flip=0.5))
    assert text.startswith("On: 25% of training images per epoch")
    assert "flips: horizontal" in text and "vertical" not in text


# ======================================================================================================================
# Which images are augmented
# ======================================================================================================================
def test_nothing_is_picked_when_off():
    assert pick_images_to_augment(range(40), augmentation_settings({}), random.Random(1)) == set()


def test_percentage_of_images_is_picked():
    picked = pick_images_to_augment(range(40), _on(augmentation_percent=25), random.Random(1))
    assert len(picked) == 10 and picked <= set(range(40))


def test_a_new_set_is_drawn_each_epoch_and_every_image_is_reached():
    rng = random.Random(7)
    s = _on(augmentation_percent=25)
    epochs = [pick_images_to_augment(range(40), s, rng) for _ in range(20)]
    assert len({frozenset(e) for e in epochs}) > 1
    assert set().union(*epochs) == set(range(40))


# ======================================================================================================================
# SAM2 transforms: image, mask and points move together
# ======================================================================================================================
@pytest.mark.parametrize("params", [
    _params(hflip=True),
    _params(vflip=True),
    _params(angle=30.0),
    _params(angle=-12.5),
    _params(hflip=True, angle=20.0),
    _params(hflip=True, vflip=True, angle=-40.0),
])
def test_points_move_with_the_image(params):
    x, y = 110, 40
    img, mask = _square(x, y)
    img2, mask2 = augment_image_mask(img, mask, params)
    (cx, cy), = mask_region_centers(mask2)
    moved, kept = transform_points([[x, y]], params, W, H)
    assert kept == [0]
    assert moved[0] == pytest.approx([cx, cy], abs=1.0)
    ys, xs = np.nonzero(img2[..., 0] > 127)
    assert [xs.mean(), ys.mean()] == pytest.approx([cx, cy], abs=1.0)


def test_mask_stays_zero_or_one_after_rotation():
    _, mask = _square(80, 60, r=20)
    _, m2 = augment_image_mask(np.zeros((H, W, 3), np.uint8), mask, _params(angle=33.0))
    assert set(np.unique(m2)) <= {0, 1}


def test_brightness_changes_the_image_only():
    img = np.full((H, W, 3), 100, np.uint8)
    _, mask = _square(80, 60)
    img2, mask2 = augment_image_mask(img, mask, _params(brightness=0.5))
    assert img2.mean() == pytest.approx(50, abs=1)
    assert np.array_equal(mask2, mask)


def test_point_rotated_out_of_the_frame_is_dropped():
    moved, kept = transform_points([[2, 2], [80, 60]], _params(angle=45.0), W, H)
    assert kept == [1] and len(moved) == 1


def test_draw_params_respects_settings():
    rng = random.Random(3)
    s = _on(aug_horizontal_flip=0.0, aug_vertical_flip=0.0, aug_rotation=0.0, aug_brightness=0.0, aug_contrast=0.0)
    assert draw_params(s, rng) == NO_CHANGE
    s = _on(aug_horizontal_flip=1.0, aug_rotation=10.0, aug_brightness=0.2)
    p = draw_params(s, rng)
    assert p["hflip"] and abs(p["angle"]) <= 10 and 0.8 <= p["brightness"] <= 1.2


# ======================================================================================================================
# SegFormer
# ======================================================================================================================
class _Cfg:
    def __init__(self, use, pct):
        self.use_augmentation, self.augmentation_percent = use, pct
        self.aug_horizontal_flip, self.aug_vertical_flip = 1.0, 0.0
        self.aug_rotation, self.aug_brightness, self.aug_contrast = 0.0, 0.0, 0.0


def _count_augmented(cfg, split="train", n=200):
    from appcore.ml_core.coco_segmentation_datasets import maybe_augment
    img = torch.zeros(3, 8, 8)
    img[:, :, 0] = 1.0                         # left column lit; a flip moves it right
    mask = torch.zeros(8, 8, dtype=torch.long)
    flipped = 0
    for _ in range(n):
        out, _ = maybe_augment(img.clone(), mask.clone(), split, cfg)
        flipped += int(out[0, 0, -1] > 0.5)
    return flipped


def test_segformer_augments_the_set_percentage():
    random.seed(11)
    assert _count_augmented(_Cfg(True, 0)) == 0
    assert _count_augmented(_Cfg(True, 100)) == 200
    assert 30 <= _count_augmented(_Cfg(True, 25)) <= 70


def test_segformer_never_augments_when_off_or_in_validation():
    assert _count_augmented(_Cfg(False, 100)) == 0
    assert _count_augmented(_Cfg(True, 100), split="val") == 0


def test_segformer_config_defaults_are_off():
    from appcore.ml_core.segformer_trainer import SegFormerConfig
    c = SegFormerConfig()
    assert c.use_augmentation is False and c.aug_horizontal_flip == 0 and c.aug_vertical_flip == 0
    assert c.augmentation_percent == 25


# ======================================================================================================================
# SAM2
# ======================================================================================================================
class _FakePredictor:
    def __init__(self):
        self.images = []

    def set_image(self, img):
        self.images.append(img)
        self._features = {"image_embed": torch.ones(1, 4, 2, 2),
                          "high_res_feats": [torch.ones(1, 2, 4, 4), torch.ones(1, 2, 8, 8)]}
        self._orig_hw = [img.shape[:2]]


def _entry(mask):
    return {"image_embed": torch.zeros(1, 4, 2, 2), "high_res_feats": [], "orig_hw": [(H, W)],
            "true_mask": mask, "positive_coords": mask_region_centers(mask),
            "negative_coords": [[10.0, 100.0]]}


def test_sam2_augmented_entry(tmp_path, without_sam2_package):
    from PIL import Image
    from appcore.ml_core.sam2_trainer import SAM2Trainer
    img, mask = _square(110, 40, r=4)
    path = str(tmp_path / "a.png")
    Image.fromarray(img).save(path)
    pred = _FakePredictor()
    e = SAM2Trainer._augmented_entry(None, path, _entry(mask), _params(hflip=True), pred)
    assert e["augmented"] and len(pred.images) == 1
    assert e["positive_coords"][0] == pytest.approx([W - 1 - 110, 40], abs=0.5)
    assert e["negative_coords"] == [[W - 1 - 10.0, 100.0]]
    assert np.array_equal(e["true_mask"], mask[:, ::-1])
    assert e["image_embed"].sum() > 0                  # encoded again, not the cached embedding


def test_sam2_keeps_the_original_when_the_image_cannot_be_read(tmp_path, without_sam2_package):
    from appcore.ml_core.sam2_trainer import SAM2Trainer
    _, mask = _square(80, 60)
    original = _entry(mask)
    e = SAM2Trainer._augmented_entry(None, str(tmp_path / "missing.png"), original, _params(hflip=True),
                                     _FakePredictor())
    assert e is original


def test_sam2_keeps_the_original_when_rotation_removes_the_target(tmp_path, without_sam2_package):
    from PIL import Image
    from appcore.ml_core.sam2_trainer import SAM2Trainer
    img, mask = _square(2, 2, r=1)
    path = str(tmp_path / "a.png")
    Image.fromarray(img).save(path)
    original = _entry(mask)
    assert SAM2Trainer._augmented_entry(None, path, original, _params(angle=45.0), _FakePredictor()) is original


# ======================================================================================================================
# Model cards
# ======================================================================================================================
def test_model_card_lists_augmentation():
    from appcore.ml_core.model_card import _augmentation_text
    assert _augmentation_text(None) == "Not recorded"
    assert _augmentation_text(augmentation_settings({})) == "Off"
    assert _augmentation_text(_on()).startswith("On: 25%")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 8, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# test_segformer_input_size.py
#
# Tests for the SegFormer input size setting (segformer_input_size):
#   - appcore/ml_core/segformer_sizing.py (size rule, checkpoint keys, older checkpoints)
#   - coco_segmentation_datasets.py (aspect kept, size-grouped batches)
#   - segformer_inference_engine.py (predicts at the checkpoint's size)
#   - cascade_prompts.degrade_mask (reduces to SegFormer's output size)
#   - SegFormerConfig and ModelConfigManager defaults, report and model card text
#
#   pytest test_segformer_input_size.py -v

import json
import os
import random

import cv2
import numpy as np
import pytest
import torch

from appcore.dialogs.ML_image_processing.model_config_manager import ModelConfigManager
from appcore.ml_core import segformer_sizing as sz


# ======================================================================================================================
# Size rule
# ======================================================================================================================
def test_aspect_kept_and_not_enlarged():
    # Platte frames: 960 x 624. Below the setting, the image keeps its own size
    # (rounded to the encoder stride).
    assert sz.input_size(960, 624, 1024) == (960, 640)
    # Above the setting, the long side becomes the setting.
    w, h = sz.input_size(1920, 1080, 1024)
    assert w == 1024 and h == 576
    # Portrait image: the long side is the height.
    assert sz.input_size(624, 960, 512) == (320, 512)


def test_sides_are_multiples_of_the_encoder_stride():
    for (w, h) in [(960, 624), (1280, 720), (640, 480), (1000, 333), (33, 1000)]:
        for s in (256, 512, 768, 1024, 2048):
            tw, th = sz.input_size(w, h, s)
            assert tw % sz.SIZE_MULTIPLE == 0 and th % sz.SIZE_MULTIPLE == 0
            assert tw >= sz.SIZE_MULTIPLE and th >= sz.SIZE_MULTIPLE
            assert max(tw, th) <= max(s, max(w, h)) + sz.SIZE_MULTIPLE


def test_aspect_ratio_close_to_the_image():
    for (w, h) in [(960, 624), (1280, 720), (640, 480)]:
        tw, th = sz.input_size(w, h, 1024)
        assert abs((tw / th) - (w / h)) / (w / h) < 0.05


def test_output_size_is_a_quarter():
    assert sz.output_size(960, 624, 1024) == (240, 160)


def test_older_checkpoint_uses_the_old_square_size():
    assert sz.input_size(960, 624, None) == (sz.LEGACY_SQUARE_SIZE, sz.LEGACY_SQUARE_SIZE)
    assert sz.checkpoint_input_size({"backbone_size": "b3"}) is None
    assert sz.checkpoint_input_size({sz.CKPT_INPUT_SIZE: 768,
                                     sz.CKPT_SIZE_RULE: sz.SIZE_RULE_KEEP_ASPECT}) == 768


def test_bad_values_are_refused():
    with pytest.raises(ValueError):
        sz.input_size(0, 624, 1024)
    with pytest.raises(ValueError):
        sz.input_size(960, 624, 16)


def test_describe():
    assert sz.describe(1024) == "1024 px long side (aspect kept)"
    assert sz.describe(None) == "512 x 512 square"


# ======================================================================================================================
# Defaults
# ======================================================================================================================
def test_default_setting_and_config():
    from appcore.dialogs.ML_image_processing import model_config_manager as mcm
    from appcore.ml_core.segformer_trainer import SegFormerConfig
    assert ModelConfigManager.get_default("segformer_input_size") == 1024
    assert "segformer_input_size" in mcm.DEFAULTED_KEYS
    assert "cascade_degrade_coarse_size" not in mcm.DEFAULTED_KEYS
    assert SegFormerConfig().input_size == 1024
    assert not hasattr(SegFormerConfig(), "image_size")


# ======================================================================================================================
# Dataset and batches
# ======================================================================================================================
def _make_coco(folder, sizes, name="instances_default.json"):
    """One image per (w, h) with a water rectangle in its left half."""
    os.makedirs(folder, exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "water"}]}
    for i, (w, h) in enumerate(sizes):
        fname = f"img_{i:03d}.png"
        img = np.full((h, w, 3), 120, np.uint8)
        cv2.imwrite(os.path.join(folder, fname), img)
        coco["images"].append({"id": i + 1, "file_name": fname, "width": w, "height": h})
        poly = [0, 0, w // 2, 0, w // 2, h - 1, 0, h - 1]
        coco["annotations"].append({"id": i + 1, "image_id": i + 1, "category_id": 1,
                                    "segmentation": [poly], "iscrowd": 0,
                                    "bbox": [0, 0, w // 2, h], "area": (w // 2) * h})
    ann = os.path.join(folder, name)
    with open(ann, "w") as f:
        json.dump(coco, f)
    return ann


def test_dataset_keeps_aspect(tmp_path):
    from appcore.ml_core.coco_segmentation_datasets import MultiCocoTargetDataset
    folder = str(tmp_path / "a")
    ann = _make_coco(folder, [(960, 624), (960, 624)])
    ds = MultiCocoTargetDataset([folder], [ann], "water", input_size=512, split="val",
                                include_images=[os.path.join(folder, f"img_00{i}.png") for i in range(2)])
    img_t, mask_t = ds[0]
    assert tuple(img_t.shape) == (3, 320, 512)
    assert tuple(mask_t.shape) == (320, 512)
    assert ds.model_input_sizes() == [(512, 320), (512, 320)]
    # Water is the left half at the model's size too.
    m = mask_t.numpy()
    assert m[:, :250].mean() > 0.99 and m[:, 262:].mean() < 0.01


def test_sizes_come_from_the_file_when_the_entry_has_none(tmp_path):
    from appcore.ml_core.coco_segmentation_datasets import stored_image_size
    folder = str(tmp_path / "b")
    _make_coco(folder, [(640, 480)])
    assert stored_image_size(folder, {"file_name": "img_000.png"}) == (640, 480)


def test_batches_hold_one_size(tmp_path):
    from appcore.ml_core.coco_segmentation_datasets import SizeGroupedBatchSampler
    sizes = [(512, 320)] * 5 + [(512, 288)] * 3
    g = torch.Generator().manual_seed(1)
    sampler = SizeGroupedBatchSampler(sizes, batch_size=2, shuffle=True, generator=g)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 3 + 2
    assert sorted(i for b in batches for i in b) == list(range(8))
    for b in batches:
        assert len({sizes[i] for i in b}) == 1
    # Validation order is fixed.
    val = SizeGroupedBatchSampler(sizes, batch_size=2, shuffle=False)
    assert list(val) == list(val)


def test_loader_stacks_mixed_folders(tmp_path):
    from torch.utils.data import DataLoader
    from appcore.ml_core.coco_segmentation_datasets import MultiCocoTargetDataset, SizeGroupedBatchSampler
    fa, fb = str(tmp_path / "cam_a"), str(tmp_path / "cam_b")
    ann_a = _make_coco(fa, [(960, 624)] * 3)
    ann_b = _make_coco(fb, [(1280, 720)] * 3)
    wanted = [os.path.join(fa, f"img_00{i}.png") for i in range(3)] + \
             [os.path.join(fb, f"img_00{i}.png") for i in range(3)]
    ds = MultiCocoTargetDataset([fa, fb], [ann_a, ann_b], "water", input_size=512, split="val",
                                include_images=wanted)
    loader = DataLoader(ds, batch_sampler=SizeGroupedBatchSampler(ds.model_input_sizes(), 4, shuffle=False))
    shapes = sorted(tuple(imgs.shape[-2:]) for imgs, _ in loader)
    assert shapes == [(288, 512), (320, 512)]


# ======================================================================================================================
# Inference
# ======================================================================================================================
class _QuarterModel(torch.nn.Module):
    """Stand-in SegFormer: class-1 logit high in the left half, output at 1/4 size."""
    def forward(self, pixel_values):
        b, _, h, w = pixel_values.shape
        logits = torch.zeros(b, 2, h // 4, w // 4)
        logits[:, 1, :, : (w // 4) // 2] = 5.0
        logits[:, 0, :, (w // 4) // 2:] = 5.0
        seen.append((h, w))

        class _Out:
            pass
        out = _Out()
        out.logits = logits
        return out


seen = []


def _engine(input_size):
    from appcore.ml_core.segformer_inference_engine import SegFormerInferenceEngine
    import torchvision.transforms as T
    eng = SegFormerInferenceEngine.__new__(SegFormerInferenceEngine)
    eng.device = "cpu"
    eng.model = _QuarterModel()
    eng.input_size = input_size
    eng.threshold = 0.5
    eng.class_index = 1
    eng.use_tta = False
    eng.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    eng.to_tensor = T.ToTensor()
    return eng


@pytest.mark.parametrize("tta", [False, True])
def test_inference_uses_the_checkpoint_size(tta):
    seen.clear()
    eng = _engine(1024)
    eng.use_tta = tta
    img = np.zeros((624, 960, 3), np.uint8)
    pred, prob = eng.predict_mask(img)
    assert seen[0] == (640, 960)
    assert pred.shape == (624, 960) and prob.shape == (624, 960)
    if not tta:
        assert pred[:, :470].mean() > 0.99 and pred[:, 490:].mean() < 0.01


def test_inference_older_checkpoint_is_square():
    seen.clear()
    eng = _engine(None)
    pred, _ = eng.predict_mask(np.zeros((624, 960, 3), np.uint8))
    assert seen[0] == (512, 512) and pred.shape == (624, 960)


# ======================================================================================================================
# SegFormer -> SAM2 training masks
# ======================================================================================================================
def test_degrade_reduces_to_segformer_output_size():
    from appcore.ml_core.cascade_prompts import degrade_mask, prompt_settings_from_config, DEGRADE_KEYS
    assert "segformer_input_size" in DEGRADE_KEYS
    settings = prompt_settings_from_config({"segformer_input_size": 1024})
    settings["cascade_degrade_max_fraction"] = 0.0
    settings["cascade_degrade_drop_probability"] = 0.0
    m = np.zeros((624, 960), np.uint8)
    m[100:400, 100:700] = 1
    out = degrade_mask(m, settings, random.Random(0))
    assert out.shape == (624, 960)
    # A plain rectangle survives the round trip through 240 x 160 almost unchanged.
    assert np.logical_xor(out, m).mean() < 0.01


def test_prompt_settings_take_the_segformer_setting():
    from appcore.ml_core.cascade_prompts import prompt_settings_from_config
    assert prompt_settings_from_config({})["segformer_input_size"] == 1024
    assert prompt_settings_from_config({"segformer_input_size": 768})["segformer_input_size"] == 768


# ======================================================================================================================
# Model card
# ======================================================================================================================
def test_cascade_card_shows_input_size():
    from appcore.ml_core.model_card import build_cascade_model_card
    seg = {"backbone_size": "b3", sz.CKPT_INPUT_SIZE: 1024, sz.CKPT_SIZE_RULE: sz.SIZE_RULE_KEEP_ASPECT}
    text = build_cascade_model_card({"segformer": seg, "sam2": {}, "prompt_settings": {"segformer_input_size": 1024}})
    assert "| SegFormer input size | 1024 px long side (aspect kept) |" in text
    old = build_cascade_model_card({"segformer": {"backbone_size": "b0"}, "sam2": {}})
    assert "| SegFormer input size | 512 x 512 square |" in old

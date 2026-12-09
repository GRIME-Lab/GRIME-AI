#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# test_cascade_inference.py
#
# Tests for SegFormer -> SAM2 segmentation:
#   - CascadeInferenceEngine (appcore/ml_core/cascade_inference_engine.py)
#   - the cascade path of cli_segment.py (run_cascade, --mode cascade)
#   - SegFormerInferenceEngine and SAM2InferenceEngine refusing a cascade file
#
# No GPU or trained model needed. The engine tests replace SegFormer and SAM2
# with stand-ins that read their answer from the test image:
#   red channel  = 255 where SegFormer finds the target
#   blue channel = 255 where SAM2 segments from the prompts it is given
# so every mask is known exactly. Prompt generation, the overlap filter, the
# agreement IoU, flagged_images.csv and the COCO output are the real code.
#
#   pytest test_cascade_inference.py -v

import argparse
import csv
import os
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from appcore.ml_core.cascade_prompts import prompt_settings_from_config
from appcore.ml_core.cascade_inference_engine import (CascadeInferenceEngine, CascadeError,
                                                      FLAGGED_IMAGES_FILE)

H, W = 240, 320
TARGET = {"id": 1, "name": "water"}

# River band across the image; SegFormer's answer in the test images.
RIVER = (slice(100, 160), slice(0, W))
# Region SAM2 adds outside the river; the overlap filter must remove it.
STRAY = (slice(0, 30), slice(280, W))
# Part of the river only; SAM2 and SegFormer disagree (IoU 0.25).
PARTIAL = (slice(100, 160), slice(0, W // 4))


# ======================================================================================================================
# Test images
# ======================================================================================================================
def _image(segformer_region=None, sam2_regions=()):
    img = np.zeros((H, W, 3), np.uint8)
    if segformer_region is not None:
        img[segformer_region + (0,)] = 255
    for r in sam2_regions:
        img[r + (2,)] = 255
    return img


def _river_mask():
    m = np.zeros((H, W), np.uint8)
    m[RIVER] = 1
    return m


def _save(folder, name, img):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    Image.fromarray(img).save(path)
    return path


def _write_images(folder):
    """normal (SAM2 adds a stray region), partial (disagree), empty (no target), unreadable."""
    _save(folder, "a_normal.png", _image(RIVER, (RIVER, STRAY)))
    _save(folder, "b_partial.png", _image(RIVER, (PARTIAL,)))
    _save(folder, "c_empty.png", _image())
    with open(os.path.join(folder, "d_unreadable.jpg"), "wb") as f:
        f.write(b"not an image")


# ======================================================================================================================
# Model files
# ======================================================================================================================
def _cascade_file(path, settings=None, drop_setting=None, target="water"):
    settings = dict(settings or prompt_settings_from_config({}))
    if drop_setting:
        settings.pop(drop_setting)
    torch.save({
        "base_model": "cascade",
        "cascade_format_version": 1,
        "run_id": "20261207_120000_TestSite",
        "target_category_name": target,
        "categories": [TARGET],
        "prompt_settings": settings,
        "sam2": {"base_model": "sam2", "target_category_name": target, "marker": "sam2"},
        "segformer": {"base_model": "segformer", "target_category_name": target, "marker": "segformer"},
    }, path)
    return path


# ======================================================================================================================
# SegFormer and SAM2 stand-ins
# ======================================================================================================================
class _FakeSegFormerEngine:
    created = []

    def __init__(self, device, segformer_model, input_dir, output_dir, use_tta=False, checkpoint=None):
        self.checkpoint = checkpoint
        self.use_tta = use_tta
        _FakeSegFormerEngine.created.append(self)

    def predict_mask(self, img):
        mask = (img[..., 0] == 255).astype(np.uint8)
        return mask, mask.astype(np.float32)


class _FakePredictor:
    def __init__(self):
        self.image = None
        self.calls = []

    def set_image(self, image_rgb):
        self.image = image_rgb

    def predict(self, point_coords, point_labels, multimask_output):
        self.calls.append((np.array(point_coords), np.array(point_labels)))
        mask = (self.image[..., 2] == 255).astype(np.float32)
        return mask[None], np.array([0.9], np.float32), np.zeros((1, 64, 64), np.float32)


class _FakeSAM2Engine:
    created = []

    def __init__(self, device, model_cfg, trained_checkpoint_path, input_dir, output_dir, checkpoint=None):
        self.checkpoint = checkpoint
        self.predictions_output_path = output_dir
        self.predictor = _FakePredictor()
        _FakeSAM2Engine.created.append(self)

    def load_sam2_model(self):
        return self.predictor

    def save_outputs(self, image_path, pil_image, mask, prob_map, score, save_masks, copy_original_image,
                     category_id, category_name=None, display_label=True, save_probability_maps=True,
                     save_diagnostic_panels=False):
        base = os.path.splitext(os.path.basename(image_path))[0]
        os.makedirs(self.predictions_output_path, exist_ok=True)
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            os.path.join(self.predictions_output_path, f"{base}_mask.png"))


@pytest.fixture
def fakes(monkeypatch):
    """Replace the SegFormer and SAM2 engine modules for the duration of one test."""
    _FakeSegFormerEngine.created.clear()
    _FakeSAM2Engine.created.clear()
    seg = types.ModuleType("appcore.ml_core.segformer_inference_engine")
    seg.SegFormerInferenceEngine = _FakeSegFormerEngine
    sam = types.ModuleType("appcore.ml_core.sam2_inference_engine")
    sam.SAM2InferenceEngine = _FakeSAM2Engine
    monkeypatch.setitem(sys.modules, "appcore.ml_core.segformer_inference_engine", seg)
    monkeypatch.setitem(sys.modules, "appcore.ml_core.sam2_inference_engine", sam)


@pytest.fixture
def model(tmp_path):
    return _cascade_file(str(tmp_path / "test_cascade.torch"))


@pytest.fixture
def engine(fakes, model, tmp_path):
    return CascadeInferenceEngine("cpu", model, str(tmp_path / "in"), str(tmp_path / "out"))


def _read_flagged(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# ======================================================================================================================
# Loading the model file
# ======================================================================================================================
def test_each_model_loads_from_its_part_of_the_cascade_file(engine):
    assert _FakeSegFormerEngine.created[0].checkpoint["marker"] == "segformer"
    assert _FakeSAM2Engine.created[0].checkpoint["marker"] == "sam2"


def test_settings_come_from_the_model_file(fakes, tmp_path):
    settings = prompt_settings_from_config({})
    settings["cascade_flag_iou"] = 0.123
    eng = CascadeInferenceEngine("cpu", _cascade_file(str(tmp_path / "m.torch"), settings), None, None)
    assert eng.settings == settings


def test_rejects_missing_file(fakes, tmp_path):
    with pytest.raises(CascadeError, match="not found"):
        CascadeInferenceEngine("cpu", str(tmp_path / "missing.torch"), None, None)


def test_rejects_a_sam2_model_file(fakes, tmp_path):
    path = str(tmp_path / "sam2.torch")
    torch.save({"base_model": "sam2"}, path)
    with pytest.raises(CascadeError, match="it is a sam2 model"):
        CascadeInferenceEngine("cpu", path, None, None)


def test_rejects_a_model_file_missing_a_setting(fakes, tmp_path):
    path = _cascade_file(str(tmp_path / "m.torch"), drop_setting="cascade_min_overlap_fraction")
    with pytest.raises(CascadeError, match="cascade_min_overlap_fraction"):
        CascadeInferenceEngine("cpu", path, None, None)


def test_check_category(engine):
    assert engine.check_category([TARGET]) is None
    assert "segments 'water', not 'sky'" in engine.check_category([{"id": 2, "name": "sky"}])


# ======================================================================================================================
# One image
# ======================================================================================================================
def test_prompts_come_from_the_segformer_mask(engine):
    engine.predict(_image(RIVER, (RIVER,)))
    coords, labels = engine.predictor.calls[0]
    river = _river_mask()
    xy = np.round(coords).astype(int)
    inside = river[xy[:, 1], xy[:, 0]]
    assert (labels == 1).any()
    assert inside[labels == 1].all(), "a positive prompt lies outside the SegFormer mask"
    assert not inside[labels == 0].any(), "a negative prompt lies inside the SegFormer mask"


def test_overlap_filter_removes_sam2_regions_outside_segformer(engine):
    r = engine.predict(_image(RIVER, (RIVER, STRAY)))
    assert r["sam2_mask"][STRAY].all()
    assert not r["mask"][STRAY].any()
    assert np.array_equal(r["mask"], _river_mask())
    assert r["agreement_iou"] == pytest.approx(1.0)


def test_disagreement_gives_low_agreement_iou(engine):
    r = engine.predict(_image(RIVER, (PARTIAL,)))
    assert r["agreement_iou"] == pytest.approx(0.25)


def test_sam2_not_run_when_segformer_finds_nothing(engine):
    r = engine.predict(_image())
    assert engine.predictor.calls == []
    assert r["coords"] is None and not r["mask"].any()
    assert r["agreement_iou"] == pytest.approx(1.0)


# ======================================================================================================================
# A folder of images
# ======================================================================================================================
def test_folder_run_counts_outputs_and_flagged_images(engine, tmp_path):
    in_dir, out_dir = str(tmp_path / "in"), str(tmp_path / "out")
    _write_images(in_dir)
    stats = engine.run_inference_on_folder(in_dir, out_dir, copy_original_image=False, save_masks=True,
                                           selected_label_categories=[TARGET], progressBar=None,
                                           save_diagnostic_panels=True)
    res_dir = out_dir + " (cascade)"
    assert stats["output_dir"] == res_dir
    assert (stats["total_images_in_folder"], stats["images_processed"], stats["images_found"],
            stats["images_not_found"], stats["images_skipped"], stats["images_flagged"]) == (4, 3, 2, 1, 1, 1)

    rows = _read_flagged(stats["flagged_file"])
    assert [r[0] for r in rows[1:]] == ["b_partial.png"]
    assert float(rows[1][1]) == pytest.approx(0.25)

    assert os.path.isfile(os.path.join(res_dir, "predictions.json"))
    assert os.path.isfile(os.path.join(res_dir, "a_normal_mask.png"))
    assert not os.path.exists(os.path.join(res_dir, "c_empty_mask.png"))
    assert os.path.isfile(os.path.join(res_dir, "prompts", "a_normal_prompts.png"))


def test_old_flagged_list_removed_when_nothing_is_flagged(engine, tmp_path):
    in_dir, out_dir = str(tmp_path / "in"), str(tmp_path / "out")
    _save(in_dir, "a_normal.png", _image(RIVER, (RIVER, STRAY)))
    res_dir = out_dir + " (cascade)"
    os.makedirs(res_dir)
    old = os.path.join(res_dir, FLAGGED_IMAGES_FILE)
    open(old, "w").close()
    stats = engine.run_inference_on_folder(in_dir, out_dir, False, True, [TARGET], None)
    assert stats["images_flagged"] == 0 and stats["flagged_file"] is None
    assert not os.path.exists(old)


def test_flag_threshold_is_the_one_saved_in_the_model(fakes, tmp_path):
    settings = prompt_settings_from_config({})
    settings["cascade_flag_iou"] = 0.2           # below the partial image's 0.25
    eng = CascadeInferenceEngine("cpu", _cascade_file(str(tmp_path / "m.torch"), settings), None, None)
    in_dir = str(tmp_path / "in")
    _save(in_dir, "b_partial.png", _image(RIVER, (PARTIAL,)))
    stats = eng.run_inference_on_folder(in_dir, str(tmp_path / "out"), False, True, [TARGET], None)
    assert stats["images_flagged"] == 0


def test_cancel_stops_the_run(engine, tmp_path):
    in_dir = str(tmp_path / "in")
    _write_images(in_dir)
    stats = engine.run_inference_on_folder(in_dir, str(tmp_path / "out"), False, True, [TARGET], None,
                                           cancel_check=lambda: True)
    assert stats["cancelled"] and stats["images_processed"] == 0


# ======================================================================================================================
# cli_segment.py --mode cascade
# ======================================================================================================================
def _cli_args(model, out_dir, category_name="water"):
    return argparse.Namespace(model=model, output=out_dir, category_id=1, category_name=category_name,
                              no_mask=False, no_copy=True, use_tta=False,
                              save_probability_maps=True, save_diagnostic_panels=False)


def test_cli_accepts_cascade_mode(monkeypatch, model, tmp_path):
    from appcore import cli_segment
    monkeypatch.setattr(sys, "argv", ["cli_segment.py", "--model", model, "--folder", str(tmp_path),
                                      "--output", str(tmp_path / "out"), "--mode", "cascade"])
    assert cli_segment.parse_args().mode == "cascade"


def test_cli_cascade_segments_and_lists_flagged_images(fakes, model, tmp_path):
    from appcore.cli_segment import run_cascade
    in_dir, out_dir = str(tmp_path / "in"), str(tmp_path / "cli_out")
    _write_images(in_dir)
    images = sorted(os.path.join(in_dir, f) for f in os.listdir(in_dir))
    run_cascade(_cli_args(model, out_dir), "cpu", TARGET, None, image_list=images)

    assert os.path.isfile(os.path.join(out_dir, "a_normal_mask.png"))
    rows = _read_flagged(os.path.join(out_dir, FLAGGED_IMAGES_FILE))
    assert [r[0] for r in rows[1:]] == ["b_partial.png"]


def test_cli_cascade_stops_on_the_wrong_category(fakes, model, tmp_path):
    from appcore.cli_segment import run_cascade
    img = _save(str(tmp_path / "in"), "a_normal.png", _image(RIVER, (RIVER,)))
    with pytest.raises(SystemExit) as e:
        run_cascade(_cli_args(model, str(tmp_path / "o"), "sky"), "cpu", {"id": 2, "name": "sky"}, None,
                    image_list=[img])
    assert e.value.code == 1


def test_cli_cascade_stops_on_a_non_cascade_file(fakes, tmp_path):
    from appcore.cli_segment import run_cascade
    path = str(tmp_path / "sam2.torch")
    torch.save({"base_model": "sam2"}, path)
    img = _save(str(tmp_path / "in"), "a_normal.png", _image(RIVER, (RIVER,)))
    with pytest.raises(SystemExit) as e:
        run_cascade(_cli_args(path, str(tmp_path / "o")), "cpu", TARGET, None, image_list=[img])
    assert e.value.code == 1


# ======================================================================================================================
# SegFormer and SAM2 alone refuse a cascade file (real engines, no stand-ins)
# ======================================================================================================================
def test_segformer_engine_refuses_a_cascade_file(model, tmp_path):
    from appcore.ml_core.segformer_inference_engine import SegFormerInferenceEngine
    from appcore.ml_core.segformer_errors import SegFormerError
    with pytest.raises(SegFormerError, match="SegFormer -> SAM2 model"):
        SegFormerInferenceEngine("cpu", model, str(tmp_path), str(tmp_path / "out"))


@pytest.fixture
def sam2_without_weights(monkeypatch):
    """Real SAM2InferenceEngine; the network itself is replaced so no weights are built or loaded. Skipped where
    the sam2 package is not installed (CI): load_sam2_model() reads the model config file from that package before
    it looks at the checkpoint."""
    pytest.importorskip("sam2")
    import appcore.ml_core.sam2_inference_engine as sie
    monkeypatch.setattr(sie, "instantiate", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(sie, "SAM2ImagePredictor", lambda m: object())
    return sie.SAM2InferenceEngine


def test_sam2_engine_refuses_a_cascade_file(sam2_without_weights, model, tmp_path):
    eng = sam2_without_weights(device="cpu", model_cfg="sam2.1_hiera_l.yaml", trained_checkpoint_path=model,
                               input_dir=str(tmp_path), output_dir=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="belongs to a SegFormer -> SAM2 model"):
        eng.load_sam2_model()


def test_sam2_engine_refuses_a_sam2_checkpoint_trained_for_the_cascade(sam2_without_weights, tmp_path):
    path = str(tmp_path / "sam2_cascade_mode.torch")
    torch.save({"base_model": "sam2", "prompt_protocol": {"mode": "cascade"}}, path)
    eng = sam2_without_weights(device="cpu", model_cfg="sam2.1_hiera_l.yaml", trained_checkpoint_path=path,
                               input_dir=str(tmp_path), output_dir=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="belongs to a SegFormer -> SAM2 model"):
        eng.load_sam2_model()

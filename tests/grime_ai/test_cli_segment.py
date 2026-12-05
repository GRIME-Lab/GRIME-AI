#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Segmentation command line: arguments, input checks, category checks and the SAM2 and SegFormer
loops. The models are replaced by small stand-ins with known output, so no checkpoints are needed."""
import sys
import types
from argparse import Namespace

import cv2
import numpy as np
import pytest
import torch

import GRIME_AI.cli_segment as cli


def make_args(tmp_path, **kw):
    args = dict(model=str(tmp_path / "m.torch"), image=None, folder=None, output=str(tmp_path / "out"),
                mode="segformer", category_id=1, category_name="Water", model_cfg="cfg.yaml", threshold=None,
                no_mask=False, use_tta=False, no_copy=False)
    args.update(kw)
    return Namespace(**args)


def write_image(path, h=40, w=60):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (0, 0, 255)
    cv2.imwrite(str(path), img)
    return str(path)


# ----------------------------------------------------------------------------------------------------------------------
# Arguments and inputs
# ----------------------------------------------------------------------------------------------------------------------
def test_parse_args(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["cli_segment.py", "--model", "m.torch", "--image", "a.jpg", "--output", "o",
                                      "--mode", "sam2", "--category-id", "3", "--no-mask", "--use-tta"])
    a = cli.parse_args()
    assert (a.model, a.image, a.folder, a.mode, a.category_id) == ("m.torch", "a.jpg", None, "sam2", 3)
    assert a.no_mask and a.use_tta and not a.no_copy
    assert a.category_name == "Vegetation" and a.model_cfg == "sam2.1_hiera_l.yaml"


def test_parse_args_rejects_unknown_mode(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["cli_segment.py", "--model", "m", "--output", "o", "--mode", "yolo"])
    with pytest.raises(SystemExit):
        cli.parse_args()


def test_collect_single_image(tmp_path):
    img = write_image(tmp_path / "a.jpg")
    assert cli.collect_images(make_args(tmp_path, image=img)) == [img]


def test_collect_folder_sorted_and_filtered(tmp_path):
    for name in ("b.PNG", "a.jpg", "c.tif"):
        write_image(tmp_path / name)
    (tmp_path / "notes.txt").write_text("x")
    found = cli.collect_images(make_args(tmp_path, folder=str(tmp_path)))
    assert [p.split("/")[-1].split("\\")[-1] for p in found] == ["a.jpg", "b.PNG", "c.tif"]


@pytest.mark.parametrize("kw, message", [
    ({"image": "a.jpg", "folder": "f"}, "not both"),
    ({}, "Must specify either"),
    ({"image": "missing.jpg"}, "Image file not found"),
    ({"folder": "missing_folder"}, "Folder not found"),
])
def test_collect_errors(tmp_path, capsys, kw, message):
    with pytest.raises(SystemExit):
        cli.collect_images(make_args(tmp_path, **kw))
    assert message in capsys.readouterr().err


def test_collect_empty_folder(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.collect_images(make_args(tmp_path, folder=str(tmp_path)))
    assert "No images found" in capsys.readouterr().err


def test_validate_inputs(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.validate_inputs(make_args(tmp_path))
    assert "Model file not found" in capsys.readouterr().err
    (tmp_path / "m.torch").write_bytes(b"x")
    cli.validate_inputs(make_args(tmp_path))
    assert (tmp_path / "out").is_dir()


@pytest.mark.parametrize("centroids, cid, message", [
    ({1: [(1, 2)]}, 2, "not present in the checkpoint"),
    ({1: []}, 1, "has no centroid data"),
    ({1: [(1, 2)]}, "x", "must be an integer"),
])
def test_validate_sam2_category_errors(capsys, centroids, cid, message):
    engine = types.SimpleNamespace(category_centroids=centroids, target_category_name="Water")
    with pytest.raises(SystemExit):
        cli.validate_sam2_category(engine, cid)
    err = capsys.readouterr().err
    assert message in err


def test_validate_sam2_category_lists_available_ids(capsys):
    engine = types.SimpleNamespace(category_centroids={3: [(0, 0)], 1: [(0, 0)]}, target_category_name="Water")
    with pytest.raises(SystemExit):
        cli.validate_sam2_category(engine, 2)
    err = capsys.readouterr().err
    assert "trained on: 'Water'" in err and "[1, 3]" in err


def test_validate_sam2_category_ok():
    cli.validate_sam2_category(types.SimpleNamespace(category_centroids={2: [(5, 5)]}), "2")


# ----------------------------------------------------------------------------------------------------------------------
# SegFormer loop
# ----------------------------------------------------------------------------------------------------------------------
class FakeSegFormer:
    """Class 1 wins on the left half of the 512 x 512 input, class 0 on the right."""
    created = []

    def __init__(self, **kw):
        FakeSegFormer.created.append(kw)

    def predict_probs(self, x):
        probs = torch.zeros(1, 2, 512, 512)
        probs[0, 1, :, :256] = 0.9
        probs[0, 0, :, :256] = 0.1
        probs[0, 0, :, 256:] = 0.8
        probs[0, 1, :, 256:] = 0.2
        return probs


@pytest.fixture
def fake_segformer(monkeypatch):
    FakeSegFormer.created = []
    mod = types.ModuleType("appcore.ml_core.segformer_inference_engine")
    mod.SegFormerInferenceEngine = FakeSegFormer
    monkeypatch.setitem(sys.modules, "appcore.ml_core.segformer_inference_engine", mod)
    return FakeSegFormer


def test_run_segformer_outputs(tmp_path, fake_segformer):
    img = write_image(tmp_path / "site_001.jpg")
    args = make_args(tmp_path, image=img, use_tta=True)
    cli.run_segformer(args, "cpu", {}, None)
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["site_001.jpg", "site_001_mask.png", "site_001_overlay.png",
                                                     "site_001_prob.png"]
    mask = cv2.imread(str(out / "site_001_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (40, 60)
    assert (mask[:, :28] == 255).all() and (mask[:, 32:] == 0).all()
    prob = cv2.imread(str(out / "site_001_prob.png"), cv2.IMREAD_GRAYSCALE)
    assert prob[0, 0] == int(0.9 * 255) and prob[0, -1] == int(0.2 * 255)
    assert fake_segformer.created[0]["class_index"] == 1 and fake_segformer.created[0]["use_tta"] is True


def test_run_segformer_skips_mask_copy_and_prob(tmp_path, fake_segformer):
    img = write_image(tmp_path / "a.jpg")
    args = make_args(tmp_path, image=img, no_mask=True, no_copy=True)
    args.save_probability_maps = False
    cli.run_segformer(args, "cpu", {}, None)
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["a_overlay.png"]


# ----------------------------------------------------------------------------------------------------------------------
# SAM2 loop
# ----------------------------------------------------------------------------------------------------------------------
class FakeSAM2:
    instances = []

    def __init__(self, **kw):
        self.kw = kw
        self.predictions_output_path = kw["output_dir"] + " (sam2)"
        self.category_centroids = {1: [(10, 10)]}
        self.target_category_name = "Water"
        self.saved = []
        self.returns = []
        FakeSAM2.instances.append(self)

    def load_sam2_model(self):
        return object()

    def predict_with_centroids(self, predictor, image, category_id):
        if self.returns:
            return self.returns.pop(0)
        h, w = image.shape[:2]
        return np.ones((h, w), bool), np.array([0.87]), np.full((8, 8), 0.5, np.float32)

    def save_outputs(self, **kw):
        self.saved.append(kw)


@pytest.fixture
def fake_sam2(monkeypatch):
    FakeSAM2.instances = []
    mod = types.ModuleType("appcore.ml_core.sam2_inference_engine")
    mod.SAM2InferenceEngine = FakeSAM2
    monkeypatch.setitem(sys.modules, "appcore.ml_core.sam2_inference_engine", mod)
    return FakeSAM2


def test_run_sam2_saves_each_image(tmp_path, fake_sam2):
    imgs = [write_image(tmp_path / n) for n in ("a.jpg", "b.jpg")]
    args = make_args(tmp_path, mode="sam2", no_copy=True)
    cli.run_sam2(args, "cpu", {}, None, image_list=imgs)
    eng = fake_sam2.instances[0]
    assert eng.predictions_output_path == args.output
    assert eng.kw["model_cfg"] == "cfg.yaml" and eng.kw["trained_checkpoint_path"] == args.model
    assert [s["image_path"] for s in eng.saved] == imgs
    s = eng.saved[0]
    assert s["score"] == pytest.approx(0.87) and s["prob_map"].shape == (40, 60)
    assert s["save_masks"] is True and s["copy_original_image"] is False
    assert s["save_probability_maps"] is True and s["save_diagnostic_panels"] is False


def test_run_sam2_skips_images_without_a_mask(tmp_path, fake_sam2, capsys):
    imgs = [write_image(tmp_path / n) for n in ("a.jpg", "b.jpg")]
    eng_returns = [(None, None, None)]
    orig_init = FakeSAM2.__init__

    def init(self, **kw):
        orig_init(self, **kw)
        self.returns = list(eng_returns)

    fake_sam2.__init__ = init
    try:
        cli.run_sam2(make_args(tmp_path, mode="sam2"), "cpu", {}, None, image_list=imgs)
    finally:
        fake_sam2.__init__ = orig_init
    assert [s["image_path"] for s in fake_sam2.instances[0].saved] == [imgs[1]]
    assert "No mask returned for a.jpg" in capsys.readouterr().out


def test_run_sam2_without_logits_uses_score(tmp_path, fake_sam2):
    """An engine that returns no probability map still saves, with the score as a flat map."""
    img = write_image(tmp_path / "a.jpg")
    orig = FakeSAM2.predict_with_centroids
    fake_sam2.predict_with_centroids = lambda self, p, image, category_id: (
        np.ones(image.shape[:2], bool), 0.6, None)
    try:
        cli.run_sam2(make_args(tmp_path, mode="sam2"), "cpu", {}, None, image_list=[img])
    finally:
        fake_sam2.predict_with_centroids = orig
    prob = fake_sam2.instances[0].saved[0]["prob_map"]
    assert prob.shape == (40, 60) and np.allclose(prob, 0.6)


def test_run_sam2_model_load_failure(tmp_path, fake_sam2, capsys):
    img = write_image(tmp_path / "a.jpg")
    orig = FakeSAM2.load_sam2_model
    fake_sam2.load_sam2_model = lambda self: None
    try:
        with pytest.raises(SystemExit):
            cli.run_sam2(make_args(tmp_path, mode="sam2"), "cpu", {}, None, image_list=[img])
    finally:
        fake_sam2.load_sam2_model = orig
    assert "Failed to load SAM2 model" in capsys.readouterr().err


def test_main_runs_segformer(tmp_path, fake_segformer, monkeypatch, capsys):
    (tmp_path / "m.torch").write_bytes(b"x")
    img = write_image(tmp_path / "a.jpg")
    monkeypatch.setattr(sys, "argv", ["cli_segment.py", "--model", str(tmp_path / "m.torch"), "--image", img,
                                      "--output", str(tmp_path / "out"), "--mode", "segformer"])
    monkeypatch.setattr(cli.device_utils, "get_device", lambda: "cpu")
    cli.main()
    out = capsys.readouterr().out
    assert "Images:       1 file(s)" in out and "Segmentation complete." in out
    assert (tmp_path / "out" / "a_mask.png").exists()

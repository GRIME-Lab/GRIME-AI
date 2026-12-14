#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/segformer_inference_engine.py: loading a trained SegFormer checkpoint (full fine-tune or LoRA, saved or
older settings, the number of classes, backbone and decision threshold) and every way a model file can be refused,
segmenting one image (mask, probability maps, panel, components, error map, flip TTA) and a folder (order, selected
images, copies, counts, cancel, the COCO file, one engine for several folders).

A tiny real SegFormer stands in for the pretrained download. Its classifier bias is set so every pixel is, or none
is, the target class, so the masks are known. Skipped when torch, transformers or peft are not installed.
"""
import csv
import json
import os
import types

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import SegformerConfig, SegformerForSemanticSegmentation  # noqa: E402

import GRIME_AI.ml_core.segformer_inference_engine as se  # noqa: E402
from GRIME_AI.ml_core.lora_wrapper import GeneralLoRAWrapper  # noqa: E402
from GRIME_AI.ml_core.segformer_errors import SegFormerError  # noqa: E402

SIZE = 64
H, W = 40, 60


def tiny_segformer(num_labels=19):
    torch.manual_seed(0)
    cfg = SegformerConfig(num_labels=num_labels, num_encoder_blocks=4, depths=[1, 1, 1, 1],
                          hidden_sizes=[8, 16, 24, 32], decoder_hidden_size=32, num_attention_heads=[1, 1, 1, 1],
                          sr_ratios=[8, 4, 2, 1], mlp_ratios=[2, 2, 2, 2])
    return SegformerForSemanticSegmentation(cfg)


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    """from_pretrained builds the tiny model; the names asked for are recorded."""
    asked = []

    def from_pretrained(name, **kw):
        asked.append(name)
        return tiny_segformer()
    monkeypatch.setattr(se, "SegformerForSemanticSegmentation", types.SimpleNamespace(from_pretrained=from_pretrained))
    return asked


def trained_model(num_classes=2, target=True, lora=None):
    """A model as training leaves it: classifier set to num_classes; the target class wins everywhere (target=True)
    or nowhere. lora: a LoRA config dict to wrap it with."""
    model = tiny_segformer()
    head = model.decode_head.classifier
    model.decode_head.classifier = torch.nn.Conv2d(head.in_channels, num_classes, kernel_size=1)
    with torch.no_grad():
        model.decode_head.classifier.weight.zero_()
        model.decode_head.classifier.bias.zero_()
        model.decode_head.classifier.bias[min(1 if target else 0, num_classes - 1)] = 6.0
    if lora is not None:
        model = get_peft_model(model, LoraConfig(**lora))
    return model


def save(tmp_path, model=None, name="model.torch", **extra):
    model = model if model is not None else trained_model()
    ckpt = {"model_state_dict": model.state_dict(), "num_classes": 2, "backbone_size": "b0", "base_model": "segformer",
            "segformer_input_size": SIZE, "segformer_size_rule": "long_side_keep_aspect"}
    ckpt.update(extra)
    path = tmp_path / name
    torch.save({k: v for k, v in ckpt.items() if v is not ...}, path)
    return str(path)


def engine(tmp_path, ckpt=None, **kw):
    ckpt = ckpt or save(tmp_path)
    return se.SegFormerInferenceEngine("cpu", ckpt, str(tmp_path / "images"), str(tmp_path / "pred"), **kw)


def make_images(folder, names=("b.jpg", "a.png", "c.jpeg", "notes.txt")):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for n in names:
        if n.endswith(".txt"):
            (folder / n).write_text("x")
        else:
            cv2.imwrite(str(folder / n), rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    return str(folder)


LORA = GeneralLoRAWrapper(r=4, alpha=8, dropout=0.0, target_modules=["query", "key", "value"],
                          modules_to_save=["decode_head.classifier"]).to_dict()


# ----------------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------------
def test_load_full_fine_tune(tmp_path, no_download):
    e = engine(tmp_path, save(tmp_path, val_best_threshold=0.35, backbone_size="B2", use_lora=False))
    assert e.threshold == 0.35 and not e.model.training and e.use_tta is False
    assert no_download == ["nvidia/segformer-b2-finetuned-cityscapes-1024-1024"]
    assert e.predictions_output_path == str(tmp_path / "pred") + " (segformer)"
    assert e.model.decode_head.classifier.out_channels == 2 and e.input_size == SIZE


def test_load_lora_with_saved_config(tmp_path):
    """A LoRA checkpoint written by training (LoRA settings from GeneralLoRAWrapper.to_dict) loads its trained
    layers."""
    model = trained_model(lora=LORA)
    e = engine(tmp_path, save(tmp_path, model, use_lora=True, lora_config=LORA))
    assert type(e.model).__name__ == "PeftModel"
    loaded = e.model.state_dict()
    for k, v in model.state_dict().items():
        assert torch.equal(loaded[k], v), k


def test_older_lora_checkpoint_without_flag_or_settings(tmp_path):
    old = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=["query", "key", "value", "proj"],
               modules_to_save=["decode_head.classifier"])
    e = engine(tmp_path, save(tmp_path, trained_model(lora=old), num_classes=..., num_labels=2, backbone_size=None))
    assert type(e.model).__name__ == "PeftModel" and e.threshold == se.ARGMAX_EQUIVALENT_THRESHOLD


def test_classes_from_the_classifier_and_caller_threshold(tmp_path):
    e = engine(tmp_path, save(tmp_path, num_classes=..., val_best_threshold=0.9), threshold=0.2)
    assert e.threshold == 0.2
    assert se.SegFormerInferenceEngine._classifier_out_channels({"x": torch.zeros(3)}) is None


@pytest.mark.parametrize("make, message", [
    (lambda p: str(p / "missing.torch"), "model file was not found"),
    (lambda p: (p / "bad.torch").write_bytes(b"x") and str(p / "bad.torch"), "could not be read"),
    (lambda p: torch.save([1], p / "list.torch") or str(p / "list.torch"), "contains no model weights"),
    (lambda p: save(p, base_model="sam2"), "trained with sam2, not SegFormer"),
    (lambda p: save(p, num_classes=3), "records 3 classes, but its classifier has 2 outputs"),
    (lambda p: save(p, trained_model(num_classes=1), num_classes=1), "has no target class"),
    (lambda p: save(p, backbone_size="b9"), "unknown SegFormer backbone 'b9'"),
    (lambda p: save(p, use_lora=False, model=trained_model(lora=LORA)), "trained layers in the model file do not"),
])
def test_refused_model_files(tmp_path, make, message):
    with pytest.raises(SegFormerError, match=message):
        engine(tmp_path, make(tmp_path))


def test_classes_unknown(tmp_path):
    state = {k: v for k, v in trained_model().state_dict().items() if "classifier" not in k}
    path = tmp_path / "m.torch"
    torch.save({"model_state_dict": state}, path)
    with pytest.raises(SegFormerError, match="number of classes could not be determined"):
        engine(tmp_path, str(path))


def test_weights_that_do_not_fit(tmp_path):
    state = trained_model().state_dict()
    key = next(k for k in state if k.endswith("patch_embeddings.0.proj.weight"))
    state[key] = torch.zeros(1, 1, 1, 1)
    path = tmp_path / "m.torch"
    torch.save({"model_state_dict": state, "num_classes": 2}, path)
    with pytest.raises(SegFormerError, match="do not fit a SegFormer b0 network with 2 classes"):
        engine(tmp_path, str(path))


def test_base_model_cannot_be_loaded(tmp_path, monkeypatch):
    def offline(name, **kw):
        raise OSError("no connection")
    monkeypatch.setattr(se, "SegformerForSemanticSegmentation", types.SimpleNamespace(from_pretrained=offline))
    with pytest.raises(SegFormerError, match="not in the local model cache"):
        engine(tmp_path)


# ----------------------------------------------------------------------------------------------------------------------
# One image
# ----------------------------------------------------------------------------------------------------------------------
def test_segment_image_outputs(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(tmp_path)
    out = tmp_path / "out"
    pred, prob = e.segment_image(str(tmp_path / "images" / "a.jpg"), str(out / "a_overlay.png"))
    assert pred.shape == (H, W) and pred.all() and prob.shape == (H, W) and prob.min() > 0.99
    for rel in ("a_overlay.png", "a_mask.png", os.path.join("probability maps", "a_prob_gray.png"),
                os.path.join("probability maps", "a_prob_jet.png"), os.path.join("panels", "a_panel.png"),
                os.path.join("mask components", "a_components.png")):
        assert os.path.isfile(out / rel), rel
    assert cv2.imread(str(out / "a_mask.png"), 0).min() == 255


def test_segment_image_without_extras(tmp_path):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(tmp_path, save(tmp_path, trained_model(target=False)))
    out = tmp_path / "out"
    pred, _ = e.segment_image(str(tmp_path / "images" / "a.jpg"), str(out / "a_overlay.png"), save_masks=False,
                              save_probability_maps=False, save_diagnostic_panels=False)
    assert not pred.any() and sorted(os.listdir(out)) == ["a_overlay.png"]


def test_error_map_at_image_size(tmp_path):
    """The error map compares the ground truth with the mask at the image's own size (it was compared at the model
    input size, which raised an IndexError for any image not 512 x 512)."""
    make_images(tmp_path / "images", names=("a.jpg",))
    gt = np.zeros((H * 2, W * 2), np.uint8)
    gt[:H] = 255
    cv2.imwrite(str(tmp_path / "gt.png"), gt)
    e = engine(tmp_path)
    e.segment_image(str(tmp_path / "images" / "a.jpg"), str(tmp_path / "out" / "a_overlay.png"),
                    gt_mask_path=str(tmp_path / "gt.png"), save_probability_maps=False, save_diagnostic_panels=False)
    err = cv2.imread(str(tmp_path / "out" / "a_error.png"))
    assert err.shape == (H, W, 3)
    assert tuple(err[5, 5]) == (0, 255, 0) and tuple(err[H - 5, 5]) == (255, 0, 255)      # BGR: hit, false alarm
    e.segment_image(str(tmp_path / "images" / "a.jpg"), str(tmp_path / "o2" / "a_overlay.png"),
                    gt_mask_path=str(tmp_path / "gone.png"))
    (tmp_path / "bad.png").write_bytes(b"x")
    e.segment_image(str(tmp_path / "images" / "a.jpg"), str(tmp_path / "o3" / "a_overlay.png"),
                    gt_mask_path=str(tmp_path / "bad.png"))
    assert not os.path.exists(tmp_path / "o2" / "a_error.png") and not os.path.exists(tmp_path / "o3" / "a_error.png")


def test_unreadable_image(tmp_path):
    (tmp_path / "bad.jpg").write_bytes(b"x")
    with pytest.raises(SegFormerError, match="could not be read"):
        engine(tmp_path).segment_image(str(tmp_path / "bad.jpg"), str(tmp_path / "o.png"))


def test_flip_tta_averages_two_passes(tmp_path):
    e = engine(tmp_path, use_tta=True)
    seen = []
    real = e.model.forward

    def forward(pixel_values=None, **kw):
        seen.append(pixel_values.clone())
        return real(pixel_values=pixel_values, **kw)
    e.model.forward = forward
    x = torch.rand(1, 3, SIZE, SIZE)
    probs = e._class_probability(x)
    assert len(seen) == 2 and torch.equal(seen[1], torch.flip(x, dims=[3])) and probs.shape == (SIZE, SIZE)


def _input_sizes(e):
    """Sizes the model is run at, recorded from its forward pass."""
    seen = []
    real = e.model.forward

    def forward(pixel_values=None, **kw):
        seen.append(tuple(pixel_values.shape[-2:]))
        return real(pixel_values=pixel_values, **kw)
    e.model.forward = forward
    return seen


def test_image_keeps_its_aspect_ratio_at_the_saved_size(tmp_path):
    """The model sees the image at the input size saved in the checkpoint, aspect ratio kept (a 60 x 40 image
    under a 64 px limit is not enlarged; each side is rounded to a multiple of 32)."""
    e = engine(tmp_path)
    seen = _input_sizes(e)
    pred, prob = e.predict_mask(np.zeros((H, W, 3), np.uint8))
    assert seen == [(32, 64)] and pred.shape == (H, W) and prob.shape == (H, W)


def test_older_checkpoint_runs_at_the_old_square_size(tmp_path):
    """A checkpoint saved before the input size setting existed runs at 512 x 512, as it was trained."""
    e = engine(tmp_path, save(tmp_path, segformer_input_size=..., segformer_size_rule=...))
    seen = _input_sizes(e)
    pred, _ = e.predict_mask(np.zeros((H, W, 3), np.uint8))
    assert e.input_size is None and seen == [(512, 512)] and pred.shape == (H, W)


# ----------------------------------------------------------------------------------------------------------------------
# A folder
# ----------------------------------------------------------------------------------------------------------------------
class Wheel:
    def __init__(self, visible=True):
        self.visible, self.values, self.range = visible, [], None

    def isVisible(self):
        return self.visible

    def setRange(self, lo, hi):
        self.range = (lo, hi)

    def setValue(self, v):
        self.values.append(v)


def test_folder_run(tmp_path):
    make_images(tmp_path / "images")
    e = engine(tmp_path)
    wheel = Wheel()
    r = e.run_segformer_inference(True, True, [{"id": 2, "name": "Water"}], wheel)
    out = e.predictions_output_path
    assert r == {"predictor": e, "images_processed": 3, "images_found": 3, "images_not_found": 0,
                 "images_skipped": 0, "skipped_file": None,
                 "target_category_name": "Water", "cancelled": False, "output_dir": out}
    assert wheel.range == (0, 4) and wheel.values == [0, 1, 2]
    for n in ("a.png", "b.jpg", "c.jpeg", "a_overlay.png", "b_mask.png"):
        assert os.path.isfile(os.path.join(out, n)), n
    coco = json.loads(open(os.path.join(out, "predictions.json")).read())
    assert [os.path.basename(i["file_name"]) for i in coco["images"]] == ["a.png", "b.jpg", "c.jpeg"]


def test_unreadable_images_are_skipped_and_listed(tmp_path):
    images = make_images(tmp_path / "images", names=("a.png", "c.jpeg"))
    (tmp_path / "images" / "b.jpg").write_bytes(b"not a jpeg")
    e = engine(tmp_path)
    r = e.run_segformer_inference(False, True, [{"id": 2, "name": "Water"}], None)
    assert (r["images_processed"], r["images_skipped"]) == (2, 1)
    with open(r["skipped_file"], newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["image", "reason"] and rows[1][0] == "b.jpg" and len(rows) == 2
    coco = json.loads(open(os.path.join(r["output_dir"], "predictions.json")).read())
    assert [os.path.basename(i["file_name"]) for i in coco["images"]] == ["a.png", "c.jpeg"]
    os.remove(os.path.join(images, "b.jpg"))
    r = e.run_segformer_inference(False, True, [], None)
    assert r["images_skipped"] == 0 and r["skipped_file"] is None
    assert not os.path.exists(os.path.join(r["output_dir"], "skipped_images.csv"))   # the old list is removed


def test_unreadable_image_found_by_opencv(tmp_path, monkeypatch):
    make_images(tmp_path / "images", names=("a.png",))
    e = engine(tmp_path)
    monkeypatch.setattr(se.cv2, "imread", lambda *a, **k: None)
    r = e.run_segformer_inference(False, True, [], None)
    assert (r["images_processed"], r["images_skipped"]) == (0, 1)
    with open(r["skipped_file"], newline="") as f:
        assert "could not be read" in list(csv.reader(f))[1][1]
    with pytest.raises(SegFormerError):
        e.segment_image(os.path.join(str(tmp_path / "images"), "a.png"), str(tmp_path / "o.png"))


def test_folder_options(tmp_path):
    make_images(tmp_path / "images")
    other = make_images(tmp_path / "west", names=("z.jpg",))
    e = engine(tmp_path, save(tmp_path, trained_model(target=False)))
    r = e.run_segformer_inference(False, False, ["Snow"], Wheel(visible=False), save_probability_maps=False,
                                  save_diagnostic_panels=False, image_filter={"b.jpg"})
    assert (r["images_processed"], r["images_found"], r["images_not_found"]) == (1, 0, 1)
    assert r["target_category_name"] == "Snow" and not os.path.exists(os.path.join(r["output_dir"], "b.jpg"))
    r2 = e.run_segformer_inference(False, True, [], None, input_dir=other, output_dir=str(tmp_path / "west_pred"))
    assert r2["output_dir"] == str(tmp_path / "west_pred") + " (segformer)" and r2["images_processed"] == 1
    assert r2["target_category_name"] == "unknown"


def test_cancel_and_empty_folder(tmp_path):
    make_images(tmp_path / "images")
    e = engine(tmp_path)
    answers = iter([False, True])
    r = e.run_segformer_inference(False, True, [], None, cancel_check=lambda: next(answers))
    assert r["cancelled"] and r["images_processed"] == 1
    (tmp_path / "empty").mkdir()
    r = e.run_segformer_inference(False, True, [], None, input_dir=str(tmp_path / "empty"),
                                  output_dir=str(tmp_path / "empty_pred"))
    assert r["images_processed"] == 0 and not os.path.exists(os.path.join(r["output_dir"], "predictions.json"))


def test_output_folder_that_cannot_be_made(tmp_path):
    make_images(tmp_path / "images")
    (tmp_path / "blocker").write_text("a file, not a folder")
    e = engine(tmp_path)
    with pytest.raises(SegFormerError, match="output folder could not be created"):
        e.run_segformer_inference(False, True, [], None, output_dir=str(tmp_path / "blocker" / "x"))

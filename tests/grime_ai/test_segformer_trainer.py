#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/segformer_trainer.py: augmentation, loss selection, metrics, the overlay policy, checkpoint ranking, the
checks before training, and full training runs on the CPU (checkpoints, metrics log, overlays, graphs and report,
early stopping, cancel and failures).

The model is a real SegFormer with a very small configuration and random weights, built in place of the Hugging Face
download. The dataset is ten generated 64 x 64 images with COCO polygon annotations for Water and Soil. Training
normally requires a GPU; the GPU check is answered yes so the same code runs on the CPU. Skipped when torch or
transformers is not installed.
"""
import json
import os
import types

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import SegformerConfig as HFSegformerConfig  # noqa: E402
from transformers import SegformerForSemanticSegmentation  # noqa: E402

import GRIME_AI.ml_core.segformer_trainer as st  # noqa: E402
from GRIME_AI.ml_core.segformer_errors import SegFormerError  # noqa: E402
from GRIME_AI.ml_core.segformer_trainer import SegFormerConfig, SegFormerTrainer  # noqa: E402

CATEGORIES = [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}]
SIZE = 64


def tiny_segformer(num_labels=19):
    torch.manual_seed(0)
    cfg = HFSegformerConfig(num_labels=num_labels, num_encoder_blocks=4, depths=[1, 1, 1, 1],
                            hidden_sizes=[8, 16, 24, 32], decoder_hidden_size=32,
                            num_attention_heads=[1, 1, 1, 1], sr_ratios=[8, 4, 2, 1], mlp_ratios=[2, 2, 2, 2])
    return SegformerForSemanticSegmentation(cfg)


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def no_download(monkeypatch):
    """from_pretrained builds the tiny model instead of downloading; requested names are recorded."""
    asked = []

    def from_pretrained(name, **kw):
        asked.append((name, kw))
        return tiny_segformer()
    monkeypatch.setattr(st, "SegformerForSemanticSegmentation", types.SimpleNamespace(from_pretrained=from_pretrained))
    return asked


@pytest.fixture
def gpu(monkeypatch):
    monkeypatch.setattr(st.device_utils, "gpu_available", lambda: True)


def make_dataset(folder, n=10, size=SIZE):
    """n images; the water band moves down a little each image, soil fills the bottom rows."""
    folder.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    rng = np.random.default_rng(3)
    for i in range(1, n + 1):
        img = rng.integers(60, 120, (size, size, 3), dtype=np.uint8)
        top, bottom = 8 + i, 30 + i
        img[top:bottom] = (200, 120, 40)                    # water: blue in BGR
        name = f"site_{i:02d}.jpg"
        cv2.imwrite(str(folder / name), img)
        images.append({"id": i, "file_name": name, "width": size, "height": size})
        anns.append({"id": 2 * i - 1, "image_id": i, "category_id": 1, "iscrowd": 0, "bbox": [0, top, size, bottom - top],
                     "area": size * (bottom - top),
                     "segmentation": [[0, top, size - 1, top, size - 1, bottom - 1, 0, bottom - 1]]})
        anns.append({"id": 2 * i, "image_id": i, "category_id": 2, "iscrowd": 0, "bbox": [0, 50, size, 14],
                     "area": size * 14, "segmentation": [[0, 50, size - 1, 50, size - 1, size - 1, 0, size - 1]]})
    ann_path = folder / "instances_default.json"
    ann_path.write_text(json.dumps({"images": images, "annotations": anns, "categories": CATEGORIES}))
    return str(folder), str(ann_path)


@pytest.fixture
def dataset(tmp_path):
    return make_dataset(tmp_path / "images")


def config(tmp_path, **kw):
    base = dict(input_size=SIZE, batch_size=4, num_workers=0, num_epochs=2, device="cpu", amp=False,
                output_dir=str(tmp_path / "out"), categories=CATEGORIES, target_category_name="Water",
                formatted_time="20261205_120000", site_name="Hermann", use_augmentation=False,
                lr_scheduler_enabled=False, max_best_checkpoints=3, num_val_overlays=1,
                validation_overlay_mode="last", lr=1e-3)
    base.update(kw)
    return SegFormerConfig(**base)


def train(tmp_path, dataset, **kw):
    trainer = SegFormerTrainer(config(tmp_path, **kw))
    model = trainer.train([dataset[0]], [dataset[1]], site_name="Hermann")
    return trainer, model


# ----------------------------------------------------------------------------------------------------------------------
# Model, losses and metrics
# ----------------------------------------------------------------------------------------------------------------------
def test_build_model_sets_two_classes(tmp_path, no_download):
    model = SegFormerTrainer(config(tmp_path, backbone_size="B2")).build_model(num_labels=2)
    assert no_download[0] == ("nvidia/segformer-b2-finetuned-cityscapes-1024-1024", {"ignore_mismatched_sizes": True})
    assert model.config.num_labels == 2 and model.config.id2label == {0: "class_0", 1: "class_1"}
    assert model.decode_head.classifier.out_channels == 2 and model.training
    out = model(pixel_values=torch.zeros(1, 3, SIZE, SIZE)).logits
    assert out.shape[1] == 2


def test_build_model_rejects_unknown_backbone(tmp_path, no_download):
    with pytest.raises(SegFormerError, match="b0 to b5; the setting is 'b9'"):
        SegFormerTrainer(config(tmp_path, backbone_size="b9")).build_model(2)
    assert no_download == []


def test_build_model_download_failure(tmp_path, monkeypatch):
    def offline(name, **kw):
        raise OSError("no internet")
    monkeypatch.setattr(st, "SegformerForSemanticSegmentation", types.SimpleNamespace(from_pretrained=offline))
    with pytest.raises(SegFormerError, match="(?s)could not be loaded.*no internet"):
        SegFormerTrainer(config(tmp_path)).build_model(2)


@pytest.mark.parametrize("name, kinds", [("ce_dice", ["ce", "dice"]), ("Cross Entropy + Dice", ["ce", "dice"]),
                                         ("CE+Focal", ["ce", "focal"]), ("ce-tversky", ["ce", "tversky"]),
                                         ("focal", ["focal"]), ("Tversky", ["tversky"]), ("dice", ["dice"]),
                                         ("something else", ["ce", "dice"])])
def test_loss_names(tmp_path, name, kinds):
    spec = SegFormerTrainer(config(tmp_path))._build_loss_spec(name, "ce", "dice", "focal", "tversky")
    assert [k for k, _ in spec] == kinds and [f for _, f in spec] == kinds


def test_compute_loss_sums_parts_and_uses_target_class_for_dice(tmp_path):
    t = SegFormerTrainer(config(tmp_path))
    seen = {}

    def dice(probs, masks):
        seen["dice"] = (probs.shape, masks.shape, masks.sum().item())
        return torch.tensor(0.25)
    t._loss_spec = [("ce", lambda lg, m: torch.tensor(1.0)), ("dice", dice), ("focal", lambda lg, m: torch.tensor(2.0)),
                    ("tversky", lambda lg, m: torch.tensor(4.0))]
    masks = torch.zeros(1, 4, 4, dtype=torch.long)
    masks[0, :2] = 1
    assert float(t._compute_loss(torch.zeros(1, 2, 4, 4), masks, 2)) == pytest.approx(7.25)
    assert seen["dice"] == (torch.Size([1, 1, 4, 4]), torch.Size([1, 1, 4, 4]), 8)
    t._loss_spec = [("dice", lambda p, m: torch.tensor(float(p.shape[1])))]
    assert float(t._compute_loss(torch.zeros(1, 3, 4, 4), masks, 3)) == 3.0


def test_iou_and_precision_recall(tmp_path):
    t = SegFormerTrainer(config(tmp_path))
    pred = torch.tensor([1, 1, 0, 0])
    true = torch.tensor([1, 0, 1, 0])
    assert t.compute_iou(pred, true) == pytest.approx(1 / 3)
    assert t.compute_iou(torch.zeros(3), torch.zeros(3)) == 1.0
    p, r, f1 = t.compute_metrics(pred, true)
    assert (round(p, 4), round(r, 4), round(f1, 4)) == (0.5, 0.5, 0.5)


@pytest.mark.parametrize("mode, interval, expected", [("every", 5, [1, 2, 3, 4, 5, 6]), ("interval", 2, [2, 4, 6]),
                                                      ("interval", 4, [4, 6]), ("last", 5, [6]), (None, 5, [6])])
def test_overlay_policy(tmp_path, mode, interval, expected):
    t = SegFormerTrainer(config(tmp_path, validation_overlay_mode=mode, validation_overlay_interval=interval))
    assert [e for e in range(1, 7) if t._should_save_overlays(e, 6)] == expected


# ----------------------------------------------------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------------------------------------------------
def aug_cfg(**kw):
    base = dict(aug_horizontal_flip=0.0, aug_vertical_flip=0.0, aug_rotation=0.0, aug_brightness=0.0,
                aug_contrast=0.0)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_augmentation_off_returns_the_same_pixels():
    img = torch.rand(3, 8, 8)
    mask = torch.randint(0, 2, (8, 8))
    out_img, out_mask = st.apply_augmentation(img, mask, aug_cfg())
    assert torch.allclose(out_img, (img * 255).to(torch.uint8).float() / 255, atol=1 / 255)
    assert torch.equal(out_mask, mask)


def test_flips_move_image_and_mask_together():
    img = torch.zeros(3, 4, 6)
    img[:, :, 0] = 1.0
    mask = torch.zeros(4, 6, dtype=torch.long)
    mask[:, 0] = 1
    out_img, out_mask = st.apply_augmentation(img, mask, aug_cfg(aug_horizontal_flip=1.0))
    assert out_mask[:, -1].tolist() == [1] * 4 and out_mask[:, 0].tolist() == [0] * 4
    assert float(out_img[0, 0, -1]) == 1.0 and float(out_img[0, 0, 0]) == 0.0
    mask_v = torch.zeros(4, 6, dtype=torch.long)
    mask_v[0] = 1
    _, out_v = st.apply_augmentation(torch.zeros(3, 4, 6), mask_v, aug_cfg(aug_vertical_flip=1.0))
    assert out_v[-1].tolist() == [1] * 6


def test_rotation_keeps_mask_labels_whole():
    st.random.seed(1)
    mask = torch.zeros(32, 32, dtype=torch.long)
    mask[8:24, 8:24] = 1
    img = torch.rand(3, 32, 32)
    out_img, out_mask = st.apply_augmentation(img, mask, aug_cfg(aug_rotation=30.0, aug_brightness=0.2,
                                                                aug_contrast=0.2))
    assert set(out_mask.unique().tolist()) <= {0, 1} and out_mask.sum() > 0
    assert out_img.shape == (3, 32, 32) and 0.0 <= out_img.min() and out_img.max() <= 1.0


# ----------------------------------------------------------------------------------------------------------------------
# Checks before training
# ----------------------------------------------------------------------------------------------------------------------
def test_preflight_needs_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(st.device_utils, "gpu_available", lambda: False)
    with pytest.raises(SegFormerError, match="requires a GPU"):
        SegFormerTrainer(config(tmp_path))._preflight()


def test_preflight_turns_amp_off_and_makes_output_folder(tmp_path, gpu, monkeypatch):
    monkeypatch.setattr(st.device_utils, "amp_supported", lambda device: False)
    t = SegFormerTrainer(config(tmp_path, amp=True))
    t._preflight()
    assert t.cfg.amp is False and os.path.isdir(t.cfg.output_dir)


@pytest.mark.parametrize("kw, message", [({"output_dir": ""}, "could not be created"),
                                         ({"target_category_name": ""}, "No training category")])
def test_preflight_errors(tmp_path, gpu, kw, message):
    with pytest.raises(SegFormerError, match=message):
        SegFormerTrainer(config(tmp_path, **kw))._preflight()


def test_preflight_output_folder_cannot_be_made(tmp_path, gpu):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(SegFormerError, match="could not be created"):
        SegFormerTrainer(config(tmp_path, output_dir=str(blocker / "out")))._preflight()


# ----------------------------------------------------------------------------------------------------------------------
# Checkpoint ranking
# ----------------------------------------------------------------------------------------------------------------------
def test_checkpoints_keep_the_best_by_validation_loss(tmp_path):
    t = SegFormerTrainer(config(tmp_path, max_best_checkpoints=2))
    out = tmp_path / "ck"
    out.mkdir()
    model = tiny_segformer(2)
    for epoch, loss in [(1, 0.50), (2, 0.40), (3, 0.45), (4, 0.60)]:
        t.save_checkpoint(model, None, None, CATEGORIES, "Hermann", 0.001, epoch, str(out), val_loss=loss,
                          val_accuracy=0.9, miou=0.5, target_category_name="Water", val_iou=0.5, epoch_num=epoch,
                          val_best_threshold=0.42)
    names = sorted(os.listdir(out))
    assert names == ["best_1st_Water_epoch002_valloss0.4000_lr0.001.torch",
                     "best_2nd_Water_epoch003_valloss0.4500_lr0.001.torch"]
    assert t._last_checkpoint_path.endswith(names[0])
    ckpt = torch.load(out / names[0], map_location="cpu", weights_only=False)
    assert (ckpt["epochs"], ckpt["val_best_threshold"], ckpt["num_classes"], ckpt["base_model"]) == (2, 0.42, 2,
                                                                                                    "segformer")
    assert ckpt["use_lora"] is False and ckpt["optimizer_state_dict"] is None


def test_final_and_unranked_checkpoint_names(tmp_path):
    t = SegFormerTrainer(config(tmp_path))
    model = tiny_segformer(2)
    final = t.save_checkpoint(model, None, None, CATEGORIES, "Hermann", 0.001, 7, str(tmp_path), suffix="final")
    plain = t.save_checkpoint(model, None, None, CATEGORIES, "Hermann", 0.001, 7, str(tmp_path))
    assert os.path.basename(final).endswith("_Hermann_final_epoch007_lr0.001.torch")
    assert os.path.basename(plain).endswith("_Hermann_epoch007_lr0.001.torch") and t._last_checkpoint_path == plain


# ----------------------------------------------------------------------------------------------------------------------
# Training runs
# ----------------------------------------------------------------------------------------------------------------------
def test_full_training_run(tmp_path, dataset, qapp, gpu, no_download):
    det_before = torch.are_deterministic_algorithms_enabled()
    trainer, model = train(tmp_path, dataset)
    out = tmp_path / "out"
    assert trainer.num_train_images == 9 and trainer.num_val_images == 1
    assert trainer.epoch_list == [1, 2] and len(trainer.loss_values) == 2 and len(trainer.val_dice_values) == 2
    assert trainer.training_time_seconds > 0 and trainer.progressBar is None
    assert torch.are_deterministic_algorithms_enabled() == det_before

    ckpts = sorted(p for p in os.listdir(out) if p.endswith(".torch"))
    assert 1 <= len(ckpts) <= 2 and ckpts[0].startswith("best_1st_Water_epoch")
    ckpt = torch.load(out / ckpts[0], map_location="cpu", weights_only=False)
    assert ckpt["categories"] == CATEGORIES and ckpt["target_category_name"] == "Water"
    assert ckpt["backbone_size"] == "b0" and 0.0 <= ckpt["val_best_threshold"] <= 1.0
    assert ckpt["segformer_input_size"] == SIZE and ckpt["segformer_size_rule"] == "long_side_keep_aspect"
    assert ckpt["val_best_threshold"] == trainer._f1_optimal_threshold()

    log = (out / "20261205_120000_Hermann_metrics_lr0.00100.json").read_text().splitlines()
    rows = [json.loads(line) for line in log]
    assert [r["epoch"] for r in rows] == [1, 2] and {"val_loss", "threshold", "f1"} <= set(rows[0])
    assert os.listdir(out / "validation_overlays") == ["ep002_sample00.png"]
    report_files = [f for _, _, files in os.walk(out) for f in files]
    assert any(f.endswith(".pdf") for f in report_files)
    assert any("LossCurves" in f for f in report_files)


def test_training_images_stay_normalized(tmp_path, dataset, qapp, gpu, no_download):
    """Training batches reach the model normalized, as validation and inference batches do."""
    seen = []
    model = tiny_segformer(2)
    model.decode_head.classifier = torch.nn.Conv2d(model.decode_head.classifier.in_channels, 2, 1)
    model.config.num_labels = 2
    original = model.forward

    def forward(pixel_values=None, **kw):
        if model.training:
            seen.append(float(pixel_values.min()))
        return original(pixel_values=pixel_values, **kw)
    model.forward = forward
    trainer = SegFormerTrainer(config(tmp_path, num_epochs=1, use_augmentation=True))
    trainer.train([dataset[0]], [dataset[1]], model=model, site_name="Hermann")
    assert seen and min(seen) < 0


def test_lr_scheduler_and_overlays_every_epoch(tmp_path, dataset, qapp, gpu, no_download):
    trainer, _ = train(tmp_path, dataset, lr_scheduler_enabled=True, lr_scheduler_patience=5, early_stopping=True,
                       patience=3, validation_overlay_mode="every")
    assert len(trainer.lr_values) == 2
    assert sorted(os.listdir(tmp_path / "out" / "validation_overlays")) == ["ep001_sample00.png", "ep002_sample00.png"]


def test_early_stopping(tmp_path, dataset, qapp, gpu, no_download, monkeypatch):
    real = SegFormerTrainer.evaluate

    def flat_loss(self, *a):
        result = real(self, *a)
        return (0.5,) + tuple(result[1:])           # validation loss stops improving
    monkeypatch.setattr(SegFormerTrainer, "evaluate", flat_loss)
    trainer, _ = train(tmp_path, dataset, num_epochs=5, early_stopping=True, patience=1)
    assert trainer.early_stopped and trainer.early_stop_epoch == 2 and trainer.epoch_list == [1, 2]
    assert os.listdir(tmp_path / "out" / "validation_overlays") == ["ep002_sample00.png"]


def test_cancel_before_first_epoch(tmp_path, dataset, qapp, gpu, no_download, monkeypatch):
    monkeypatch.setattr(SegFormerTrainer, "_cancel_requested", lambda self: True)
    trainer, model = train(tmp_path, dataset)
    assert trainer.cancelled and trainer.epoch_list == [] and model is not None
    assert not any(p.endswith(".torch") for p in os.listdir(tmp_path / "out"))


def test_cancel_during_validation(tmp_path, dataset, qapp, gpu, no_download, monkeypatch):
    calls = {"n": 0}

    def cancel(self):
        calls["n"] += 1
        return calls["n"] > 3        # three training batches, then cancel at validation
    monkeypatch.setattr(SegFormerTrainer, "_cancel_requested", cancel)
    trainer, _ = train(tmp_path, dataset)
    assert trainer.cancelled and len(trainer.loss_values) == 1 and trainer.epoch_list == []
    assert os.listdir(tmp_path / "out" / "validation_overlays") == ["ep001_sample00.png"]


def test_non_finite_loss_stops_training(tmp_path, dataset, qapp, gpu, no_download, monkeypatch):
    monkeypatch.setattr(SegFormerTrainer, "_compute_loss",
                        lambda self, logits, masks, n: logits.sum() * float("nan"))
    with pytest.raises(SegFormerError, match="training loss became nan at epoch 1"):
        train(tmp_path, dataset)


def test_unexpected_error_is_reported_with_epoch(tmp_path, dataset, qapp, gpu, no_download, monkeypatch):
    def broken(self, *a):
        raise RuntimeError("disk full")
    monkeypatch.setattr(SegFormerTrainer, "evaluate", broken)
    with pytest.raises(SegFormerError, match="(?s)failed during epoch 1.*RuntimeError: disk full"):
        train(tmp_path, dataset)


def test_report_failure_keeps_checkpoints(tmp_path, dataset, qapp, gpu, no_download, monkeypatch):
    def broken(self, **kw):
        raise ValueError("no fonts")
    monkeypatch.setattr(SegFormerTrainer, "_plot_training_graphs", broken)
    with pytest.raises(SegFormerError, match="(?s)checkpoints were saved.*no fonts"):
        train(tmp_path, dataset, num_epochs=1)
    assert any(p.endswith(".torch") for p in os.listdir(tmp_path / "out"))


def test_too_few_images_for_validation(tmp_path, qapp, gpu, no_download):
    small = make_dataset(tmp_path / "small", n=5)
    with pytest.raises(SegFormerError, match="(?s)training set has 5 image.*validation set has 0"):
        train(tmp_path, small)


def test_unknown_category(tmp_path, dataset, qapp, gpu, no_download):
    with pytest.raises(SegFormerError, match="(?s)could not be loaded.*'Sky' not found"):
        train(tmp_path, dataset, target_category_name="Sky")


def test_model_without_target_class(tmp_path, dataset, qapp, gpu):
    one = tiny_segformer(1)
    with pytest.raises(SegFormerError, match="has 1 class"):
        SegFormerTrainer(config(tmp_path)).train([dataset[0]], [dataset[1]], model=one)


def test_evaluate_with_perfect_predictions(tmp_path, qapp):
    t = SegFormerTrainer(config(tmp_path))
    t._loss_spec = [("ce", torch.nn.CrossEntropyLoss(ignore_index=255))]
    masks = torch.zeros(2, 8, 8)
    masks[:, :4] = 1

    class Perfect(torch.nn.Module):
        def forward(self, pixel_values):
            logits = torch.stack([(1 - masks) * 20 - 10, masks * 20 - 10], dim=1)
            return types.SimpleNamespace(logits=logits)
    avg_loss, acc, miou, dice, iou, metrics = t.evaluate(Perfect(), [(torch.zeros(2, 3, 8, 8), masks)],
                                                         None, None, 2)
    assert acc == 1.0 and miou == 1.0 and round(dice, 6) == 1.0 and metrics["f1"] == pytest.approx(1.0)
    assert 0.0 < metrics["threshold"] < 1.0 and len(t.val_true_list) == 128 and sum(t.val_pred_list) == 64


def test_evaluate_with_no_images(tmp_path):
    t = SegFormerTrainer(config(tmp_path))
    with pytest.raises(SegFormerError, match="no images to evaluate"):
        t.evaluate(torch.nn.Identity(), [], None, None, 2)

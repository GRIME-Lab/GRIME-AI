#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/sam2_trainer.py: loss and metric helpers, settings, the full training pipeline (split manifest, seasonal
hold-out, prompts, batched training from cached embeddings, validation, checkpoint ranking, re-validation of the best
checkpoint, overlays, blob-filter statistics, graphs, report and model card), early stopping, cancel and errors.

SAM 2 itself is replaced by the small stand-in in fake_sam2 (see sam2_stub.py), loaded through the same config
file, base checkpoint and predictor calls GRIME AI uses, so every step of the trainer runs for real on the CPU. Images
are generated 48 x 64 frames named like USGS HIVIS images (Missouri River at Hermann) so seasons come from the names.
Runs in a temporary GRIME-AI folder. Skipped when torch, omegaconf or hydra is not installed.
"""
import csv
import json
import os

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")
pytest.importorskip("hydra")

from .sam2_stub import fake_sam2  # noqa: E402

SITE = "MO_Missouri_River_at_Hermann___"
DATES = ["2023-01-05T19-00-25Z", "2023-02-05T19-00-25Z", "2023-04-05T19-00-25Z", "2023-05-05T19-00-25Z",
         "2023-07-05T19-00-25Z", "2023-08-05T19-00-25Z", "2023-10-05T19-00-25Z", "2023-11-05T19-00-25Z"]
H, W = 48, 64
CATEGORIES = [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}]


@pytest.fixture(scope="module")
def sam2mod(tmp_path_factory):
    with fake_sam2(tmp_path_factory.mktemp("sam2pkg")):
        import GRIME_AI.ml_core.sam2_trainer as m
        m.device = torch.device("cpu")
        yield m


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def no_dialogs(monkeypatch, sam2mod):
    shown = []
    monkeypatch.setattr(sam2mod.App_QMessageBox, "displayMsgBox", lambda self: shown.append(self.windowTitle()))
    return shown


def polygon(x0, y0, x1, y1):
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


def make_dataset(folder, dates=DATES, soil_only=()):
    """One image per date: a water band whose position shifts with the image, soil along the bottom."""
    folder.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    rng = np.random.default_rng(5)
    for i, date in enumerate(dates, 1):
        name = f"{SITE}{date}.jpg"
        img = rng.integers(70, 110, (H, W, 3), dtype=np.uint8)
        top = 6 + (i % 4) * 2
        img[top:top + 14] = (190, 110, 30)
        cv2.imwrite(str(folder / name), img)
        images.append({"id": i, "file_name": name, "width": W, "height": H})
        if name not in soil_only:
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1, "iscrowd": 0,
                         "segmentation": polygon(0, top, W - 1, top + 13), "area": W * 14, "bbox": [0, top, W, 14]})
        anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 2, "iscrowd": 0,
                     "segmentation": polygon(0, 38, W - 1, H - 1), "area": W * 10, "bbox": [0, 38, W, 10]})
    ann = folder / "instances_default.json"
    ann.write_text(json.dumps({"images": images, "annotations": anns, "categories": CATEGORIES}))
    return str(folder), str(ann)


@pytest.fixture
def dataset(tmp_path):
    return make_dataset(tmp_path / "images")


def site_config(dataset=("", ""), **kw):
    cfg = {"siteName": "Hermann", "learningRates": [0.001], "weight_decay": 0.0, "number_of_epochs": 2,
           "early_stopping": False, "patience": 3, "batch_size": 2, "train_split": 0.75, "val_split": 0.25,
           "validation_overlay_samples": 2, "validation_overlay_mode": "last", "lr_scheduler_enabled": True,
           "max_best_checkpoints": 3, "max_pixel_samples": 500,
           "Path": [{"siteName": "Hermann", "directoryPaths": {"folders": [dataset[0]], "annotations": [dataset[1]]}}],
           "train_model": {"TRAINING_CATEGORIES": [{"label_id": "1", "label_name": "Water"}]}}
    cfg.update(kw)
    return cfg


def trainer(sam2mod, dataset=("", ""), **kw):
    return sam2mod.SAM2Trainer(site_config=site_config(dataset, **kw))


def files_under(folder):
    return [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs]


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_normalize_centroid(sam2mod):
    assert sam2mod._normalize_centroid(0, 47, 64, 48) == (0.0, 1.0)
    assert sam2mod._normalize_centroid(63, 0, 64, 48) == (1.0, 0.0)
    with pytest.raises(ValueError, match="w=1"):
        sam2mod._normalize_centroid(0, 0, 1, 10)


def test_pooled_iou(sam2mod):
    assert sam2mod.compute_mean_iou([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(1 / 3)
    assert sam2mod.compute_mean_iou([1, 1, 0, 0], [1, 0, 1, 0], weights=[3, 1, 1, 1]) == pytest.approx(3 / 5)
    assert sam2mod.compute_mean_iou([0, 0], [0, 0]) == 1.0


def test_dice_and_iou_from_probabilities(sam2mod):
    probs = torch.tensor([[[[0.9, 0.8], [0.2, 0.1]]]])
    target = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    assert sam2mod.dice_coeff_from_probs(probs, target) == pytest.approx(0.5, abs=1e-5)
    assert sam2mod.iou_from_probs(probs, target) == pytest.approx(1 / 3, abs=1e-5)
    loss = sam2mod.DiceLoss()(probs, target)
    assert float(loss) == pytest.approx(1 - (2 * 1.1) / (2.0 + 2.0), abs=1e-5)
    assert float(sam2mod.DiceLoss()(target, target)) == pytest.approx(0.0, abs=1e-6)


def test_unwrap_mask(sam2mod):
    m = np.ones((2, 2))
    assert sam2mod.unwrap_mask(m) is m
    assert sam2mod.unwrap_mask(["x", m]) is m and sam2mod.unwrap_mask((m, 0.9)) is m
    with pytest.raises(ValueError, match="List contains no ndarray"):
        sam2mod.unwrap_mask(["x"])
    with pytest.raises(ValueError, match="Tuple contains no ndarray"):
        sam2mod.unwrap_mask((1, 2))


def test_threshold_optimal_metrics(sam2mod):
    thr, dice, iou = sam2mod.SAM2Trainer._threshold_optimal_metrics([1, 1, 0, 0], [0.9, 0.7, 0.6, 0.1])
    assert (thr, dice, iou) == (pytest.approx(0.7), 1.0, 1.0)
    thr, dice, iou = sam2mod.SAM2Trainer._threshold_optimal_metrics([1, 0, 1], [0.9, 0.8, 0.1])
    assert (thr, dice, iou) == (pytest.approx(0.1), pytest.approx(0.8), pytest.approx(2 / 3))
    assert sam2mod.SAM2Trainer._threshold_optimal_metrics([], []) == (0.5, 0.0, 0.0)


# ----------------------------------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------------------------------
def test_settings_from_caller(sam2mod, user_root):
    cfg = site_config(batch_size=0, validation_overlay_mode="Every", blob_filter_radius=0.05)
    t = sam2mod.SAM2Trainer(site_config=cfg)
    t.site_config["siteName"] = "changed"
    assert cfg["siteName"] == "Hermann"                                     # the caller's dict is copied
    assert (t.batch_size, t.validation_overlay_mode, t.blob_filter_radius) == (1, "every", 0.05)
    assert t.optimizer_type == "AdamW" and t.loss_function == "BCE + Dice + Score"
    assert os.path.dirname(t.model_output_folder) == os.path.join(str(user_root / "Models"), "sam2")
    assert os.path.isdir(t.model_output_folder)


def test_settings_defaults(sam2mod, user_root):
    cfg = site_config()
    for key in ("batch_size", "blob_filter_radius", "validation_overlay_mode", "max_best_checkpoints"):
        cfg.pop(key, None)
    cfg["batchSize"] = 3
    t = sam2mod.SAM2Trainer(site_config=cfg)
    assert t.batch_size == 3 and t.blob_filter_radius == pytest.approx(50 / np.hypot(2000, 1000))
    assert t.max_best_checkpoints == sam2mod.ModelConfigManager.get_default("max_best_checkpoints")


def test_settings_from_hydra_cfg_and_from_disk(sam2mod, user_root):
    from omegaconf import OmegaConf
    t = sam2mod.SAM2Trainer(cfg=OmegaConf.create({"site_config": site_config(siteName="Platte")}))
    assert t.site_name == "Platte"
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    (settings / "site_config.json").write_text(json.dumps(site_config(siteName="Niobrara")))
    assert sam2mod.SAM2Trainer().site_name == "Niobrara"


def test_output_folder_failure(sam2mod, user_root, monkeypatch):
    import GRIME_AI.recipe_manager.recipe_manager as rm

    def broken():
        raise OSError("drive missing")
    monkeypatch.setattr(rm, "get_models_root", broken)
    assert trainer(sam2mod).model_output_folder is None


@pytest.mark.parametrize("mode, interval, expected", [("every", 5, [1, 2, 3, 4, 5]), ("interval", 2, [2, 4, 5]),
                                                      ("last", 5, [5])])
def test_overlay_policy(sam2mod, user_root, mode, interval, expected):
    t = trainer(sam2mod, validation_overlay_mode=mode, validation_overlay_interval=interval)
    assert [e for e in range(1, 6) if t._should_save_overlays(e, 5)] == expected


def test_build_unique_categories(sam2mod, user_root, tmp_path, capsys):
    a, b, bad = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "bad.json"
    a.write_text(json.dumps({"categories": [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}]}))
    b.write_text(json.dumps({"categories": [{"id": 2, "name": "Sky"}, {"id": 3, "name": "Water"}, {"id": 4},
                                            {"id": 5, "name": "Snow"}, {"id": 1, "name": "Water"}]}))
    bad.write_text("{ broken")
    cats = trainer(sam2mod).build_unique_categories([str(a), str(b), str(bad)])
    assert sorted((c["id"], c["name"]) for c in cats) == [(1, "Water"), (2, "Soil"), (5, "Snow")]
    out = capsys.readouterr().out
    assert "ID conflict: 2" in out and "Name conflict: 'Water'" in out and "Failed loading" in out


def test_dedupe_centroids_and_diagnostic_report(sam2mod, user_root):
    t = trainer(sam2mod)
    t.category_centroids = {1: [{"centroid_px": (10, 10)}, {"centroid_px": (12, 11)}, {"centroid_px": (30, 10)}],
                            2: []}
    t._centroid_diag_rows = [{"image": "a.jpg", "outcome": "centroid_recorded", "centroid_px": "(10, 10)",
                              "centroid_norm": "", "detail": ""}]
    t._deduplicate_centroids(tolerance_px=5)
    assert [c["centroid_px"] for c in t.category_centroids[1]] == [(10, 10), (30, 10)]
    assert not hasattr(t, "_centroid_diag_rows")
    report = os.path.join(t.model_output_folder, "diagnostics", f"{t.formatted_time}_Hermann_centroid_diagnostic.csv")
    with open(report, newline="") as f:
        assert list(csv.DictReader(f))[0]["outcome"] == "centroid_recorded"


# ----------------------------------------------------------------------------------------------------------------------
# Full training pipeline
# ----------------------------------------------------------------------------------------------------------------------
def test_full_training_pipeline(sam2mod, user_root, dataset, qapp, no_dialogs):
    det_before = torch.are_deterministic_algorithms_enabled()
    t = trainer(sam2mod, dataset)
    t.run_training_pipeline()
    out = t.model_output_folder
    names = files_under(out)

    assert torch.are_deterministic_algorithms_enabled() == det_before
    assert t.num_train_images == 6 and t.num_val_images == 2 and t.epoch_list == [1, 2]
    assert len(t.loss_values) == 2 and len(t.val_dice_values) == 2 and len(t.lr_values) == 2
    assert t.base_checkpoint_name == "sam2.1_hiera_large.pt" and t.training_time_seconds > 0

    # Split manifest: images by root-relative path and content hash
    manifest = json.loads(open(t.split_manifest_path, encoding="utf-8").read())
    assert manifest["counts"] == {"train": 6, "val": 2} and manifest["dataset_roots"] == {
        "root_0": os.path.normpath(os.path.abspath(dataset[0]))}
    entry = manifest["train"][0]
    assert entry["root"] == "root_0" and "/" not in entry["relative_path"] and len(entry["sha256"]) == 64
    assert manifest["annotation_files"][0]["file_name"] == "instances_default.json"

    # Checkpoints: ranked by validation loss, with everything inference needs
    ckpts = sorted(os.path.basename(p) for p in names if p.endswith(".torch"))
    assert ckpts[0].startswith("best_1st_Water_epoch") and ckpts[0].endswith("_lr0.001.torch")
    best = torch.load(t.get_best_checkpoint_path(), map_location="cpu", weights_only=False)
    assert best["target_category_name"] == "Water" and best["base_model"] == "sam2"
    assert set(best["category_centroids"]) == {1, 2} and best["prompt_protocol"]["mode"] == "pooled"
    assert best["training_split_manifest"] == os.path.basename(t.split_manifest_path)

    # The image encoder is never trained (embeddings are cached under no_grad)
    base = torch.load(os.path.join(os.path.dirname(sam2mod.importlib.util.find_spec("sam2").origin),
                                   "checkpoints", "sam2.1_hiera_large.pt"), map_location="cpu")["model"]
    for k, v in best["model_state_dict"].items():
        if k.startswith("image_encoder."):
            assert torch.equal(v, base[k]), k
    assert any(not torch.equal(v, base[k]) for k, v in best["model_state_dict"].items()
               if k.startswith("sam_mask_decoder."))

    # Foreground ratio is the water fraction only (13 of 48 rows); with soil it would be 23 of 48
    assert t.foreground_stats["train"]["count"] == 6
    assert t.foreground_stats["train"]["mean"] == pytest.approx(13 / H, abs=0.01)

    assert t.best_eval["selection_rule"] == "lowest validation loss" and t.best_eval["n_val_images"] == 2
    assert t.suggested_blob_radius_result["n_images"] >= 1
    assert any("validation_overlays" in p and "_val_overlay_ep002_" in p for p in names)
    assert any("_val_overlay_best_ep" in p for p in names)
    assert any(p.endswith("_centroid_diagnostic.csv") for p in names)
    assert any(p.endswith("_training_and_validation_sets.json") for p in names)
    assert any(p.endswith(".pdf") for p in names) and any(p.endswith("_model_card.md") for p in names)
    metrics_csv = next(p for p in names if "_metrics_lr" in p and p.endswith(".csv"))
    with open(metrics_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["epoch"] for r in rows] == ["1", "2"] and rows[0]["val_loss"] != ""
    config_txt = open(os.path.join(out, f"{t.formatted_time}_Hermann_configuration.txt")).read()
    assert "Optimizer: AdamW" in config_txt and "LR Scheduler: ReduceLROnPlateau" in config_txt
    assert "Batch Size: 2" in config_txt and "Training Split Manifest:" in config_txt
    assert no_dialogs == []


def test_two_learning_rates(sam2mod, user_root, dataset, qapp, no_dialogs):
    """Each learning rate trains in full; closing one run's progress wheel does not cancel the next."""
    t = trainer(sam2mod, dataset, number_of_epochs=1, learningRates=[0.001, 0.002])
    t.run_training_pipeline()
    assert no_dialogs == []
    assert sorted(os.path.basename(p)[-14:] for _, p in t.best_checkpoints) == ["_lr0.001.torch", "_lr0.002.torch"]
    reports = sorted(os.path.basename(p) for p in files_under(t.model_output_folder) if "Training_Report_lr" in p)
    assert len(reports) == 2
    assert reports[0].endswith("_Training_Report_lr0.00100.pdf") and reports[1].endswith("_Training_Report_lr0.00200.pdf")


def test_two_categories(sam2mod, user_root, dataset, qapp, no_dialogs):
    t = trainer(sam2mod, dataset, number_of_epochs=1,
                train_model={"TRAINING_CATEGORIES": [{"label_id": "1", "label_name": "Water"},
                                                     {"label_id": "2", "label_name": "Soil"}]})
    t.run_training_pipeline()
    assert no_dialogs == []
    assert sorted(os.path.basename(p).split("_")[2] for _, p in t.best_checkpoints) == ["Soil", "Water"]


def test_ground_truth_prompts_and_per_image_encoding(sam2mod, user_root, dataset, qapp, no_dialogs, monkeypatch):
    def no_batch(self, images):
        raise RuntimeError("batch encoding not supported")
    predictor_cls = sam2mod.SAM2ImagePredictor
    monkeypatch.setattr(predictor_cls, "set_image_batch", no_batch)
    t = trainer(sam2mod, dataset, number_of_epochs=1, train_prompt_mode="gt", val_prompt_mode="gt",
                lr_scheduler_enabled=False)
    t.run_training_pipeline()
    assert t.epoch_list == [1] and t.get_best_checkpoint_path()
    assert "LR Scheduler: None" in open(os.path.join(
        t.model_output_folder, f"{t.formatted_time}_Hermann_configuration.txt")).read()


def test_seasonal_holdout(sam2mod, user_root, dataset, qapp, no_dialogs):
    t = trainer(sam2mod, dataset, number_of_epochs=1, holdout_seasons=["Winter"], train_split=0.5, val_split=0.5)
    t.run_training_pipeline()
    manifest_csv = os.path.join(t.model_output_folder, "meteorological_winter_seasonal_holdouts.csv")
    with open(manifest_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["Image Filename"] for r in rows) == [f"{SITE}{DATES[0]}.jpg", f"{SITE}{DATES[1]}.jpg"]
    assert {r["Hold-Out Seasons"] for r in rows} == {"Winter"} and rows[0]["File Date"]
    used = {e["file_name"] for e in t.split_manifest["train"] + t.split_manifest["val"]}
    assert len(used) == 6 and not used & {r["Image Filename"] for r in rows}
    assert t.split_manifest["split_settings"]["holdout_seasons"] == ["Winter"]


def test_legacy_knockout_season_key(sam2mod, user_root, dataset, qapp, no_dialogs, capsys):
    t = trainer(sam2mod, dataset, number_of_epochs=1, knockout_season="Summer")
    t.run_training_pipeline()
    assert "Excluded 2 images from Summer" in capsys.readouterr().out


def test_holdout_matching_nothing_warns(sam2mod, user_root, tmp_path, qapp, no_dialogs, capsys):
    data = make_dataset(tmp_path / "spring", dates=DATES[2:4] * 1)
    t = trainer(sam2mod, data, number_of_epochs=1, holdout_seasons=["Winter"], train_split=0.5, val_split=0.5)
    t.run_training_pipeline()
    assert "excluded 0 images" in capsys.readouterr().out


def test_images_without_target_are_skipped(sam2mod, user_root, tmp_path, qapp, no_dialogs):
    soil_only = f"{SITE}{DATES[0]}.jpg"
    data = make_dataset(tmp_path / "mixed", soil_only=(soil_only,))
    t = trainer(sam2mod, data, number_of_epochs=1, train_split=1.0, val_split=0.0)
    t.run_training_pipeline()
    assert t._train_cache[os.path.normpath(os.path.join(data[0], soil_only))] is None
    assert t.epoch_list == [] and t.loss_values and t.get_best_checkpoint_path() is None


def test_no_training_category(sam2mod, user_root, dataset):
    with pytest.raises(ValueError, match="No training categories configured"):
        trainer(sam2mod, dataset, train_model={"TRAINING_CATEGORIES": []}).run_training_pipeline()


def test_unknown_training_category(sam2mod, user_root, dataset):
    t = trainer(sam2mod, dataset, train_model={"TRAINING_CATEGORIES": [{"label_id": "9", "label_name": "Sky"}]})
    with pytest.raises(ValueError, match="Label 'Sky' not found"):
        t.run_training_pipeline()
    assert t.best_checkpoints == []


def test_image_removed_after_listing_stops_before_training(sam2mod, user_root, dataset):
    t = trainer(sam2mod, dataset)
    real_split = t.dataset_util.split_dataset

    def split_then_remove(*a, **kw):
        result = real_split(*a, **kw)
        os.remove(result[0][0])
        return result
    t.dataset_util.split_dataset = split_then_remove
    with pytest.raises(FileNotFoundError, match="1 image file"):
        t.run_training_pipeline()
    assert t.sam2_model is None


def test_no_training_images(sam2mod, user_root, dataset, capsys):
    t = trainer(sam2mod, dataset, train_split=0.0, val_split=1.0)
    t.run_training_pipeline()
    assert "No training images found!" in capsys.readouterr().out and t.sam2_model is None


def test_early_stopping_still_writes_overlays(sam2mod, user_root, dataset, qapp, no_dialogs, monkeypatch):
    real = sam2mod.SAM2Trainer._validate_one_epoch

    def flat(self, **kw):
        result = real(self, **kw)
        return (0.5,) + tuple(result[1:])
    monkeypatch.setattr(sam2mod.SAM2Trainer, "_validate_one_epoch", flat)
    t = trainer(sam2mod, dataset, number_of_epochs=5, early_stopping=True, patience=1)
    t.run_training_pipeline()
    assert t.early_stopped and t.early_stop_epoch == 2 and t.epoch_list == [1, 2]
    overlays = os.listdir(os.path.join(t.model_output_folder, "validation_overlays"))
    assert any("_val_overlay_best_ep001_" in f for f in overlays)
    assert len(t.best_checkpoints) == 1


def test_cancel_during_training(sam2mod, user_root, dataset, qapp, no_dialogs, monkeypatch):
    t = trainer(sam2mod, dataset)
    real = t._train_one_epoch

    def cancel_first(**kw):
        t.progress_bar_closed = True
        return real(**kw)
    monkeypatch.setattr(t, "_train_one_epoch", cancel_first)
    t.run_training_pipeline()
    assert no_dialogs == ["Model Training Terminated"] and t.loss_values == [] and t.best_checkpoints == []


def test_cancel_during_validation(sam2mod, user_root, dataset, qapp, no_dialogs, monkeypatch):
    t = trainer(sam2mod, dataset)
    real = t._validate_one_epoch

    def cancel_first(**kw):
        t.progress_bar_closed = True
        return real(**kw)
    monkeypatch.setattr(t, "_validate_one_epoch", cancel_first)
    t.run_training_pipeline()
    assert no_dialogs == ["Validation Terminated"] and len(t.loss_values) == 1 and t.epoch_list == []


def test_divergence_stops_training(sam2mod, user_root, dataset, qapp, no_dialogs, monkeypatch, capsys):
    t = trainer(sam2mod, dataset, number_of_epochs=3)
    monkeypatch.setattr(t, "_train_one_epoch", lambda **kw: (float("nan"), 0.5, 0.5, 0.5))
    t.run_training_pipeline()
    assert "Training diverged" in capsys.readouterr().out and t.epoch_list == []


# ----------------------------------------------------------------------------------------------------------------------
# Checkpoints and blob filter
# ----------------------------------------------------------------------------------------------------------------------
def fitted_trainer(sam2mod, dataset):
    """A trainer with the stand-in model loaded, ready to save checkpoints."""
    from sam2.modeling.sam2_base import SAM2Base
    t = trainer(sam2mod, dataset, max_best_checkpoints=2)
    t.sam2_model = SAM2Base()
    t.categories = CATEGORIES
    return t, sam2mod.SAM2ImagePredictor(t.sam2_model)


def test_checkpoints_keep_the_best_two(sam2mod, user_root, dataset):
    t, predictor = fitted_trainer(sam2mod, dataset)
    for epoch, loss in [(1, 0.5), (2, 0.4), (3, 0.6), (4, 0.3)]:
        t._save_model_checkpoint(predictor, 0.001, epoch, suffix=f"valbest_ep{epoch:03d}", val_loss=loss,
                                 target_category_name="Water")
    names = sorted(f for f in os.listdir(t.model_output_folder) if f.endswith(".torch"))
    assert names == ["best_1st_Water_epoch004_valloss0.3000_lr0.001.torch",
                     "best_2nd_Water_epoch002_valloss0.4000_lr0.001.torch"]
    assert t.get_best_checkpoint_path().endswith(names[0])
    assert t._find_run_best_checkpoint("Water", 0.001, 4).endswith(names[0])
    assert t._find_run_best_checkpoint("Water", 0.001, 1) is None
    assert t._save_model_checkpoint(predictor, 0.001, 9, suffix="final", val_loss=0.1) is None
    assert t._extract_epoch_from_path("no_number.torch") == 0


def test_update_checkpoints_with_blob_filter(sam2mod, user_root, dataset):
    t, predictor = fitted_trainer(sam2mod, dataset)
    t._save_model_checkpoint(predictor, 0.001, 1, suffix="valbest_ep001", val_loss=0.5, target_category_name="Water")
    t.best_checkpoints.append((0.9, os.path.join(t.model_output_folder, "gone.torch")))
    t._update_checkpoints_blob_radius(0.07, {"centroid_mean": [1, 2], "centroid_cov": [[1, 0], [0, 1]], "n_sigma": 3.0,
                                             "centroids": [[1, 2]], "knn_k": 1, "knn_threshold": 4.0,
                                             "suggested_mode": "knn"})
    ckpt = torch.load(t.best_checkpoints[0][1], map_location="cpu", weights_only=False)
    assert ckpt["blob_filter_mahal_fraction"] == 0.07 and ckpt["blob_filter_n_sigma"] == 3.0
    assert ckpt["suggested_blob_filter_mode"] == "knn" and ckpt["blob_filter_radius"] == t.blob_filter_radius
    t._update_checkpoints_blob_radius(None)
    assert "blob_filter_mahal_fraction" in torch.load(t.best_checkpoints[0][1], map_location="cpu",
                                                      weights_only=False)


def test_blob_filter_distribution(sam2mod, user_root, dataset):
    t = trainer(sam2mod, dataset)
    t.categories = CATEGORIES
    t.dataset = t.dataset_util.load_images_and_annotations([dataset[0]], [dataset[1]], "Water")
    t.annotation_index = t.dataset_util.build_annotation_index(t.dataset)
    images = [p for d in t.dataset.values() for p in d["images"]]
    result = t._compute_blob_filter_distribution(images, "Water")
    assert result["n_images"] == 8 and result["diagonal_px"] == pytest.approx(80.0)
    assert result["centroid_mean"][0] == pytest.approx(31.5, abs=0.5)
    assert result["centroid_cov"] is not None and result["n_sigma"] >= 2.5 and result["knn_k"] == 1
    assert result["suggested_mode"] in ("mahalanobis", "knn")
    assert t._compute_blob_filter_distribution(images, "Sky") is None
    t.blob_filter_mahal_fraction = result["fallback_fraction"]
    assert t._report_blob_radius_frac == result["fallback_fraction"]


def test_blob_filter_mode_suggestion(sam2mod, user_root):
    t = trainer(sam2mod)
    assert t._suggest_blob_filter_mode(np.zeros((3, 2)))[0] == "circular"
    rng = np.random.default_rng(0)
    two = np.vstack([rng.normal([10, 10], 0.5, (20, 2)), rng.normal([90, 90], 0.5, (20, 2))])
    assert t._suggest_blob_filter_mode(two)[0] == "knn"
    assert t._suggest_blob_filter_mode(rng.normal([50, 50], 5, (40, 2)))[0] == "mahalanobis"


def test_lr_reduction_is_reported(sam2mod, user_root, capsys):
    t = trainer(sam2mod)
    t.lr_values = []
    t.lr_scheduler_min_lr = 0.0005
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=0)
    t._step_lr_scheduler(sched, opt, 1.0, 1)
    t._step_lr_scheduler(sched, opt, 1.0, 2)
    t._step_lr_scheduler(None, opt, 1.0, 3)
    assert t.lr_values == [0.001, 0.0005, 0.0005]
    out = capsys.readouterr().out
    assert "learning rate reduced 1.000e-03 -> 5.000e-04" in out and "reached min_lr" in out

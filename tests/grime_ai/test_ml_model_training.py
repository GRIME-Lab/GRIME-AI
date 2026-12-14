#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/ml_model_training.py: reading the training settings, merging categories across annotation files, the
training dispatcher for SAM2, SegFormer (with and without LoRA) and YOLO, and how SegFormer failures are reported in
the GUI and from the command line.

SegFormer runs for real on the CPU with a very small SegFormer built in place of the download (as in
test_segformer_trainer.py). The SAM2 and YOLO trainers are replaced with stand-ins that record how they were called.
Runs in a temporary GRIME-AI folder. Skipped when torch, transformers or peft is not installed.
"""
import json
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import GRIME_AI.ml_core.ml_model_training as mt  # noqa: E402
import GRIME_AI.ml_core.segformer_trainer as st  # noqa: E402
from GRIME_AI.ml_core.segformer_errors import SegFormerError  # noqa: E402

from .test_segformer_trainer import CATEGORIES, make_dataset, tiny_segformer  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def site_config(folder="", ann="", **kw):
    cfg = {"siteName": "Hermann", "learningRates": [0.001], "weight_decay": 0.01, "number_of_epochs": 1,
           "early_stopping": False, "patience": 3, "batch_size": 4, "num_workers": 0, "lr_scheduler_enabled": False,
           "validation_overlay_samples": 1,
           "Path": [{"siteName": "Hermann", "directoryPaths": {"folders": [folder], "annotations": [ann]}}],
           "train_model": {"TRAINING_CATEGORIES": [{"label_id": "1", "label_name": "Water"}]}}
    cfg.update(kw)
    return cfg


@pytest.fixture
def dataset(tmp_path):
    return make_dataset(tmp_path / "images")


@pytest.fixture
def segformer_ready(monkeypatch, qapp):
    """Tiny model instead of the download, the GPU check answered yes, and an error dialog turned into a test
    failure (a real dialog would wait for a click)."""
    from PyQt5.QtWidgets import QMessageBox

    def no_dialog(parent, title, text):
        raise AssertionError(f"{title}: {text}")
    monkeypatch.setattr(QMessageBox, "critical", no_dialog)
    monkeypatch.setattr(st, "SegformerForSemanticSegmentation",
                        types.SimpleNamespace(from_pretrained=lambda name, **kw: tiny_segformer()))
    monkeypatch.setattr(st.device_utils, "gpu_available", lambda: True)


def write_ann(path, cats):
    path.write_text(json.dumps({"images": [], "annotations": [], "categories": cats}))
    return str(path)


# ----------------------------------------------------------------------------------------------------------------------
# Settings and categories
# ----------------------------------------------------------------------------------------------------------------------
def test_reads_given_settings(user_root):
    m = mt.MLModelTraining(site_config=site_config(max_best_checkpoints=4))
    assert (m.site_name, m.learning_rates, m.weight_decay, m.num_epochs) == ("Hermann", [0.001], 0.01, 1)
    assert (m.max_best_checkpoints, m.early_stopping, m.patience) == (4, False, 3)
    assert m.optimizer_type == "AdamW" and m.device == str(mt.device) and len(m.formatted_time) == 15


def test_reads_saved_settings_file(user_root):
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    (settings / "site_config.json").write_text(json.dumps(site_config(siteName="Platte")))
    m = mt.MLModelTraining()
    assert m.site_name == "Platte"
    assert m.max_best_checkpoints == mt.ModelConfigManager.get_default("max_best_checkpoints")


def test_normalize_files():
    assert mt.normalize_files([["a", "b"], ["c"]]) == ["a", "b", "c"]
    assert mt.normalize_files(["a", "b"]) == ["a", "b"] and mt.normalize_files([]) == []


def test_build_unique_categories_merges_and_skips_conflicts(tmp_path, user_root, capsys):
    a = write_ann(tmp_path / "a.json", [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}])
    b = write_ann(tmp_path / "b.json", [{"id": 1, "name": "Water"}, {"id": 2, "name": "Sky"},
                                        {"id": 3, "name": "Soil"}, {"id": 4}, {"id": 5, "name": "Snow"}])
    m = mt.MLModelTraining(site_config=site_config())
    cats = m.build_unique_categories([[a], [b]])
    assert sorted((c["id"], c["name"]) for c in cats) == [(1, "Water"), (2, "Soil"), (5, "Snow")]
    out = capsys.readouterr().out
    assert "ID conflict: 2" in out and "Name conflict: 'Soil'" in out and "bad category entry" in out


def test_build_unique_categories_unreadable_file(tmp_path, user_root):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    with pytest.raises(SegFormerError, match="could not be read"):
        mt.MLModelTraining(site_config=site_config()).build_unique_categories([str(bad)])


@pytest.mark.parametrize("train_model, message", [({}, "No training category"),
                                                  ({"TRAINING_CATEGORIES": []}, "No training category"),
                                                  ({"TRAINING_CATEGORIES": [{"label_name": ""}]},
                                                   "No training category"),
                                                  ({"TRAINING_CATEGORIES": [{"label_name": "Sky"}]},
                                                   "'Sky' is not defined.*Categories found: Soil, Water")])
def test_target_category_checks(user_root, train_model, message):
    m = mt.MLModelTraining(site_config=site_config(train_model=train_model))
    m.categories = CATEGORIES
    with pytest.raises(SegFormerError, match="(?s)" + message):
        m._segformer_target_category()


# ----------------------------------------------------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------------------------------------------------
def test_sam2_mode_hands_settings_to_trainer(user_root, monkeypatch):
    made = []

    class FakeSAM2Trainer:
        def __init__(self, cfg, parent_widget=None, site_config=None):
            made.append(site_config)
            self.trained = False

        def run_training_pipeline(self):
            self.trained = True

        def get_best_checkpoint_path(self):
            return "best.torch" if len(made) == 1 else None

    monkeypatch.setitem(sys.modules, "appcore.ml_core.sam2_trainer",
                        types.SimpleNamespace(SAM2Trainer=FakeSAM2Trainer))
    cfg = site_config()
    m = mt.MLModelTraining(site_config=cfg)
    trainer = m.Model_Training_Dispatcher(mode="SAM2")
    assert trainer.trained and made == [cfg]
    # The SAM2 trainer makes its own output folder; the dispatcher makes none beside it.
    assert m.model_output_folder is None and not os.path.exists(user_root / "Models" / "SAM2")
    assert mt.MLModelTraining(site_config=cfg).Model_Training_Dispatcher(mode="sam2").trained


def test_unknown_mode(user_root):
    with pytest.raises(ValueError, match="Unknown training mode: unet"):
        mt.MLModelTraining(site_config=site_config()).Model_Training_Dispatcher(mode="unet")


def test_yolo_without_ultralytics_says_so(user_root, monkeypatch):
    import importlib.util
    from PyQt5.QtWidgets import QMessageBox
    shown = []
    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "ultralytics"
                        else real_find(name, *a))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: shown.append(a[1]))
    assert mt.MLModelTraining(site_config=site_config()).Model_Training_Dispatcher(mode="yolo") is None
    assert shown == ["ultralytics Not Installed"]


def test_yolo_mode_runs_trainer(user_root, monkeypatch):
    import importlib.util
    ran = []

    class FakeYOLOTrainer:
        def __init__(self, cfg, parent_widget=None):
            ran.append("made")

        def run_training_pipeline(self):
            ran.append("trained")

    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "ultralytics"
                        else real_find(name, *a))
    monkeypatch.setitem(sys.modules, "appcore.ml_core.yolo_trainer",
                        types.SimpleNamespace(YOLOTrainer=FakeYOLOTrainer))
    mt.MLModelTraining(site_config=site_config()).Model_Training_Dispatcher(mode="yolo")
    assert ran == ["made", "trained"] and not os.path.exists(user_root / "Models" / "yolo")


def test_segformer_training(user_root, dataset, segformer_ready):
    m = mt.MLModelTraining(site_config=site_config(dataset[0], dataset[1]))
    assert m.Model_Training_Dispatcher(mode="segformer") is None
    out = m.model_output_folder
    assert out == os.path.join(str(user_root / "Models"), "segformer", f"{m.formatted_time}_Hermann")
    assert os.listdir(user_root / "Models" / "segformer") == [os.path.basename(out)]      # one folder, used
    ckpts = [f for f in os.listdir(out) if f.endswith(".torch")]
    assert ckpts and ckpts[0].startswith("best_1st_Water_epoch001")
    ckpt = torch.load(os.path.join(out, ckpts[0]), map_location="cpu", weights_only=False)
    assert ckpt["use_lora"] is False and ckpt["lora_config"] is None and ckpt["site_name"] == "Hermann"
    assert sorted(c["name"] for c in ckpt["categories"]) == ["Soil", "Water"]
    assert ckpt["segformer_input_size"] == mt.ModelConfigManager.get_default("segformer_input_size")


def test_segformer_training_with_lora(user_root, dataset, segformer_ready):
    m = mt.MLModelTraining(site_config=site_config(dataset[0], dataset[1], use_lora=True, lora_rank=2,
                                                   lora_alpha=4, lora_target_modules=["query", "value"]))
    m.Model_Training_Dispatcher(mode="segformer")
    ckpt_name = next(f for f in os.listdir(m.model_output_folder) if f.endswith(".torch"))
    ckpt = torch.load(os.path.join(m.model_output_folder, ckpt_name), map_location="cpu", weights_only=False)
    assert ckpt["use_lora"] is True
    assert ckpt["lora_config"]["r"] == 2 and ckpt["lora_config"]["lora_alpha"] == 4
    assert ckpt["lora_config"]["target_modules"] == ["query", "value"]
    assert ckpt["lora_config"]["modules_to_save"] == ["decode_head.classifier"]
    assert any("lora_A" in k for k in ckpt["model_state_dict"])


def test_run_segformer_lora_defaults(user_root, dataset, segformer_ready, monkeypatch):
    seen = {}
    real_init = mt.GeneralLoRAWrapper.__init__

    def spy(self, **kw):
        seen.update(kw)
        real_init(self, **kw)
    monkeypatch.setattr(mt.GeneralLoRAWrapper, "__init__", spy)
    m = mt.MLModelTraining(site_config=site_config())
    cfg = st.SegFormerConfig(num_epochs=1, batch_size=4, num_workers=0, device="cpu", amp=False, input_size=64,
                             output_dir=str(user_root / "out"), categories=CATEGORIES, target_category_name="Water",
                             site_name="Hermann", use_augmentation=False, lr_scheduler_enabled=False)
    m.run_segformer([dataset[0]], [dataset[1]], cfg, use_lora=True)
    assert seen["r"] == 16 and seen["alpha"] == 32 and seen["dropout"] == 0.05
    assert seen["target_modules"] == ["query", "key", "value"]
    assert seen["modules_to_save"] == ["decode_head.classifier"]


# ----------------------------------------------------------------------------------------------------------------------
# SegFormer failures
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw, message", [({"Path": []}, "No training image folders"),
                                         ({"use_lora": True, "lora_target_modules": []},
                                          "no LoRA target modules are selected")])
def test_segformer_setup_errors_from_command_line(user_root, dataset, monkeypatch, kw, message):
    from PyQt5.QtWidgets import QApplication
    monkeypatch.setattr(QApplication, "instance", staticmethod(lambda: None))
    m = mt.MLModelTraining(site_config=site_config(dataset[0], dataset[1], **kw))
    with pytest.raises(SegFormerError, match=message):
        m.Model_Training_Dispatcher(mode="segformer")


def test_unexpected_segformer_error_from_command_line(user_root, monkeypatch):
    from PyQt5.QtWidgets import QApplication
    monkeypatch.setattr(QApplication, "instance", staticmethod(lambda: None))
    m = mt.MLModelTraining(site_config=site_config())
    with pytest.raises(SegFormerError, match="(?s)unexpected error.*KeyError") as info:
        m._segformer_failed(KeyError("folders"))
    assert isinstance(info.value.__cause__, KeyError)


def test_segformer_error_in_gui_shows_message(user_root, dataset, qapp, monkeypatch):
    from PyQt5.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, text: shown.append((title, text)))
    m = mt.MLModelTraining(site_config=site_config(dataset[0], dataset[1],
                                                   train_model={"TRAINING_CATEGORIES": [{"label_name": "Sky"}]}))
    assert m.Model_Training_Dispatcher(mode="segformer") is None
    assert shown[0][0] == "SegFormer Training Error" and "'Sky' is not defined" in shown[0][1]
    m._segformer_failed(RuntimeError("boom"))
    assert "unexpected error" in shown[1][1] and "RuntimeError: boom" in shown[1][1]


def test_output_folder_error_is_reported(user_root, monkeypatch, capsys):
    import GRIME_AI.recipe_manager.recipe_manager as rm

    def broken():
        raise OSError("drive missing")
    monkeypatch.setattr(rm, "get_models_root", broken)
    m = mt.MLModelTraining(site_config=site_config())
    m._create_model_output_folder("segformer")
    assert m.model_output_folder is None and "Error creating folders: drive missing" in capsys.readouterr().out

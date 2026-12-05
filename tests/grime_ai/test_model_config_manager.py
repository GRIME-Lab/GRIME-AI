#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ML site configuration file: template, defaults, loading, saving, updating and backup."""
import json

import pytest

from GRIME_AI.dialogs.ML_image_processing.model_config_manager import DEFAULTED_KEYS, ModelConfigManager

SITE_KEYS = ("siteName", "folder_path", "available_folders", "selected_folders", "holdout_seasons",
             "segmentation_images_path")


# ----------------------------------------------------------------------------------------------------------------------
# Template and defaults
# ----------------------------------------------------------------------------------------------------------------------
def test_template_version_and_structure():
    from GRIME_AI.version import SW_VERSION
    t = ModelConfigManager.create_template()
    assert t["version"] == SW_VERSION
    assert set(t["load_model"]) >= {"SAM2_CHECKPOINT", "MODEL_CFG", "SEGFORMER_MODEL", "YOLO_MODEL",
                                    "SEGMENTATION_CATEGORIES"}
    assert t["Path"] == [{"siteName": "", "directoryPaths": {"folders": "", "annotations": ""}}]


def test_template_is_a_new_copy_each_time():
    a = ModelConfigManager.create_template()
    a["learningRates"].append(1.0)
    a["load_model"]["MODEL"] = "x"
    b = ModelConfigManager.create_template()
    assert b["learningRates"] == [0.0001] and b["load_model"]["MODEL"] == ""


@pytest.mark.parametrize("key, value", [("improvement_threshold_sigmas", 3), ("patience", 5),
                                        ("lr_scheduler_min_lr", 1e-7), ("blob_radius_mode", "Manual")])
def test_get_default(key, value):
    assert ModelConfigManager.get_default(key) == value


def test_get_default_unknown_key_uses_fallback():
    assert ModelConfigManager.get_default("no_such_key", fallback=42) == 42


def test_defaulted_keys_are_all_in_the_template():
    assert set(DEFAULTED_KEYS) <= set(ModelConfigManager.create_template())


def test_set_defaults_matches_template_values():
    t = ModelConfigManager.create_template()
    d = ModelConfigManager.set_defaults({})
    for key in DEFAULTED_KEYS:
        assert d[key] == t[key], key


def test_set_defaults_covers_output_and_blob_settings():
    d = ModelConfigManager.set_defaults({})
    assert d["save_probability_maps"] is True and d["save_diagnostic_panels"] is True
    assert d["blob_filter_radius"] == 0.0 and d["blob_radius_mode"] == "Manual"


def test_set_defaults_overwrite_resets_values_but_keeps_site_keys():
    cfg = {"patience": 99, "siteName": "KOLA", "selected_folders": ["a"]}
    ModelConfigManager.set_defaults(cfg, overwrite=True)
    assert cfg["patience"] == 5 and cfg["siteName"] == "KOLA" and cfg["selected_folders"] == ["a"]


def test_set_defaults_without_overwrite_fills_only_missing_or_empty():
    cfg = {"patience": 9, "device": "", "learningRates": [], "loss_function": None}
    ModelConfigManager.set_defaults(cfg, overwrite=False)
    assert cfg["patience"] == 9
    assert cfg["device"] == "gpu" and cfg["learningRates"] == [0.0001] and cfg["loss_function"] == "ce_dice"


def test_set_defaults_lists_are_not_shared_between_configs():
    a = ModelConfigManager.set_defaults({})
    a["lora_target_modules"].append("dense")
    assert ModelConfigManager.set_defaults({})["lora_target_modules"] == ["query", "key", "value"]


def test_set_defaults_nested_load_model():
    cfg = {"load_model": {"SAM2_CHECKPOINT": "mine.pt", "MODEL_CFG": ""}}
    ModelConfigManager.set_defaults(cfg, overwrite=False)
    assert cfg["load_model"]["SAM2_CHECKPOINT"] == "mine.pt"
    assert cfg["load_model"]["MODEL_CFG"] == "configs/sam2.1/sam2.1_hiera_l.yaml"
    ModelConfigManager.set_defaults(cfg, overwrite=True)
    assert cfg["load_model"]["SAM2_CHECKPOINT"] == "checkpoints/sam2.1_hiera_large.pt"


def test_set_defaults_with_load_model_null():
    """A hand-edited file can hold "load_model": null."""
    cfg = ModelConfigManager.set_defaults({"load_model": None}, overwrite=False)
    assert cfg["load_model"]["SAM2_CHECKPOINT"] == "checkpoints/sam2.1_hiera_large.pt"


# ----------------------------------------------------------------------------------------------------------------------
# Flattening
# ----------------------------------------------------------------------------------------------------------------------
def test_flatten_nested_dicts_and_lists_of_dicts():
    flat = ModelConfigManager._flatten_dict({"a": {"b": 1, "c": {"d": 2}},
                                             "Path": [{"siteName": "S", "directoryPaths": {"folders": "f"}}],
                                             "lr": [0.1, 0.2]})
    assert flat == {"a.b": 1, "a.c.d": 2, "Path[0].siteName": "S", "Path[0].directoryPaths.folders": "f",
                    "lr": [0.1, 0.2]}


def test_flatten_keeps_empty_lists():
    flat = ModelConfigManager._flatten_dict(ModelConfigManager.create_template())
    assert flat["available_folders"] == [] and flat["load_model.SEGMENTATION_CATEGORIES"] == []


# ----------------------------------------------------------------------------------------------------------------------
# Loading, saving, updating
# ----------------------------------------------------------------------------------------------------------------------
def test_load_existing_config(tmp_path):
    path = tmp_path / "site_config.json"
    path.write_text(json.dumps({"siteName": "KOLA", "patience": 7}))
    cfg = ModelConfigManager(str(path)).load_config()
    assert cfg == {"siteName": "KOLA", "patience": 7}


def test_load_missing_file_creates_folders_and_template(tmp_path):
    path = tmp_path / "a" / "b" / "site_config.json"
    cfg = ModelConfigManager(str(path)).load_config()
    assert cfg == ModelConfigManager.create_template()
    assert json.loads(path.read_text()) == cfg


@pytest.mark.parametrize("content", ["", "   \n", "{not json"])
def test_load_empty_or_invalid_file_writes_template(tmp_path, content):
    path = tmp_path / "site_config.json"
    path.write_text(content)
    cfg = ModelConfigManager(str(path)).load_config()
    assert cfg == ModelConfigManager.create_template()
    assert json.loads(path.read_text()) == cfg


def test_load_as_dataframe(tmp_path):
    path = tmp_path / "site_config.json"
    path.write_text(json.dumps({"siteName": "KOLA", "load_model": {"MODEL": "m.pt"}}))
    df = ModelConfigManager(str(path)).load_config(return_type="dataframe")
    assert df.shape == (1, 2) and df.loc[0, "load_model.MODEL"] == "m.pt"


def test_load_errors(tmp_path):
    with pytest.raises(ValueError, match="No filepath"):
        ModelConfigManager().load_config()
    path = tmp_path / "c.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="return_type"):
        ModelConfigManager(str(path)).load_config(return_type="xml")


def test_save_template(tmp_path):
    m = ModelConfigManager()
    m.save_template(str(tmp_path / "t.json"), apply_defaults=True)
    assert json.loads((tmp_path / "t.json").read_text()) == \
        ModelConfigManager.set_defaults(ModelConfigManager.create_template())


def test_save_config_round_trip(tmp_path):
    m = ModelConfigManager()
    with pytest.raises(ValueError, match="No configuration"):
        m.save_config(str(tmp_path / "c.json"))
    m.config = {"siteName": "KOLA"}
    m.save_config(str(tmp_path / "c.json"))
    assert ModelConfigManager(str(tmp_path / "c.json")).load_config() == {"siteName": "KOLA"}


def test_update_config_keeps_template_order_and_overlays(tmp_path):
    path = tmp_path / "c.json"
    m = ModelConfigManager(str(path))
    m.config = {"patience": 9, "custom_key": "kept"}
    m.update_config({"patience": 4, "siteName": "KOLA"})
    saved = json.loads(path.read_text())
    assert list(saved)[:2] == ["version", "siteName"]
    assert saved["patience"] == 4 and saved["siteName"] == "KOLA" and saved["custom_key"] == "kept"
    assert saved["batch_size"] == 32


def test_update_config_without_save_or_path():
    m = ModelConfigManager()
    m.update_config({"patience": 2}, save=False)
    assert m.config["patience"] == 2
    with pytest.raises(ValueError, match="No filepath"):
        m.update_config({"patience": 3})


def test_backup_config(tmp_path, capsys):
    path = tmp_path / "site_config.json"
    path.write_text(json.dumps({"siteName": "KOLA"}))
    m = ModelConfigManager(str(path))
    assert m.backup_config() == {"siteName": "KOLA"} and m.config == {"siteName": "KOLA"}
    backups = [p for p in tmp_path.iterdir() if p.name.endswith("_site_config.json") and p != path]
    assert len(backups) == 1 and json.loads(backups[0].read_text()) == {"siteName": "KOLA"}


def test_backup_config_missing_or_invalid(tmp_path):
    m = ModelConfigManager(str(tmp_path / "site_config.json"))
    assert m.backup_config() == {}
    (tmp_path / "site_config.json").write_text("{bad")
    assert m.backup_config() == {}
    with pytest.raises(ValueError):
        ModelConfigManager().backup_config()

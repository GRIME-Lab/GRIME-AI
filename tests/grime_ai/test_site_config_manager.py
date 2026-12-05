#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""utils/site_config_manager.py: the site config editor's core and command line: split checks, file round trips,
training-folder discovery, label consistency, training categories and the CLI flags. The editor window is tested in
test_site_config_editor.py.

Datasets are small generated folders, each with an instances_default.json and the images it lists. Category
names come from the sevmveblack PhenoCam annotations.
"""
import argparse
import json
import os

import pytest

import GRIME_AI.utils.site_config_manager as sm

CATS = [{"id": 1, "name": "Herbaceous"}, {"id": 2, "name": "Soil"}, {"id": 3, "name": "Infrastructure"}]


def make_dataset(folder, images=("a.jpg", "b.jpg"), cats=CATS, on_disk=None, orphan=False, extra=()):
    """Write a dataset folder: annotation file listing `images`, image files `on_disk` (default: same)."""
    folder.mkdir(parents=True, exist_ok=True)
    data = {"images": [{"id": i, "file_name": n} for i, n in enumerate(images, 1)],
            "annotations": [{"id": 1, "image_id": 99 if orphan else 1, "category_id": 1}],
            "categories": cats}
    (folder / "instances_default.json").write_text(json.dumps(data))
    for name in (images if on_disk is None else on_disk):
        (folder / name).write_bytes(b"x")
    for name in extra:
        (folder / name).write_bytes(b"x")
    return folder


@pytest.fixture
def sites(tmp_path):
    root = tmp_path / "sites"
    make_dataset(root / "Pecos" / "2023")
    make_dataset(root / "Pecos" / "2024", cats=CATS[:2])                                 # subset of canonical
    make_dataset(root / "Platte", cats=[{"id": 2, "name": "Herbaceous"}])                # id conflict
    make_dataset(root / "Broken", images=("a.jpg", "gone.jpg"), on_disk=("a.jpg",))      # missing image
    (root / "Empty").mkdir()
    return root


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "site_config.json"
    path.write_text(json.dumps({"siteName": "Hermann", "learningRates": [0.0001], "train_split": 0.9,
                                "val_split": 0.1, "other_tool": {"keep": True}}, indent=2))
    return path


def run(*argv):
    return sm.main([str(a) for a in argv])


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers and tables
# ----------------------------------------------------------------------------------------------------------------------
def test_tables_are_consistent():
    keys = [k for _, k, _, _ in sm._PARAMS]
    assert len(keys) == len(set(keys))
    assert set(keys) == set(sm._LABELS)
    assert set(sm._GROUP_TITLES) <= set(keys)
    assert all(kind != "choice" or key in sm._CHOICES for _, key, kind, _ in sm._PARAMS)


@pytest.mark.parametrize("text, value", [("true", True), ("Yes", True), (" 1 ", True), ("on", True),
                                         ("false", False), ("N", False), ("0", False), ("off", False)])
def test_str2bool(text, value):
    assert sm._str2bool(text) is value


def test_str2bool_rejects_other_text():
    with pytest.raises(argparse.ArgumentTypeError):
        sm._str2bool("maybe")


def test_misc_helpers():
    assert sm._dest("--lr-scheduler") == "lr_scheduler"
    assert sm._pretty_label("siteName") == "Model Name" and sm._pretty_label("unknown") == "unknown"
    assert sm._choice_values("lora_bias") == ["none", "all", "lora_only"]
    assert sm._parse_float_list("0.003, 0.001 1e-4") == [0.003, 0.001, 0.0001]
    assert sm._fmt_float_list([0.001, 2]) == "0.001, 2.0"
    assert sm._fmt_float_list(None) == "" and sm._fmt_float_list(0.5) == "0.5"


@pytest.mark.parametrize("train, val", [(0.9, 0.1), (0.7, 0.2), (1.0, 0.0), (None, 0.5)])
def test_validate_split_accepts(train, val):
    sm._validate_split({"train_split": train, "val_split": val})


@pytest.mark.parametrize("train, val, match", [(-0.1, 0.5, "non-negative"), (0.8, 0.3, "exceeds 1.0")])
def test_validate_split_rejects(train, val, match):
    with pytest.raises(ValueError, match=match):
        sm._validate_split({"train_split": train, "val_split": val})


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_load_and_write_keep_line_endings(tmp_path, eol):
    path = tmp_path / "c.json"
    path.write_bytes(json.dumps({"a": 1, "b": "Gauß"}, indent=2).replace("\n", eol).encode())
    cfg, found = sm._load(str(path))
    assert (cfg, found) == ({"a": 1, "b": "Gauß"}, eol)
    sm._write(str(path), dict(cfg, c=2), found)
    raw = path.read_bytes()
    assert (b"\r\n" in raw) == (eol == "\r\n")
    assert "Gauß" in raw.decode("utf-8")


# ----------------------------------------------------------------------------------------------------------------------
# Training-folder discovery
# ----------------------------------------------------------------------------------------------------------------------
def test_check_training_folder_valid(tmp_path):
    folder = make_dataset(tmp_path / "d", extra=("stray.jpg",))
    ok, missing, json_path, orphans, unannotated = sm.check_training_folder(folder)
    assert ok and missing == [] and orphans == []
    assert json_path == os.path.join(str(folder), "instances_default.json")
    assert unannotated == ["stray.jpg"]


def test_check_training_folder_missing_and_orphans(tmp_path):
    ok, missing, _, orphans, _ = sm.check_training_folder(
        make_dataset(tmp_path / "d", images=("a.jpg", "gone.jpg"), on_disk=("a.jpg",), orphan=True))
    assert not ok and missing == ["gone.jpg"] and orphans == ["annotation id=1"]


@pytest.mark.parametrize("content, message", [("{broken", "Cannot parse"),
                                              ('{"images": 3}', "'images' key missing"),
                                              ('{"images": [{"id": 1}]}', "Missing 'file_name'"),
                                              ('{"images": [5]}', "Unsupported image entry")])
def test_check_training_folder_bad_json(tmp_path, content, message):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "instances_default.json").write_text(content)
    ok, missing, *_ = sm.check_training_folder(tmp_path)
    assert not ok and message in missing[0]


def test_check_training_folder_not_a_dataset(tmp_path):
    assert sm.check_training_folder(tmp_path / "nope") == (False, [], None, [], [])
    (tmp_path / "a.jpg").write_bytes(b"x")
    assert sm.check_training_folder(tmp_path)[0] is False   # images but no annotation file


def test_check_training_folder_string_image_entries(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "instances_default.json").write_text('{"images": ["sub\\\\a.jpg"]}')
    assert sm.check_training_folder(tmp_path)[0] is True


def test_scan_training_folders(sites):
    valid, incomplete = sm.scan_training_folders(sites)
    assert valid == sorted([os.path.join("Pecos", "2023"), os.path.join("Pecos", "2024"), "Platte"])
    assert list(incomplete) == ["Broken"] and incomplete["Broken"][0] == ["gone.jpg"]


def test_scan_training_folders_root_itself_is_dot(tmp_path):
    make_dataset(tmp_path)
    assert sm.scan_training_folders(tmp_path)[0] == ["."]


def test_scan_training_folders_errors(tmp_path):
    with pytest.raises(NotADirectoryError):
        sm.scan_training_folders(tmp_path / "nope")
    (tmp_path / "anaconda3").mkdir()
    with pytest.raises(ValueError, match="system/Conda"):
        sm.scan_training_folders(tmp_path / "anaconda3")


def test_describe_incomplete(sites):
    _, incomplete = sm.scan_training_folders(sites)
    text = sm._describe_incomplete(incomplete)
    assert text.startswith("Folders with annotation issues:") and "Missing from disk (1):" in text
    many = {"x": ([f"m{i}.jpg" for i in range(12)], [], [f"u{i}.jpg" for i in range(7)], None)}
    text = sm._describe_incomplete(many)
    assert "... and 2 more." in text and "On-disk images with no JSON entry (7)" in text


# ----------------------------------------------------------------------------------------------------------------------
# Categories, consistency, labels
# ----------------------------------------------------------------------------------------------------------------------
def test_folder_details_and_load_categories(sites):
    assert sm.folder_details(sites, os.path.join("Pecos", "2023")) == (2, CATS)
    assert sm.folder_details(sites, "Empty") == (0, [])
    assert [c["id"] for c in sm.load_categories(sites, os.path.join("Pecos", "2023"))] == [1, 2, 3]
    assert sm.load_categories(sites, "Empty") is None
    (sites / "Empty" / "instances_default.json").write_text("{bad")
    assert sm.load_categories(sites, "Empty") is None and sm.folder_details(sites, "Empty") == (0, [])


def test_check_label_consistency(sites):
    names = [os.path.join("Pecos", "2023"), os.path.join("Pecos", "2024"), "Platte", "Empty"]
    state = sm.check_label_consistency(sites, names)
    assert state == {names[0]: "gold", names[1]: "yellow", "Platte": "red", "Empty": "unreadable"}
    assert sm.check_label_consistency(sites, []) == {}
    assert sm.check_label_consistency(sites, ["Empty", "Platte"]) == {"Empty": "unreadable",
                                                                       "Platte": "unreadable"}


def test_check_label_consistency_exact_match(sites):
    make_dataset(sites / "Copy")
    assert sm.check_label_consistency(sites, [os.path.join("Pecos", "2023"), "Copy"])["Copy"] == "ok"


def test_collect_training_labels(sites):
    names = [os.path.join("Pecos", "2023"), "Platte"]
    labels, coverage, conflicts = sm.collect_training_labels(sites, names)
    assert labels == ["1 - Herbaceous", "2 - Soil", "2 - Herbaceous", "3 - Infrastructure"]  # by id, then folder order
    assert coverage["2 - Herbaceous"] == {"Platte"}
    assert conflicts == ["'Herbaceous' is assigned conflicting IDs [1, 2]",
                         "ID 2 maps to multiple names ['Herbaceous', 'Soil']"]


@pytest.mark.parametrize("text, parsed", [("1 - water", ("1", "water")), ("12 - a - b", ("12", "a - b")),
                                          ("water", None), (" - water", None), (None, None)])
def test_parse_label(text, parsed):
    assert sm.parse_label(text) == parsed


def test_training_categories_round_trip():
    cfg = {}
    assert sm.get_training_categories(cfg) == ""
    sm.set_training_categories(cfg, "3 - Infrastructure")
    assert cfg["train_model"]["TRAINING_CATEGORIES"] == [{"label_id": "3", "label_name": "Infrastructure"}]
    assert sm.get_training_categories(cfg) == "3 - Infrastructure"
    sm.set_training_categories(cfg, "bad")
    assert cfg["train_model"]["TRAINING_CATEGORIES"] == []
    assert sm.get_training_categories({"train_model": {"TRAINING_CATEGORIES": ["1 - water"]}}) == "1 - water"


def test_build_path_section(sites):
    section = sm.build_path_section(sites, ["Platte", os.path.join("Pecos", "2023")], "Hermann")
    assert section[0]["siteName"] == "Hermann"
    assert section[0]["directoryPaths"]["folders"] == [os.path.join(str(sites), "Platte"),
                                                       os.path.join(str(sites), "Pecos", "2023")]
    assert section[0]["directoryPaths"]["annotations"][0] == os.path.join(str(sites), "Platte",
                                                                          "instances_default.json")


def test_default_config_path(user_root):
    assert sm._default_config_path() == os.path.join(str(user_root / "Settings"), "site_config.json")


# ----------------------------------------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------------------------------------
def test_cli_missing_config(tmp_path, capsys):
    assert run(tmp_path / "nope.json", "--lr", "0.1") == 1
    assert "site config not found" in capsys.readouterr().err


def test_cli_show(config, capsys):
    assert run(config, "--show") == 0
    out = capsys.readouterr().out
    assert "siteName" in out and '"Hermann"' in out and "learningRates" in out


def test_cli_no_parameters_changes_nothing(config, capsys):
    before = config.read_bytes()
    assert run(config) == 0
    assert "nothing changed" in capsys.readouterr().out and config.read_bytes() == before


def test_cli_partial_merge(config):
    assert run("--config", config, "--lr", "0.003", "--lr", "0.001", "--weight-decay", "0.01",
               "--early-stopping", "false", "--backbone", "b2", "--lora-target", "query",
               "--lora-target", "value", "--unlink") == 0
    cfg = json.loads(config.read_text())
    assert cfg["learningRates"] == [0.003, 0.001] and cfg["weight_decay"] == 0.01
    assert cfg["early_stopping"] is False and cfg["backbone_size"] == "b2"
    assert cfg["lora_target_modules"] == ["query", "value"] and cfg["split_linked"] is False
    assert cfg["other_tool"] == {"keep": True} and cfg["siteName"] == "Hermann"


def test_cli_bad_split_writes_nothing(config, capsys):
    before = config.read_bytes()
    assert run(config, "--train-split", "0.95") == 1
    assert "exceeds 1.0" in capsys.readouterr().err and config.read_bytes() == before


def test_cli_rejects_bad_choice(config):
    with pytest.raises(SystemExit):
        run(config, "--backbone", "b9")


def test_cli_select_all_and_label(config, sites, capsys):
    assert run(config, "--images-root", sites, "--select-all", "--label", "soil") == 0
    cfg = json.loads(config.read_text())
    assert cfg["segmentation_images_path"] == os.path.normpath(str(sites))
    assert cfg["selected_folders"] == sorted([os.path.join("Pecos", "2023"), os.path.join("Pecos", "2024"),
                                              "Platte"])
    assert cfg["available_folders"] == []
    assert sm.get_training_categories(cfg) == "2 - Soil"
    assert cfg["Path"][0]["siteName"] == "Hermann"
    assert "Folders with annotation issues" in capsys.readouterr().out


def test_cli_select_and_deselect_keep_lists_disjoint(config, sites):
    pecos23, pecos24 = os.path.join("Pecos", "2023"), os.path.join("Pecos", "2024")
    assert run(config, "--images-root", sites, "--select", "Platte", "--select", pecos23) == 0
    cfg = json.loads(config.read_text())
    assert cfg["selected_folders"] == ["Platte", pecos23]          # order kept: first is canonical
    assert cfg["available_folders"] == [pecos24]
    assert run(config, "--deselect", "Platte") == 0
    cfg = json.loads(config.read_text())
    assert cfg["selected_folders"] == [pecos23] and cfg["available_folders"] == sorted([pecos24, "Platte"])
    assert run(config, "--clear-selection") == 0
    cfg = json.loads(config.read_text())
    assert cfg["selected_folders"] == [] and len(cfg["available_folders"]) == 3


def test_cli_select_invalid_folder(config, sites, capsys):
    before = config.read_bytes()
    assert run(config, "--images-root", sites, "--select", "Broken") == 1
    assert "not a valid dataset folder" in capsys.readouterr().err and config.read_bytes() == before


def test_cli_select_without_rescan_checks_disk(config, sites):
    cfg = json.loads(config.read_text())
    cfg["segmentation_images_path"] = str(sites)
    config.write_text(json.dumps(cfg))
    assert run(config, "--select", "Platte") == 0
    assert json.loads(config.read_text())["selected_folders"] == ["Platte"]


def test_cli_unknown_label(config, sites, capsys):
    assert run(config, "--images-root", sites, "--select", "Platte", "--label", "Water") == 1
    assert "not a category" in capsys.readouterr().err


def test_cli_select_without_root(config, capsys):
    assert run(config, "--scan") == 1
    assert "No images root set" in capsys.readouterr().err


def test_cli_list_folders(config, sites, capsys):
    run(config, "--images-root", sites, "--select", "Platte")
    capsys.readouterr()
    assert run(config, "--list-folders") == 0
    out = capsys.readouterr().out
    assert "★ Platte" in out and "[Herbaceous]" in out and "Broken" in out


def test_cli_list_labels(config, sites, capsys):
    run(config, "--images-root", sites, "--select", os.path.join("Pecos", "2023"), "--select", "Platte",
        "--label", "Soil")
    capsys.readouterr()
    assert run(config, "--list-labels") == 0
    out = capsys.readouterr().out
    assert "* 2 - Soil" in out and "CANONICAL" in out and "CONFLICT" in out and "Conflicts:" in out


def test_cli_list_needs_root(config, capsys):
    assert run(config, "--list-folders") == 1
    assert run(config, "--list-labels") == 1


def test_add_config_subparser():
    parser = argparse.ArgumentParser()
    sm.add_config_subparser(parser.add_subparsers(dest="cmd"))
    args = parser.parse_args(["config", "--lr", "0.1", "--use-lora", "yes"])
    assert args.cmd == "config" and sm._collect_updates(args) == {"learningRates": [0.1], "use_lora": True}

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Save_Utils.py: GRIME AI's standard folders, recipe folder overrides and the settings file.

Every test runs against a temporary GRIME-AI folder (the user_root fixture), never the real one.
"""
import configparser
import os

import pytest

import GRIME_AI.Save_Utils as su
from GRIME_AI.Save_Utils import Save_Utils


@pytest.fixture
def no_recipe(monkeypatch):
    monkeypatch.setattr(Save_Utils, "_recipe_override", lambda self, key: None)


@pytest.fixture
def recipe_folders(monkeypatch, tmp_path):
    values = {"Composite_Slices_Folder": str(tmp_path / "site" / "composites"),
              "Videos_Folder": str(tmp_path / "site" / "Videos"),
              "GIFs_Folder": str(tmp_path / "site" / "GIFs")}
    monkeypatch.setattr(Save_Utils, "_recipe_override", lambda self, key: values.get(key))
    return values


# ----------------------------------------------------------------------------------------------------------------------
# Standard folders
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method, sub", [("get_user_root_folder", ""), ("get_settings_folder", "Settings"),
                                         ("get_models_folder", "Models"), ("get_artifacts_folder", "Artifacts"),
                                         ("get_phenocam_folder", "phenocam")])
def test_standard_folders_are_created(user_root, method, sub):
    path = getattr(Save_Utils(), method)()
    assert os.path.normpath(path) == os.path.normpath(os.path.join(user_root, sub))
    assert os.path.isdir(path)


def test_settings_folder_created_on_construction(user_root):
    Save_Utils()
    assert (user_root / "Settings").is_dir()


# ----------------------------------------------------------------------------------------------------------------------
# Output folders and the active recipe
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method, default", [("create_composite_slices_folder", "composite_slices"),
                                             ("create_video_folder", "videos"),
                                             ("create_gif_folder", "gifs")])
def test_output_folders_default_location(user_root, no_recipe, method, default, tmp_path):
    path = getattr(Save_Utils(), method)(str(tmp_path / "images"))
    assert path == os.path.join(str(user_root), default) and os.path.isdir(path)


@pytest.mark.parametrize("method, key", [("create_composite_slices_folder", "Composite_Slices_Folder"),
                                         ("create_video_folder", "Videos_Folder"),
                                         ("create_gif_folder", "GIFs_Folder")])
def test_output_folders_follow_active_recipe(user_root, recipe_folders, method, key, tmp_path):
    path = getattr(Save_Utils(), method)(str(tmp_path / "images"))
    assert path == recipe_folders[key] and os.path.isdir(path)


def test_recipe_folder_that_cannot_be_created_names_the_recipe(user_root, monkeypatch, tmp_path):
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    monkeypatch.setattr(Save_Utils, "_recipe_override", lambda self, key: str(blocker / "Videos"))
    with pytest.raises(OSError, match="the active recipe's Videos folder"):
        Save_Utils().create_video_folder("x")


def test_default_folder_that_cannot_be_created_names_the_default(user_root, no_recipe, monkeypatch):
    user_root.mkdir(parents=True, exist_ok=True)
    (user_root / "gifs").write_text("a file where the folder should be")
    with pytest.raises(OSError, match="the default GIFs folder"):
        Save_Utils().create_gif_folder("x")


def test_recipe_override_reads_app_config(user_root, monkeypatch):
    class FakeEditor:
        def getValue(self, key):
            return {"Videos_Folder": "  D:/site/Videos  ", "GIFs_Folder": "   "}.get(key)
    import GRIME_AI.JSON_Editor as je
    monkeypatch.setattr(je, "JsonEditor", FakeEditor)
    s = Save_Utils()
    assert s._recipe_override("Videos_Folder") == "D:/site/Videos"
    assert s._recipe_override("GIFs_Folder") is None
    assert s._recipe_override("Missing") is None


def test_recipe_override_failure_returns_none(user_root, monkeypatch):
    import GRIME_AI.JSON_Editor as je

    class Broken:
        def getValue(self, key):
            raise RuntimeError("bad config")
    monkeypatch.setattr(je, "JsonEditor", Broken)
    assert Save_Utils()._recipe_override("Videos_Folder") is None


def test_create_segmented_images_folder(user_root, tmp_path):
    path = Save_Utils().create_segmented_images_folder(str(tmp_path / "images"))
    assert path == os.path.join(str(tmp_path / "images"), "Segmented_Images") and os.path.isdir(path)


# ----------------------------------------------------------------------------------------------------------------------
# Settings file
# ----------------------------------------------------------------------------------------------------------------------
def test_save_settings_writes_cfg(user_root):
    Save_Utils().saveSettings()
    Save_Utils().saveSettings()  # rewriting does not fail on existing sections
    cfg = configparser.ConfigParser()
    cfg.read(user_root / "Settings" / su.APP_CFG_FILENAME)
    assert cfg.sections() == ["ROI", "FilePaths"]
    assert cfg["ROI"]["Sky"] == "TBD"


def test_read_config_file(user_root):
    settings = user_root / "Settings"
    settings.mkdir(parents=True)
    (settings / su.APP_CFG_FILENAME).write_text("[ROI]\nSky = TBD\n")
    assert Save_Utils().read_config_file()["ROI"]["Sky"] == "TBD"


def test_save_then_read_settings(user_root):
    Save_Utils().saveSettings()
    assert Save_Utils().read_config_file().sections() == ["ROI", "FilePaths"]

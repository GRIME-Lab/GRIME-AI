#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""recipe_manager/recipe_manager.py: recipes (study-site folder sets), re-rooting, the recipe store and the
models folder lookup. The Recipe Manager dialog is tested in test_recipe_manager_dialog.py.

Every test runs against a temporary GRIME-AI folder (the user_root fixture), never the real one.
"""
import json
import os

import pytest

import GRIME_AI.recipe_manager.recipe_manager as rm
from GRIME_AI.recipe_manager.recipe_manager import PATH_FIELDS, SUBFOLDER_DEFAULTS, Recipe, RecipeStore

ROOT = os.path.normpath("/sites/Missouri")


def p(*parts):
    return os.path.normpath(os.path.join(*parts))


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_os_path_and_dates():
    assert rm._os_path("") == "" and rm._os_path("   ") == ""
    assert rm._os_path("a/b\\c") == os.path.normpath("a/b\\c")
    assert rm._fmt_dt("") == "\u2014"
    assert rm._fmt_dt("2026-12-03T10:05:09") == "2026-12-03 10:05:09"
    assert rm._fmt_dt("not a date") == "not a date"
    assert len(rm._now_iso()) == 19


def test_button_styles_use_the_color():
    assert rm._rgb("#4682B4") == (70, 130, 180)
    assert "rgba(70, 130, 180, 0.12)" in rm._outline_button_style("#4682B4")
    assert "background-color: #4682B4; color: white" in rm._solid_button_style("#4682B4")


def test_field_tables_are_consistent():
    names = [a for a, _ in PATH_FIELDS]
    assert len(names) == len(set(names))
    assert set(SUBFOLDER_DEFAULTS) <= set(names)
    assert set(names) <= set(Recipe.__dataclass_fields__)


# ----------------------------------------------------------------------------------------------------------------------
# Recipe
# ----------------------------------------------------------------------------------------------------------------------
def test_derive_from_root_fills_every_subfolder():
    r = Recipe(name="Hermann", root=ROOT)
    r.derive_from_root()
    for attr, sub in SUBFOLDER_DEFAULTS.items():
        assert getattr(r, attr) == p(ROOT, sub), attr
    assert r.image_input == p(ROOT, "test")  # image input follows the test images folder


def test_derive_from_root_keeps_filled_fields_unless_overwriting():
    r = Recipe(name="Hermann", root=ROOT, videos="E:/my_videos", image_input="E:/in")
    r.derive_from_root()
    assert (r.videos, r.image_input) == ("E:/my_videos", "E:/in")
    r.derive_from_root(overwrite=True)
    assert (r.videos, r.image_input) == (p(ROOT, "Videos"), p(ROOT, "test"))


def test_derive_from_root_without_root_does_nothing():
    r = Recipe(name="x")
    r.derive_from_root()
    assert r == Recipe(name="x")


@pytest.mark.parametrize("path, old, new, expected", [
    ("/sites/Missouri/composites", "/sites/Missouri", "/data/Hermann", "/data/Hermann/composites"),
    ("/sites/Missouri", "/sites/Missouri", "/data/Hermann", "/data/Hermann"),
    ("/sites/Missouri2/composites", "/sites/Missouri", "/data/Hermann", "/sites/Missouri2/composites"),
    ("/other/composites", "/sites/Missouri", "/data/Hermann", "/other/composites"),
    ("/sites", "/sites/Missouri", "/data/Hermann", "/sites"),
    ("", "/sites/Missouri", "/data/Hermann", ""),
    ("/sites/Missouri/x", "", "/data/Hermann", "/sites/Missouri/x"),
    ("C:\\sites\\Missouri\\videos", "C:/sites/Missouri", "D:/new/", "D:/new/videos"),
])
def test_rebase_path(path, old, new, expected):
    out = Recipe.rebase_path(path, old, new)
    assert out == (os.path.normpath(expected) if out != path else expected)


def test_rebase_path_case_follows_os():
    out = Recipe.rebase_path("/Sites/MISSOURI/gifs", "/sites/missouri", "/new")
    assert out == (os.path.normpath("/new/gifs") if os.name == "nt" else "/Sites/MISSOURI/gifs")


def test_rebase_subfolders():
    r = Recipe(name="x", root=ROOT)
    r.derive_from_root()
    r.usgs = "E:/shared/usgs"
    assert r.rebase_subfolders(ROOT, "/data/Hermann") is True
    assert r.composites == p("/data/Hermann/composites")
    assert r.image_input == p("/data/Hermann/test")
    assert r.usgs == "E:/shared/usgs"
    assert r.rebase_subfolders("/nowhere", "/data") is False


def test_to_dict_from_dict_round_trip():
    r = Recipe(name="Hermann", root=ROOT, created="2026-01-01T00:00:00")
    r.derive_from_root()
    assert Recipe.from_dict(r.to_dict()) == r


def test_from_dict_old_videos_gifs_field_and_unknown_keys():
    r = Recipe.from_dict({"name": "old", "videos_gifs": "E:/vg", "gifs": "E:/gifs", "retired_key": 1})
    assert (r.videos, r.gifs) == ("E:/vg", "E:/gifs")
    assert r.phenocam == ""


# ----------------------------------------------------------------------------------------------------------------------
# RecipeStore
# ----------------------------------------------------------------------------------------------------------------------
def test_store_default_path_is_settings_folder(user_root):
    assert RecipeStore().path == os.path.join(str(user_root / "Settings"), "GRIME_AI_Recipes.json")


def test_store_save_and_load(tmp_path):
    path = tmp_path / "sub" / "recipes.json"
    store = RecipeStore(str(path))
    assert store.recipes == [] and store.active_name is None
    store.add(Recipe(name="Hermann", root=ROOT))
    store.add(Recipe(name="Platte"))
    store.active_name = "Platte"
    store.save()

    data = json.loads(path.read_text())
    assert data["active"] == "Platte" and [r["name"] for r in data["recipes"]] == ["Hermann", "Platte"]
    again = RecipeStore(str(path))
    assert again.names() == ["Hermann", "Platte"]
    assert again.get_active().name == "Platte"
    assert again.get("Hermann").root == ROOT and again.get("nope") is None


@pytest.mark.parametrize("content", ["{not json", '{"recipes": 5}'])
def test_store_corrupt_file_starts_empty(tmp_path, content):
    path = tmp_path / "recipes.json"
    path.write_text(content)
    store = RecipeStore(str(path))
    assert store.recipes == [] and store.active_name is None


def test_store_wrong_shape_file_starts_empty(tmp_path):
    path = tmp_path / "recipes.json"
    path.write_text('["a list"]')
    assert RecipeStore(str(path)).recipes == []


def test_store_remove_clears_active(tmp_path):
    store = RecipeStore(str(tmp_path / "r.json"))
    store.add(Recipe(name="A"))
    store.add(Recipe(name="B"))
    store.active_name = "A"
    store.remove("B")
    assert store.active_name == "A"
    store.remove("A")
    assert store.names() == [] and store.active_name is None and store.get_active() is None


def test_store_unique_name(tmp_path):
    store = RecipeStore(str(tmp_path / "r.json"))
    assert store.unique_name("Site") == "Site"
    for name in ("Site", "Site (2)"):
        store.add(Recipe(name=name))
    assert store.unique_name("Site") == "Site (3)"


# ----------------------------------------------------------------------------------------------------------------------
# get_models_root
# ----------------------------------------------------------------------------------------------------------------------
def save_store(user_root, recipes, active):
    store = RecipeStore()
    for r in recipes:
        store.add(r)
    store.active_name = active
    store.save()


def test_models_root_from_active_recipe(user_root):
    save_store(user_root, [Recipe(name="Hermann", models=" E:/sites/Hermann/models ")], "Hermann")
    assert rm.get_models_root() == os.path.normpath("E:/sites/Hermann/models")


@pytest.mark.parametrize("recipes, active", [([], None),
                                             ([Recipe(name="Hermann", models="E:/m")], None),
                                             ([Recipe(name="Hermann", models="  ")], "Hermann")])
def test_models_root_falls_back_to_default(user_root, recipes, active):
    save_store(user_root, recipes, active)
    path = rm.get_models_root()
    assert path == str(user_root / "Models") and os.path.isdir(path)

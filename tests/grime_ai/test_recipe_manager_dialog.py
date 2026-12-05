#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""recipe_manager/recipe_manager.py: the Recipe Manager dialog. New/Add, Duplicate, Delete (one or all), Set Active,
Use No Recipe, renaming, root changes that re-root sub-folders, Reset, Browse, Save and the close prompt.

Runs offscreen. Message boxes and folder pickers are replaced with set answers, and the recipes file is a
temporary one (user_root fixture), never the real one.
"""
import json
import os

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402
from PyQt5.QtCore import Qt  # noqa: E402

import GRIME_AI.recipe_manager.recipe_manager as rm  # noqa: E402
from GRIME_AI.recipe_manager.recipe_manager import PATH_FIELDS, Recipe, RecipeManagerDialog, RecipeStore  # noqa: E402

ROOT = os.path.normpath("/sites/Missouri")
NEW_ROOT = os.path.normpath("/sites/Platte")


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


class Answers:
    """Set answers for the dialog's message boxes; every prompt shown is recorded."""

    def __init__(self, monkeypatch):
        self.question = QtWidgets.QMessageBox.Yes
        self.shown = []
        box = rm.QMessageBox
        monkeypatch.setattr(box, "question", lambda *a, **k: self._ask(a))
        monkeypatch.setattr(box, "warning", lambda *a, **k: self.shown.append(("warning", a[1], a[2])))

    def _ask(self, args):
        self.shown.append(("question", args[1], args[2]))
        return self.question

    def titles(self):
        return [t for _, t, _ in self.shown]


@pytest.fixture
def answers(monkeypatch):
    return Answers(monkeypatch)


@pytest.fixture
def store(user_root):
    return RecipeStore(str(user_root / "Settings" / "recipes.json"))


def saved_store(store, *recipes, active=None):
    for r in recipes:
        store.add(r)
    store.active_name = active
    store.save()
    return RecipeStore(store.path)


@pytest.fixture
def dialog(qapp, store, answers):
    dialogs = []

    def make(s=None, **kw):
        dlg = RecipeManagerDialog(s or store, dark_mode=kw.pop("dark_mode", False), **kw)
        dialogs.append(dlg)
        return dlg

    yield make
    for dlg in dialogs:
        dlg._dirty = False
        dlg.close()
        dlg.deleteLater()


def recipe(name, root=ROOT):
    r = Recipe(name=name, root=root, created="2026-12-01T09:00:00", modified="2026-12-01T09:00:00")
    r.derive_from_root()
    return r


def list_texts(dlg):
    return [dlg.list.item(i).text() for i in range(dlg.list.count())]


def type_name(dlg, text):
    dlg.name_edit.setText(text)
    dlg.name_edit.textEdited.emit(text)


def new_recipe(dlg, name, root=ROOT):
    dlg._new()
    type_name(dlg, name)
    dlg.root_edit.setText(root)
    dlg._commit_root_change()
    dlg._add()


# ----------------------------------------------------------------------------------------------------------------------
# Opening, empty state and theme
# ----------------------------------------------------------------------------------------------------------------------
def test_first_time_user_sees_empty_page(dialog):
    dlg = dialog()
    assert dlg._stack.currentIndex() == 0 and "haven't created any recipes" in dlg._empty_label.text()
    assert dlg.active_label.text() == ""
    assert not dlg.btn_add.isEnabled() and not dlg.btn_del.isEnabled() and not dlg.btn_none.isEnabled()


def test_opens_on_active_recipe_with_star(dialog, store):
    s = saved_store(store, recipe("Missouri"), recipe("Platte", NEW_ROOT), active="Platte")
    dlg = dialog(s)
    assert list_texts(dlg) == ["Missouri", "\u2605 Platte"]
    assert dlg._current.name == "Platte" and dlg._stack.currentIndex() == 1
    assert dlg.active_label.text() == "Active: Platte"
    assert dlg.path_edits["usgs"].text() == os.path.join(NEW_ROOT, "usgs")
    assert dlg.created_label.text() == "2026-12-01 09:00:00"


def test_no_active_recipe_selects_first_and_says_so(dialog, store):
    s = saved_store(store, recipe("Missouri"), recipe("Platte"))
    dlg = dialog(s)
    assert dlg._current.name == "Missouri"
    assert dlg.active_label.text().startswith("No recipe active.")
    assert not dlg.btn_none.isEnabled()


def test_selecting_nothing_shows_guidance(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg.list.setCurrentRow(-1)
    assert dlg._current is None and dlg._stack.currentIndex() == 0
    assert "Select a recipe from the list" in dlg._empty_label.text()


@pytest.mark.parametrize("dark, index", [(False, 0), (True, 1)])
def test_theme_flag(dialog, dark, index):
    dlg = dialog(dark_mode=dark)
    assert dlg._is_dark() is dark
    color = rm.GROUP_TINTS["input"][index]
    boxes = [b for b in dlg.findChildren(QtWidgets.QGroupBox) if b.title() == "Input folders"]
    assert color in boxes[0].styleSheet()


def test_theme_detected_from_main_window(qapp, store, answers):
    parent = QtWidgets.QWidget()
    parent._is_dark_mode = True
    dlg = RecipeManagerDialog(store, parent=parent)
    assert dlg._is_dark() is True
    dlg.deleteLater()
    parent.deleteLater()
    assert RecipeManagerDialog(store)._is_dark() is False


def test_button_styles():
    assert "rgba(70, 130, 180, 0.12)" in rm._outline_button_style("#4682B4")
    assert "rgb(61, 114, 158)" in rm._solid_button_style("#4682B4")
    assert rm._rgb("#FF8000") == (255, 128, 0)


# ----------------------------------------------------------------------------------------------------------------------
# New / Add
# ----------------------------------------------------------------------------------------------------------------------
def test_first_recipe_added_becomes_active(dialog, store):
    dlg = dialog()
    got = []
    dlg.recipeActivated.connect(got.append)
    dlg._new()
    assert dlg._drafting and dlg.btn_add.isEnabled() and not dlg.btn_dup.isEnabled()
    type_name(dlg, "  Missouri  ")
    dlg.root_edit.setText(ROOT)
    dlg._commit_root_change()
    assert dlg.path_edits["composites"].text() == os.path.join(ROOT, "composites")
    assert dlg.path_edits["image_input"].text() == os.path.join(ROOT, "test")
    dlg._add()
    assert store.names() == ["Missouri"] and store.active_name == "Missouri"
    assert [r.name for r in got] == ["Missouri"]
    assert not dlg._drafting and dlg._dirty and dlg.windowTitle().endswith("*")
    r = store.get("Missouri")
    assert r.created == r.modified and len(r.created) == 19


def test_second_recipe_does_not_change_active(dialog, store):
    dlg = dialog()
    got = []
    new_recipe(dlg, "Missouri")
    dlg.recipeActivated.connect(got.append)
    new_recipe(dlg, "Platte", NEW_ROOT)
    assert store.names() == ["Missouri", "Platte"] and store.active_name == "Missouri" and got == []
    assert list_texts(dlg) == ["\u2605 Missouri", "Platte"] and dlg._current.name == "Platte"


@pytest.mark.parametrize("name, message", [("", "Give the recipe a name first."),
                                           ("Missouri", "already exists")])
def test_add_rejects_blank_or_duplicate_name(dialog, store, answers, name, message):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg._new()
    type_name(dlg, name)
    dlg._add()
    assert dlg._drafting and len(dlg.store.recipes) == 1
    assert message in answers.shown[-1][2]


def test_add_does_nothing_without_draft(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg._add()
    assert dlg.store.names() == ["Missouri"]


def test_draft_typing_does_not_touch_dates_or_list(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg._new()
    type_name(dlg, "Draft")
    assert dlg._current.name == "Draft" and dlg._current.modified == ""
    assert list_texts(dlg) == ["Missouri"]


def test_blank_draft_is_dropped_without_asking(dialog, store, answers):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg._new()
    dlg.list.setCurrentRow(0)
    assert answers.shown == [] and dlg._current.name == "Missouri" and not dlg._drafting


@pytest.mark.parametrize("attr", [attr for attr, _ in PATH_FIELDS])
def test_draft_with_any_folder_asks_before_discarding(dialog, store, answers, attr):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg._new()
    setattr(dlg._current, attr, os.path.normpath("/somewhere"))
    answers.question = QtWidgets.QMessageBox.No
    dlg.list.setCurrentRow(0)
    assert answers.titles() == ["Discard new recipe?"]
    assert dlg._drafting and dlg.list.currentRow() == -1


def test_discarding_draft_for_another_new(dialog, answers):
    dlg = dialog()
    dlg._new()
    type_name(dlg, "First")
    answers.question = QtWidgets.QMessageBox.No
    dlg._new()
    assert dlg._current.name == "First"
    answers.question = QtWidgets.QMessageBox.Yes
    dlg._new()
    assert dlg._current.name == "" and dlg._drafting


def test_draft_blocks_list_actions(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), active="Missouri"))
    dlg._new()
    dlg._duplicate()
    dlg._set_active()
    dlg._clear_active()
    dlg._delete()
    assert dlg.store.names() == ["Missouri"] and dlg.store.active_name == "Missouri"


# ----------------------------------------------------------------------------------------------------------------------
# Renaming and editing fields
# ----------------------------------------------------------------------------------------------------------------------
def test_rename_updates_list_and_modified(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte")))
    type_name(dlg, "Missouri River")
    assert dlg._current.name == "Missouri River" and list_texts(dlg)[0] == "Missouri River"
    assert dlg.list.item(0).data(Qt.UserRole) == "Missouri River"
    assert dlg._current.modified != "2026-12-01T09:00:00"


def test_rename_to_existing_name_is_ignored(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte")))
    type_name(dlg, "Platte")
    assert dlg._current.name == "Missouri" and dlg.store.names() == ["Missouri", "Platte"]


def test_renaming_active_recipe_keeps_it_active(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), active="Missouri"))
    for text in ("Missouri R", "Missouri Ri", "Missouri River"):
        type_name(dlg, text)
    assert dlg.store.active_name == "Missouri River" and list_texts(dlg) == ["\u2605 Missouri River"]
    assert dlg._save()
    reloaded = RecipeStore(store.path)
    assert reloaded.get_active().name == "Missouri River"


def test_field_edit_updates_recipe(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg.path_edits["neon"].setText("  D:\\NEON  ")
    assert dlg._current.neon == "D:\\NEON" and dlg._dirty


def test_image_input_follows_test_images(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    moved = os.path.join(ROOT, "holdout")
    dlg.path_edits["ml_test_images"].setText(moved)
    assert dlg._current.image_input == moved and dlg.path_edits["image_input"].text() == moved


def test_image_input_set_apart_stays(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    own = os.path.normpath("/photos")
    dlg.path_edits["image_input"].setText(own)
    dlg.path_edits["ml_test_images"].setText(os.path.join(ROOT, "holdout"))
    assert dlg._current.image_input == own


def test_image_input_does_not_follow_when_autofill_off(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg.autofill.setChecked(False)
    before = dlg._current.image_input
    dlg.path_edits["ml_test_images"].setText(os.path.join(ROOT, "holdout"))
    assert dlg._current.image_input == before


# ----------------------------------------------------------------------------------------------------------------------
# Root changes, Reset and Browse
# ----------------------------------------------------------------------------------------------------------------------
def test_new_root_rebases_subfolders(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    custom = os.path.join(ROOT, "deep", "gifs")
    dlg.path_edits["gifs"].setText(custom)
    elsewhere = os.path.normpath("/other/usgs")
    dlg.path_edits["usgs"].setText(elsewhere)
    dlg.root_edit.setText(NEW_ROOT + "/")
    assert dlg._current.root == NEW_ROOT + "/"
    dlg._commit_root_change()
    assert dlg.root_edit.text() == NEW_ROOT and dlg._current.root == NEW_ROOT
    assert dlg._current.composites == os.path.join(NEW_ROOT, "composites")
    assert dlg._current.gifs == os.path.join(NEW_ROOT, "deep", "gifs")
    assert dlg._current.usgs == elsewhere
    assert dlg.path_edits["gifs"].text() == dlg._current.gifs and dlg._prev_root == NEW_ROOT


def test_root_change_with_autofill_off_only_rebases(dialog, store):
    r = Recipe(name="Bare", root=ROOT, videos=os.path.join(ROOT, "Videos"))
    dlg = dialog(saved_store(store, r))
    dlg.autofill.setChecked(False)
    dlg.root_edit.setText(NEW_ROOT)
    dlg._commit_root_change()
    assert dlg._current.videos == os.path.join(NEW_ROOT, "Videos") and dlg._current.gifs == ""


def test_same_root_changes_nothing(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg._dirty = False
    dlg._commit_root_change()
    assert not dlg._dirty


def test_reset_restores_defaults(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    dlg.path_edits["models"].setText(os.path.normpath("/elsewhere"))
    dlg._reset_subfolders()
    assert dlg._current.models == os.path.join(ROOT, "models")
    assert dlg.path_edits["image_input"].text() == os.path.join(ROOT, "test")


def test_browse_root_and_field(dialog, store, monkeypatch):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    starts = []
    picks = iter(["/sites/Platte", "", "/data/phenocam"])

    def pick(_parent, _title, start):
        starts.append(start)
        return next(picks)

    monkeypatch.setattr(rm.QFileDialog, "getExistingDirectory", pick)
    dlg._browse_root()
    assert dlg._current.root == NEW_ROOT and dlg._current.neon == os.path.join(NEW_ROOT, "neon")
    dlg._browse_field("phenocam")
    assert dlg._current.phenocam == os.path.join(NEW_ROOT, "phenocam")
    dlg._browse_field("phenocam")
    assert dlg._current.phenocam == os.path.normpath("/data/phenocam")
    assert starts == [ROOT, os.path.join(NEW_ROOT, "phenocam"), os.path.join(NEW_ROOT, "phenocam")]


# ----------------------------------------------------------------------------------------------------------------------
# Duplicate, Set Active, Use No Recipe
# ----------------------------------------------------------------------------------------------------------------------
def test_duplicate(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Missouri copy")))
    dlg._duplicate()
    assert dlg.store.names() == ["Missouri", "Missouri copy", "Missouri copy (2)"]
    clone = dlg.store.get("Missouri copy (2)")
    assert clone.usgs == os.path.join(ROOT, "usgs") and clone.created != "2026-12-01T09:00:00"
    assert dlg._current is clone


def test_set_active_and_double_click(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte"), active="Missouri"))
    got = []
    dlg.recipeActivated.connect(got.append)
    dlg.list.setCurrentRow(1)
    dlg.list.itemDoubleClicked.emit(dlg.list.item(1))
    assert dlg.store.active_name == "Platte" and [r.name for r in got] == ["Platte"]
    assert list_texts(dlg) == ["Missouri", "\u2605 Platte"] and dlg.btn_none.isEnabled()


def test_set_active_needs_a_name(dialog, store, answers):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    type_name(dlg, "")
    dlg._set_active()
    assert dlg.store.active_name is None and answers.shown[-1][0] == "warning"


def test_use_no_recipe(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), active="Missouri"))
    got = []
    dlg.recipeDeactivated.connect(lambda: got.append(True))
    dlg._clear_active()
    assert dlg.store.active_name is None and got == [True] and dlg._current.name == "Missouri"
    assert not dlg.btn_none.isEnabled() and list_texts(dlg) == ["Missouri"]
    dlg._clear_active()
    assert got == [True]


# ----------------------------------------------------------------------------------------------------------------------
# Delete and Delete All
# ----------------------------------------------------------------------------------------------------------------------
def test_delete_inactive_recipe(dialog, store, answers):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte"), active="Missouri"))
    signals = []
    dlg.recipeActivated.connect(lambda r: signals.append(r.name))
    dlg.recipeDeactivated.connect(lambda: signals.append(None))
    dlg.list.setCurrentRow(1)
    dlg._delete()
    assert dlg.store.names() == ["Missouri"] and dlg.store.active_name == "Missouri" and signals == []
    assert answers.titles() == ["Delete Recipe"]


def test_delete_answer_no_keeps_recipe(dialog, store, answers):
    dlg = dialog(saved_store(store, recipe("Missouri")))
    answers.question = QtWidgets.QMessageBox.No
    dlg._delete()
    assert dlg.store.names() == ["Missouri"]


def test_delete_active_with_one_left_activates_it(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte"), active="Missouri"))
    got = []
    dlg.recipeActivated.connect(lambda r: got.append(r.name))
    dlg._delete()
    assert dlg.store.active_name == "Platte" and got == ["Platte"]


@pytest.mark.parametrize("pick, ok, active", [("Wood", True, "Wood"),
                                              ("(Use no recipe)", True, None),
                                              ("", False, "Platte")])
def test_delete_active_with_several_left_asks(dialog, store, monkeypatch, pick, ok, active):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte"), recipe("Wood"), active="Missouri"))
    offered = []

    def get_item(_parent, _title, _label, items, *_a):
        offered.extend(items)
        return pick, ok

    monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", get_item)
    signals = []
    dlg.recipeActivated.connect(lambda r: signals.append(r.name))
    dlg.recipeDeactivated.connect(lambda: signals.append(None))
    dlg._delete()
    assert offered == ["Platte", "Wood", "(Use no recipe)"]
    assert dlg.store.active_name == active and signals == [active]


def test_delete_last_active_recipe_deactivates(dialog, store):
    dlg = dialog(saved_store(store, recipe("Missouri"), active="Missouri"))
    got = []
    dlg.recipeDeactivated.connect(lambda: got.append(True))
    dlg._delete()
    assert dlg.store.recipes == [] and got == [True] and dlg._stack.currentIndex() == 0


def test_ctrl_alt_delete_removes_all(dialog, store, answers, monkeypatch):
    mods = Qt.ControlModifier | Qt.AltModifier
    monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers", staticmethod(lambda: mods))
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte"), active="Platte"))
    got = []
    dlg.recipeDeactivated.connect(lambda: got.append(True))
    answers.question = QtWidgets.QMessageBox.No
    dlg._delete()
    assert dlg.store.names() == ["Missouri", "Platte"]
    answers.question = QtWidgets.QMessageBox.Yes
    dlg._delete()
    assert dlg.store.recipes == [] and dlg.store.active_name is None and got == [True]
    assert answers.titles() == ["Delete All Recipes", "Delete All Recipes"]
    dlg._delete_all()
    assert len(answers.shown) == 2


# ----------------------------------------------------------------------------------------------------------------------
# Save and close
# ----------------------------------------------------------------------------------------------------------------------
def test_save_writes_file(dialog, store):
    dlg = dialog()
    new_recipe(dlg, "Missouri")
    assert dlg._save() and not dlg._dirty and not dlg.windowTitle().endswith("*")
    with open(store.path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["active"] == "Missouri" and data["recipes"][0]["models"] == os.path.join(ROOT, "models")


@pytest.mark.parametrize("names, message", [(["Missouri", ""], "needs a name"),
                                            (["Missouri", "Missouri"], "must be unique")])
def test_save_validates(dialog, store, answers, names, message):
    dlg = dialog()
    store.recipes = [Recipe(name=n) for n in names]
    assert dlg._save() is False and message in answers.shown[-1][2]
    assert not os.path.exists(store.path)


def test_close_without_changes_asks_nothing(dialog, answers):
    dlg = dialog()
    dlg.close()
    assert answers.shown == []


def test_close_and_save(dialog, store, answers, monkeypatch):
    dlg = dialog()
    new_recipe(dlg, "Missouri")
    monkeypatch.setattr(rm.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Save)
    assert dlg.close() and RecipeStore(store.path).names() == ["Missouri"]


def test_close_cancel_keeps_dialog_open(dialog, monkeypatch):
    dlg = dialog()
    new_recipe(dlg, "Missouri")
    monkeypatch.setattr(rm.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Cancel)
    assert dlg.close() is False and dlg._dirty


def test_close_save_with_invalid_recipes_stays_open(dialog, store, monkeypatch):
    dlg = dialog()
    store.recipes = [Recipe(name="")]
    dlg._mark_dirty()
    monkeypatch.setattr(rm.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Save)
    assert dlg.close() is False


def test_close_discard_restores_saved_active(dialog, store, monkeypatch):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte"), active="Missouri"))
    dlg.list.setCurrentRow(1)
    dlg._set_active()
    signals = []
    dlg.recipeActivated.connect(lambda r: signals.append(r.name))
    monkeypatch.setattr(rm.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Discard)
    assert dlg.close()
    assert dlg.store.active_name == "Missouri" and signals == ["Missouri"]


def test_close_discard_after_activating_from_none(dialog, store, monkeypatch):
    dlg = dialog(saved_store(store, recipe("Missouri"), recipe("Platte")))
    dlg._set_active()
    got = []
    dlg.recipeDeactivated.connect(lambda: got.append(True))
    monkeypatch.setattr(rm.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Discard)
    assert dlg.close() and dlg.store.active_name is None and got == [True]


# ----------------------------------------------------------------------------------------------------------------------
# Opening from GRIME AI or standalone
# ----------------------------------------------------------------------------------------------------------------------
def test_open_manager_inside_app(qapp, user_root, answers, monkeypatch):
    opened = []

    def fake_exec(self):
        opened.append(self)
        self.recipeActivated.emit(Recipe(name="Missouri"))
        return 0

    monkeypatch.setattr(RecipeManagerDialog, "exec_", fake_exec)
    got = []
    assert rm.open_manager(dark_mode=True, on_activated=got.append) == 0
    assert opened[0]._is_dark() and [r.name for r in got] == ["Missouri"]
    assert os.path.dirname(opened[0].store.path) == str(user_root / "Settings")


def test_main_parses_dark_flag(monkeypatch):
    seen = []
    monkeypatch.setattr(rm, "open_manager", lambda **kw: seen.append(kw) or 7)
    assert rm.main(["--dark"]) == 7 and rm.main([]) == 7
    assert seen == [{"dark_mode": True}, {"dark_mode": False}]

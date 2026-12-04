#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""COCO_Utils.py: COCO JSON validation and cleaning, label counts, mask extraction and the dataset analysis report.

Real annotations come from data/coco_sevmveblack_sample.json, two images cut from the sevmveblack PhenoCam
instances_default.json (Herbaceous, Soil, Infrastructure; no Shrub or Subshrub). Blank images of the
real size stand in for the photos.
"""
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import pytest
from pycocotools.coco import COCO

import GRIME_AI.COCO_Utils as cu
from GRIME_AI.COCO_Utils import COCO_Utils

SAMPLE = Path(__file__).parent / "data" / "coco_sevmveblack_sample.json"
IMG_A = "sevmveblack27redinc_2025_04_15_125113.jpg"
IMG_B = "sevmveblack30ambamb_2025_04_15_125213.jpg"


@pytest.fixture
def coco_folder(tmp_path):
    """Folder with the real sample JSON and a blank image of the real size for each entry."""
    data = json.loads(SAMPLE.read_text())
    for img in data["images"]:
        cv2.imwrite(str(tmp_path / img["file_name"]), np.full((img["height"], img["width"], 3), 90, np.uint8))
    shutil.copy(SAMPLE, tmp_path / "instances_default.json")
    return tmp_path


def loaded(folder):
    utils = COCO_Utils(str(folder))
    utils.load_coco()
    return utils


def square_coco(folder, squares, size=(20, 20)):
    """Write a COCO file with one image and one square polygon annotation per (x, y, side, category_id)."""
    h, w = size
    cv2.imwrite(str(folder / "img.jpg"), np.zeros((h, w, 3), np.uint8))
    anns = [{"id": i + 1, "image_id": 1, "category_id": cid, "iscrowd": 0, "area": s * s, "bbox": [x, y, s, s],
             "segmentation": [[x, y, x + s, y, x + s, y + s, x, y + s]]}
            for i, (x, y, s, cid) in enumerate(squares)]
    data = {"images": [{"id": 1, "file_name": "img.jpg", "width": w, "height": h}],
            "categories": [{"id": 1, "name": "water"}, {"id": 2, "name": "soil"}],
            "annotations": anns}
    (folder / "instances_default.json").write_text(json.dumps(data))


# ----------------------------------------------------------------------------------------------------------------------
# Finding and loading the JSON
# ----------------------------------------------------------------------------------------------------------------------
def test_load_coco_finds_single_json(coco_folder):
    utils = loaded(coco_folder)
    assert utils.json_filename == "instances_default.json"
    assert len(utils.data["images"]) == 2


@pytest.mark.parametrize("setup", ["none", "two"])
def test_find_json_file_exits_on_none_or_several(tmp_path, setup):
    if setup == "two":
        (tmp_path / "a.json").write_text("{}")
        (tmp_path / "b.json").write_text("{}")
    with pytest.raises(SystemExit):
        COCO_Utils(str(tmp_path)).find_json_file()


def test_find_json_file_exits_on_missing_folder(tmp_path):
    with pytest.raises(SystemExit):
        COCO_Utils(str(tmp_path / "nope")).find_json_file()


def test_load_json_exits_without_images_section(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"annotations": []}))
    with pytest.raises(SystemExit):
        COCO_Utils(str(tmp_path)).load_coco()


# ----------------------------------------------------------------------------------------------------------------------
# Checking and cleaning
# ----------------------------------------------------------------------------------------------------------------------
def test_check_images_splits_present_and_missing(coco_folder):
    (coco_folder / IMG_B).unlink()
    present, missing = loaded(coco_folder).check_images()
    assert [i["file_name"] for i in present] == [IMG_A]
    assert [i["file_name"] for i in missing] == [IMG_B]


def test_clean_data_drops_annotations_of_missing_images(coco_folder):
    utils = loaded(coco_folder)
    present = [i for i in utils.data["images"] if i["file_name"] == IMG_A]
    cleaned = utils.clean_data(present)
    assert {a["image_id"] for a in cleaned["annotations"]} == {present[0]["id"]}
    assert cleaned["categories"] == utils.data["categories"]


def test_process_all_present_changes_nothing(coco_folder):
    before = (coco_folder / "instances_default.json").read_bytes()
    COCO_Utils(str(coco_folder)).process()
    assert (coco_folder / "instances_default.json").read_bytes() == before
    assert not (coco_folder / "instances_default.json.ORIGINAL").exists()


def test_process_backs_up_and_cleans(coco_folder):
    (coco_folder / IMG_B).unlink()
    COCO_Utils(str(coco_folder)).process()
    assert (coco_folder / "instances_default.json.ORIGINAL").read_bytes() == SAMPLE.read_bytes()
    cleaned = json.loads((coco_folder / "instances_default.json").read_text())
    assert [i["file_name"] for i in cleaned["images"]] == [IMG_A]
    assert len(cleaned["annotations"]) == 15


# ----------------------------------------------------------------------------------------------------------------------
# Label counts
# ----------------------------------------------------------------------------------------------------------------------
def test_get_image_label_counts_real_sample(coco_folder):
    counts = loaded(coco_folder).get_image_label_counts()
    assert counts[IMG_A] == {"Herbaceous": 0, "Soil": 3, "Infrastructure": 12, "Shrub": 0, "Subshrub": 0}
    assert counts[IMG_B] == {"Herbaceous": 1, "Soil": 2, "Infrastructure": 9, "Shrub": 0, "Subshrub": 0}


def test_write_image_label_counts_to_xlsx(coco_folder):
    loaded(coco_folder).write_image_label_counts_to_xlsx("counts.xlsx")
    rows = list(openpyxl.load_workbook(coco_folder / "counts.xlsx").active.values)
    assert rows[0] == ("Image", "Herbaceous", "Infrastructure", "Shrub", "Soil", "Subshrub")
    assert rows[1] == (IMG_A, 0, 12, 0, 3, 0)
    assert rows[2] == (IMG_B, 1, 9, 0, 2, 0)


def test_write_image_label_counts_requires_loaded_data(tmp_path):
    with pytest.raises(RuntimeError):
        COCO_Utils(str(tmp_path)).write_image_label_counts_to_xlsx("counts.xlsx")


# ----------------------------------------------------------------------------------------------------------------------
# Analysis helpers
# ----------------------------------------------------------------------------------------------------------------------
def stats(name="a.jpg", h=100, w=100, area=500, pct=5.0, labels=1):
    return {"image_file": name, "height": h, "width": w, "mask_area": area, "coverage_pct": pct, "num_labels": labels}


def test_analyze_dataset_size():
    assert cu.analyze_dataset_size(50) == []
    assert "only 49 images" in cu.analyze_dataset_size(49)[0]
    assert cu.analyze_dataset_size(10, min_threshold=5) == []


def test_analyze_label_distribution():
    assert cu.analyze_label_distribution(Counter()) == ["No labels found in the dataset. Training will fail."]
    assert cu.analyze_label_distribution(Counter(water=20, soil=10)) == []
    issues = cu.analyze_label_distribution(Counter(water=200, soil=3))
    assert any("imbalanced" in i for i in issues)
    assert any("'soil' has only 3" in i for i in issues)


def test_analyze_coverage():
    issues = cu.analyze_coverage([stats(area=0, pct=0.0), stats(pct=0.5), stats(pct=50.0)])
    assert issues == ["1 images have empty masks. These may indicate missing annotations.",
                      "2 images have masks covering less than 1.0 percent of the image."]
    assert cu.analyze_coverage([stats(pct=3.0)], low_threshold=5.0)[0].startswith("1 images")


def test_analyze_annotation_density():
    assert cu.analyze_annotation_density([stats(labels=0), stats(labels=2)]) == ["1 images have fewer than 1 labels."]


def test_analyze_resolution_consistency():
    assert cu.analyze_resolution_consistency([]) == []
    rows = [stats("a.jpg"), stats("b.jpg"), stats("c.jpg"), stats("odd.jpg", h=400, w=400)]
    issues = cu.analyze_resolution_consistency(rows)
    assert len(issues) == 1 and "odd.jpg" in issues[0]


def test_analyze_mask_alignment(tmp_path):
    cv2.imwrite(str(tmp_path / "ok_mask.png"), np.zeros((100, 100), np.uint8))
    cv2.imwrite(str(tmp_path / "small_mask.png"), np.zeros((50, 50), np.uint8))
    issues = cu.analyze_mask_alignment(str(tmp_path), [stats("ok.jpg"), stats("small.jpg"), stats("gone.jpg")])
    assert len(issues) == 2
    assert "small.jpg has shape (50, 50)" in issues[0]
    assert issues[1] == "Mask file missing for image gone.jpg."


def test_analyze_file_integrity(tmp_path):
    cv2.imwrite(str(tmp_path / "ok.jpg"), np.zeros((10, 10, 3), np.uint8))
    (tmp_path / "bad.jpg").write_bytes(b"not an image")
    issues = cu.analyze_file_integrity(str(tmp_path), [stats("ok.jpg"), stats("bad.jpg")])
    assert issues == ["Image bad.jpg could not be read from disk."]


def test_report_analysis_writes_report(tmp_path):
    cu.report_analysis(str(tmp_path), Counter(water=3), [stats(area=0, pct=0.0)], str(tmp_path))
    text = (tmp_path / "training_data_analysis.txt").read_text()
    assert "Dataset Analysis Report" in text
    assert "only 1 images" in text
    assert "Mask file missing for image a.jpg." in text


def test_generate_colors_bgr_hues():
    colors = cu.generate_colors(3)
    assert len(set(colors)) == 3
    assert colors[0] == (0, 0, 255)  # hue 0 is red, stored as BGR


def test_create_overlay_and_panel(tmp_path):
    image = np.full((40, 60, 3), 100, np.uint8)
    mask = np.zeros_like(image)
    mask[:20] = (0, 0, 200)
    overlay = COCO_Utils(str(tmp_path)).create_overlay(image, mask, str(tmp_path), "x")
    assert (tmp_path / "x_overlay.png").exists()
    assert overlay[0, 0].tolist() == [100, 100, 200] and overlay[30, 0].tolist() == [100, 100, 100]

    cu.create_panel(image, overlay, mask, "Image: x\nLabels: water", str(tmp_path / "panel.png"),
                    label_colors={"water": (0, 0, 200)})
    assert cv2.imread(str(tmp_path / "panel.png")).shape == (80, 120, 3)


# ----------------------------------------------------------------------------------------------------------------------
# extract_masks (Qt progress wheel replaced by a stand-in)
# ----------------------------------------------------------------------------------------------------------------------
class FakeWheel:
    def __init__(self, **kwargs):
        self.values = []
        self.destroyed = self

    def connect(self, fn):
        pass

    def setValue(self, v):
        self.values.append(v)

    def close(self):
        pass


@pytest.fixture
def no_wheel(monkeypatch):
    monkeypatch.setattr(cu, "QProgressWheel", FakeWheel)


def test_extract_masks_real_sample(coco_folder, tmp_path, no_wheel):
    out = tmp_path / "out"
    COCO_Utils(str(coco_folder)).extract_masks(str(coco_folder), str(out))

    coco = COCO(str(SAMPLE))
    for img in coco.loadImgs(coco.getImgIds()):
        base = Path(img["file_name"]).stem
        expected = np.zeros((img["height"], img["width"]), np.uint8)
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=img["id"])):
            expected = np.maximum(expected, coco.annToMask(ann) * 255)
        assert np.array_equal(cv2.imread(str(out / f"{base}_mask.png"), cv2.IMREAD_GRAYSCALE), expected)
        for suffix in ("_color_mask.png", "_overlay.png", "_panel.png"):
            assert (out / f"{base}{suffix}").exists()

    labels = dict(np.loadtxt(out / "label_distribution.csv", delimiter=",", skiprows=1, dtype=str))
    assert labels == {"Infrastructure": "21", "Soil": "5", "Herbaceous": "1"}
    assert (out / "mask_labels.xlsx").exists()
    assert (out / "training_data_analysis.txt").exists()


def test_extract_masks_skips_unreadable_image(coco_folder, tmp_path, no_wheel):
    (coco_folder / IMG_B).write_bytes(b"broken")
    out = tmp_path / "out"
    COCO_Utils(str(coco_folder)).extract_masks(str(coco_folder), str(out))
    assert (out / f"{Path(IMG_A).stem}_mask.png").exists()
    assert not (out / f"{Path(IMG_B).stem}_mask.png").exists()


def test_extract_masks_coverage_of_one_square(tmp_path, no_wheel):
    square_coco(tmp_path, [(0, 0, 10, 1)])
    COCO_Utils(str(tmp_path)).extract_masks(str(tmp_path), str(tmp_path / "out"))
    row = (tmp_path / "out" / "mask_coverage_stats.csv").read_text().splitlines()[1].split(",")
    assert row[:5] == ["img.jpg", "20", "20", "100", "25.0"]


def test_extract_masks_coverage_counts_overlap_once(tmp_path, no_wheel):
    square_coco(tmp_path, [(0, 0, 10, 1), (0, 0, 10, 2)])  # two annotations on the same 10x10 square
    COCO_Utils(str(tmp_path)).extract_masks(str(tmp_path), str(tmp_path / "out"))
    row = (tmp_path / "out" / "mask_coverage_stats.csv").read_text().splitlines()[1].split(",")
    assert row[3:5] == ["100", "25.0"]

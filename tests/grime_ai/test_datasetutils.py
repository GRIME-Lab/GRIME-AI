#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""utils/datasetutils.py: COCO category lookup, mask decoding, dataset loading, annotation index, ground-truth masks
and train/validation splitting.

Real annotations come from data/coco_sevmveblack_sample.json (two sevmveblack PhenoCam images, polygon
segmentations). Exact-area checks use small hand-made squares.
"""
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO

from GRIME_AI.utils.datasetutils import DatasetUtils, _seg_to_mask, get_category_id

SAMPLE = Path(__file__).parent / "data" / "coco_sevmveblack_sample.json"
IMG_A = "sevmveblack27redinc_2025_04_15_125113.jpg"
IMG_B = "sevmveblack30ambamb_2025_04_15_125213.jpg"
SQUARE = [[2, 2, 8, 2, 8, 8, 2, 8]]  # polygon covering a 6 x 6 block


@pytest.fixture
def real_folder(tmp_path):
    """Folder with the real sample JSON and a blank image of the real size for each entry."""
    folder = tmp_path / "plots"
    folder.mkdir()
    data = json.loads(SAMPLE.read_text())
    for img in data["images"]:
        cv2.imwrite(str(folder / img["file_name"]), np.zeros((img["height"], img["width"], 3), np.uint8))
    shutil.copy(SAMPLE, folder / "instances_default.json")
    return folder


def real_index(folder):
    du = DatasetUtils()
    ds = du.load_images_and_annotations([str(folder)], [str(folder / "instances_default.json")], "Soil")
    return du, du.build_annotation_index(ds)


def union_mask(coco, image_id, category_id=None):
    img = coco.loadImgs(image_id)[0]
    out = np.zeros((img["height"], img["width"]), np.uint8)
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=image_id)):
        if category_id is None or ann["category_id"] == category_id:
            out |= coco.annToMask(ann)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# get_category_id and _seg_to_mask
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("label, cid", [("Soil", 2), ("  infrastructure ", 3), ("SUBSHRUB", 5)])
def test_get_category_id(label, cid):
    assert get_category_id(json.loads(SAMPLE.read_text()), label) == cid


def test_get_category_id_unknown_lists_available():
    with pytest.raises(ValueError, match="Available: \\['Herbaceous', 'Soil'"):
        get_category_id(json.loads(SAMPLE.read_text()), "Water")


def test_seg_to_mask_polygon():
    mask = _seg_to_mask(SQUARE, 10, 10)
    assert mask.dtype == np.uint8 and mask.sum() == 36 and set(np.unique(mask)) == {0, 1}


def test_seg_to_mask_uncompressed_and_compressed_rle():
    expected = np.zeros((10, 10), np.uint8)
    expected[2:8, 2:8] = 1
    compressed = coco_mask.encode(np.asfortranarray(expected))
    assert np.array_equal(_seg_to_mask(compressed, 10, 10), expected)
    col = expected.flatten(order="F")
    counts, run, prev = [], 0, 0
    for v in col:
        if v != prev:
            counts.append(run)
            run, prev = 0, v
        run += 1
    counts.append(run)
    assert np.array_equal(_seg_to_mask({"size": [10, 10], "counts": counts}, 10, 10), expected)


def test_rasterize_polygon_rle_keeps_holes():
    ring = np.ones((10, 10), np.uint8)
    ring[3:7, 3:7] = 0
    rle = coco_mask.encode(np.asfortranarray(ring))
    assert np.array_equal(DatasetUtils().rasterize_polygon(rle, (10, 10)), ring)


# ----------------------------------------------------------------------------------------------------------------------
# load_images_and_annotations / build_annotation_index
# ----------------------------------------------------------------------------------------------------------------------
def test_load_images_and_annotations_real_sample(real_folder):
    ds = DatasetUtils().load_images_and_annotations(
        [str(real_folder)], [str(real_folder / "instances_default.json")], "Soil")
    entry = ds[str(real_folder)]
    assert sorted(Path(p).name for p in entry["images"]) == [IMG_A, IMG_B]
    assert len(entry["annotations"]["annotations"]) == 27


def test_load_images_skips_unlisted_unannotated_and_non_jpeg(real_folder):
    data = json.loads(SAMPLE.read_text())
    data["images"].append({"id": 99, "file_name": "empty.jpg", "width": 4, "height": 4})
    (real_folder / "instances_default.json").write_text(json.dumps(data))
    for name in ("empty.jpg", "stray.jpg"):
        cv2.imwrite(str(real_folder / name), np.zeros((4, 4, 3), np.uint8))
    cv2.imwrite(str(real_folder / "photo.png"), np.zeros((4, 4, 3), np.uint8))
    (real_folder / IMG_B).unlink()
    ds = DatasetUtils().load_images_and_annotations(
        [str(real_folder)], [str(real_folder / "instances_default.json")], "Soil")
    assert [Path(p).name for p in ds[str(real_folder)]["images"]] == [IMG_A]


def test_load_images_unknown_label_raises(real_folder):
    with pytest.raises(ValueError):
        DatasetUtils().load_images_and_annotations(
            [str(real_folder)], [str(real_folder / "instances_default.json")], "Water")


def test_load_images_missing_folder_or_file_raises(tmp_path, real_folder):
    du = DatasetUtils()
    with pytest.raises(OSError, match="Cannot list folder"):
        du.load_images_and_annotations([str(tmp_path / "nope")], [str(SAMPLE)], "Soil")
    with pytest.raises(OSError, match="Cannot open annotation file"):
        du.load_images_and_annotations([str(real_folder)], [str(tmp_path / "nope.json")], "Soil")


def test_annotation_index_keeps_same_names_in_two_folders_apart(real_folder, tmp_path):
    second = tmp_path / "second"
    shutil.copytree(real_folder, second)
    data = json.loads(SAMPLE.read_text())
    for img in data["images"]:
        img["id"] += 100
    for ann in data["annotations"]:
        ann["image_id"] += 100
    (second / "instances_default.json").write_text(json.dumps(data))

    du = DatasetUtils()
    ds = du.load_images_and_annotations([str(real_folder), str(second)],
                                        [str(real_folder / "instances_default.json"),
                                         str(second / "instances_default.json")], "Soil")
    index = du.build_annotation_index(ds)
    assert len(index) == 4
    assert index[str(real_folder / IMG_A)]["image_info"]["id"] != index[str(second / IMG_A)]["image_info"]["id"]


# ----------------------------------------------------------------------------------------------------------------------
# Ground-truth masks
# ----------------------------------------------------------------------------------------------------------------------
def test_load_true_mask_binary_target(real_folder):
    du, index = real_index(real_folder)
    coco = COCO(str(SAMPLE))
    for name in (IMG_A, IMG_B):
        info = index[str(real_folder / name)]["image_info"]
        mask, found = du.load_true_mask(str(real_folder / name), index, mode="binary", target_id=2)
        assert found is True
        assert np.array_equal(mask, union_mask(coco, info["id"], category_id=2))


def test_load_true_mask_binary_target_absent(real_folder):
    du, index = real_index(real_folder)
    mask, found = du.load_true_mask(str(real_folder / IMG_A), index, mode="binary", target_id=1)  # no Herbaceous
    assert found is False and mask.sum() == 0


def test_load_true_mask_categorical(real_folder):
    du, index = real_index(real_folder)
    cat = du.load_true_mask(str(real_folder / IMG_B), index, mode="categorical")
    assert set(np.unique(cat)) <= {0, 1, 2, 3}
    assert {1, 2, 3} <= set(np.unique(cat))
    assert cat.shape == (960, 1296)


def test_load_true_mask_errors(real_folder):
    du, index = real_index(real_folder)
    with pytest.raises(ValueError, match="Unsupported mode"):
        du.load_true_mask(str(real_folder / IMG_A), index, mode="other")
    with pytest.raises(ValueError, match="not in annotation index"):
        du.load_true_mask(str(real_folder / "nope.jpg"), index)


def test_load_true_mask_no_annotations_returns_empty():
    index = {str(Path("x.jpg").resolve()): {"image_info": {"id": 1, "height": 5, "width": 6}, "annotations": []}}
    mask, found = DatasetUtils().load_true_mask(str(Path("x.jpg").resolve()), index)
    assert mask.shape == (5, 6) and mask.sum() == 0 and found is False


def test_load_all_true_masks_categories(real_folder):
    du, index = real_index(real_folder)
    masks = du.load_all_true_masks(str(real_folder / IMG_B), index)
    assert set(masks) == {1, 2, 3}
    assert all(m.shape == (960, 1296) for m in masks.values())


def test_load_all_true_masks_single_annotation_category(real_folder):
    du, index = real_index(real_folder)
    info = index[str(real_folder / IMG_B)]["image_info"]
    masks = du.load_all_true_masks(str(real_folder / IMG_B), index)
    assert np.array_equal(masks[1], union_mask(COCO(str(SAMPLE)), info["id"], category_id=1))  # one Herbaceous


def test_load_all_true_masks_unions_annotations_of_a_category(real_folder):
    du, index = real_index(real_folder)
    info = index[str(real_folder / IMG_B)]["image_info"]
    masks = du.load_all_true_masks(str(real_folder / IMG_B), index)
    assert np.array_equal(masks[3], union_mask(COCO(str(SAMPLE)), info["id"], category_id=3))


def test_get_annotations_for_image(real_folder):
    du, index = real_index(real_folder)
    assert len(du.get_annotations_for_image(str(real_folder / IMG_A), index)) == 15
    assert du.get_annotations_for_image(str(real_folder / "nope.jpg"), index) == []


def test_get_image_size(real_folder):
    assert DatasetUtils().get_image_size(str(real_folder / IMG_A)) == (960, 1296)
    with pytest.raises(FileNotFoundError):
        DatasetUtils().get_image_size(str(real_folder / "nope.jpg"))


# ----------------------------------------------------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------------------------------------------------
def dataset_of(names_by_folder):
    return {folder: {"images": [str(Path(folder) / n) for n in names]} for folder, names in names_by_folder.items()}


@pytest.mark.parametrize("train, val, sizes", [
    (0.9, 0.1, (9, 1)),
    (0.8, 0.2, (8, 2)),
    (0.5, 0.2, (5, 2)),   # unlinked: 3 held out
    (1.0, 0.0, (10, 0)),
])
def test_split_dataset_sizes(train, val, sizes):
    random.seed(0)
    t, v = DatasetUtils().split_dataset(dataset_of({"f": [f"{i}.jpg" for i in range(10)]}), train, val)
    assert (len(t), len(v)) == sizes
    assert not set(t) & set(v)


@pytest.mark.parametrize("train, val", [(-0.1, 0.5), (0.8, 0.3)])
def test_split_dataset_rejects_bad_fractions(train, val):
    with pytest.raises(ValueError):
        DatasetUtils().split_dataset(dataset_of({"f": ["a.jpg"]}), train, val)


def test_split_dataset_keeps_copies_together():
    names = [f"{i}.jpg" for i in range(10)]
    for seed in range(20):
        random.seed(seed)
        t, v = DatasetUtils().split_dataset(dataset_of({"annotator1": names, "annotator2": names}), 0.5, 0.5)
        assert {Path(p).name for p in t}.isdisjoint({Path(p).name for p in v})
        assert len(t) + len(v) == 20


def test_save_split_dataset(tmp_path):
    out = tmp_path / "sub" / "split.json"
    DatasetUtils().save_split_dataset(["a.jpg", {"path": "b.jpg"}], ["c.jpg"], str(out))
    assert json.loads(out.read_text()) == {"train": ["a.jpg", "b.jpg"], "val": ["c.jpg"]}

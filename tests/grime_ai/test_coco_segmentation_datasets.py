#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/coco_segmentation_datasets.py: path helpers, image loading, mask building and the PyTorch datasets.

Skipped when torch is not installed. Real annotations come from data/coco_sevmveblack_sample.json.
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from pycocotools import mask as mask_utils  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402

import GRIME_AI.ml_core.coco_segmentation_datasets as csd  # noqa: E402

SAMPLE = Path(__file__).parent / "data" / "coco_sevmveblack_sample.json"


@pytest.fixture
def real_folder(tmp_path):
    folder = tmp_path / "plots"
    folder.mkdir()
    data = json.loads(SAMPLE.read_text())
    for img in data["images"]:
        cv2.imwrite(str(folder / img["file_name"]), np.full((img["height"], img["width"], 3), (10, 20, 30), np.uint8))
    shutil.copy(SAMPLE, folder / "instances_default.json")
    return folder


def ten_image_coco(folder):
    """Ten 8x8 images, each with one square annotation of category 'water'."""
    images, anns = [], []
    for i in range(1, 11):
        cv2.imwrite(str(folder / f"{i}.jpg"), np.zeros((8, 8, 3), np.uint8))
        images.append({"id": i, "file_name": f"{i}.jpg", "width": 8, "height": 8})
        anns.append({"id": i, "image_id": i, "category_id": 1, "iscrowd": 0, "area": 16, "bbox": [0, 0, 4, 4],
                     "segmentation": [[0, 0, 4, 0, 4, 4, 0, 4]]})
    path = folder / "ann.json"
    path.write_text(json.dumps({"images": images, "annotations": anns, "categories": [{"id": 1, "name": "water"}]}))
    return path


# ----------------------------------------------------------------------------------------------------------------------
# Path helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_normalize_path():
    assert csd.normalize_path(["a.json", ["b.json"], [[["c.json"]]]]) == ["a.json", "b.json", "c.json"]
    with pytest.raises(ValueError):
        csd.normalize_path([[]])
    with pytest.raises(ValueError):
        csd.normalize_path([5])


def test_to_string_path():
    assert csd.to_string_path((["a.json", "b.json"],)) == "a.json"
    with pytest.raises(ValueError):
        csd.to_string_path(())
    with pytest.raises(ValueError):
        csd.to_string_path([None])


def test_to_path_list():
    assert csd.to_path_list("a.json") == ["a.json"]
    assert csd.to_path_list(["a", ("b", ["c"])]) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        csd.to_path_list(["a", 3])


# ----------------------------------------------------------------------------------------------------------------------
# load_image and build_mask
# ----------------------------------------------------------------------------------------------------------------------
def test_load_image_returns_rgb(real_folder):
    img = csd.load_image([str(real_folder)], {"file_name": "sevmveblack27redinc_2025_04_15_125113.jpg"})
    assert img.shape == (960, 1296, 3)
    assert img[0, 0].tolist() == pytest.approx([30, 20, 10], abs=2)  # written as BGR (10, 20, 30)


def test_load_image_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        csd.load_image(str(tmp_path), {"file_name": "nope.jpg"})


def test_build_mask_real_sample_equals_union():
    coco = COCO(str(SAMPLE))
    for img in coco.loadImgs(coco.getImgIds()):
        expected = np.zeros((img["height"], img["width"]), np.uint8)
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=img["id"], catIds=[3])):
            expected |= coco.annToMask(ann)
        assert np.array_equal(csd.build_mask(coco, img["id"], 3, img["height"], img["width"]), expected)


def test_build_mask_rle_forms(tmp_path):
    expected = np.zeros((10, 10), np.uint8)
    expected[2:8, 2:8] = 1
    compressed = mask_utils.encode(np.asfortranarray(expected))
    compressed["counts"] = compressed["counts"].decode()
    uncompressed = {"size": [10, 10], "counts": [22, 6, 4, 6, 4, 6, 4, 6, 4, 6, 4, 6, 22]}
    data = {"images": [{"id": 1, "file_name": "x.jpg", "width": 10, "height": 10}],
            "categories": [{"id": 1, "name": "water"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 1, "segmentation": compressed,
                             "area": 36, "bbox": [2, 2, 6, 6]},
                            {"id": 2, "image_id": 1, "category_id": 1, "iscrowd": 1, "segmentation": uncompressed,
                             "area": 36, "bbox": [2, 2, 6, 6]}]}
    (tmp_path / "a.json").write_text(json.dumps(data))
    assert np.array_equal(csd.build_mask(COCO(str(tmp_path / "a.json")), 1, 1, 10, 10), expected)


def test_maybe_augment_only_for_enabled_training():
    img, mask = torch.zeros(3, 4, 4), torch.zeros(4, 4)

    class Cfg:
        use_augmentation = False

    for split, cfg in (("train", None), ("train", Cfg()), ("val", Cfg())):
        out_img, out_mask = csd.maybe_augment(img, mask, split, cfg)
        assert out_img is img and out_mask is mask


# ----------------------------------------------------------------------------------------------------------------------
# CocoWaterDataset and MultiCocoTargetDataset
# ----------------------------------------------------------------------------------------------------------------------
def test_coco_water_dataset_item(real_folder):
    ds = csd.CocoWaterDataset(str(real_folder), str(real_folder / "instances_default.json"), "Infrastructure",
                              image_size=64, val_ratio=0.0)
    assert len(ds) == 2
    img_t, mask_t = ds[0]
    assert img_t.shape == (3, 64, 64) and img_t.dtype == torch.float32
    assert mask_t.shape == (64, 64) and mask_t.dtype == torch.long
    assert set(mask_t.unique().tolist()) == {0, 1}


def test_coco_water_dataset_unknown_category(real_folder):
    with pytest.raises(ValueError, match="not found"):
        csd.CocoWaterDataset(str(real_folder), str(real_folder / "instances_default.json"), "Water", 64)


def test_coco_water_dataset_split_is_disjoint_and_complete(tmp_path):
    ann = ten_image_coco(tmp_path)
    train = csd.CocoWaterDataset(str(tmp_path), str(ann), "water", 8, split="train", val_ratio=0.3)
    val = csd.CocoWaterDataset(str(tmp_path), str(ann), "water", 8, split="val", val_ratio=0.3)
    assert (len(train), len(val)) == (7, 3)
    assert set(train.img_ids).isdisjoint(val.img_ids)
    assert sorted(train.img_ids + val.img_ids) == list(range(1, 11))
    again = csd.CocoWaterDataset(str(tmp_path), str(ann), "water", 8, split="val", val_ratio=0.3)
    assert again.img_ids == val.img_ids  # fixed seed, same split every time


def test_multi_coco_dataset(tmp_path):
    ann = ten_image_coco(tmp_path)
    ds = csd.MultiCocoTargetDataset([str(tmp_path), str(tmp_path)], [str(ann), [str(ann)]], "water", 16,
                                    val_ratio=0.0)
    assert len(ds) == 20
    img_t, mask_t = ds[19]
    assert img_t.shape == (3, 16, 16) and mask_t.shape == (16, 16)


def test_multi_coco_dataset_errors(real_folder):
    ann = str(real_folder / "instances_default.json")
    with pytest.raises(AssertionError):
        csd.MultiCocoTargetDataset([str(real_folder)], [ann, ann], "Soil", 16)
    with pytest.raises(ValueError, match="not found"):
        csd.MultiCocoTargetDataset([str(real_folder)], [ann], "Water", 16)

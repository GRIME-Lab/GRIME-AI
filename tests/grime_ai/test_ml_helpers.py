#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/ml_helpers.py: the shared point-prompt protocol, category colors, mask-to-polygon conversion and
COCO output."""
import csv
import json
import os
import random

import numpy as np
import pytest

from GRIME_AI.ml_core import ml_helpers as mh

# Normalized centroids per category, in the checkpoint's stored form.
CENTROIDS = {
    1: [{"centroid_norm": (0.0, 0.0)}, {"centroid_norm": (1.0, 1.0)}],
    2: [{"centroid_norm": (0.5, 0.5)}],
    3: [(0.25, 0.75), (0.75, 0.25)],   # plain tuples are accepted too
}


# ----------------------------------------------------------------------------------------------------------------------
# Prompt protocol
# ----------------------------------------------------------------------------------------------------------------------
def test_centroids_to_pixels():
    assert mh._centroids_to_px(CENTROIDS[1] + CENTROIDS[3], 101, 51) == [[0, 0], [100, 50], [25, 38], [75, 12]]


def test_sample_pooled_prompts_all_when_under_caps():
    coords, labels = mh.sample_pooled_prompts(1, CENTROIDS, 101, 101, rng=random.Random(0))
    assert coords[:2] == [[0, 0], [100, 100]] and labels[:2] == [1, 1]
    assert sorted(map(tuple, coords[2:])) == [(25, 75), (50, 50), (75, 25)]  # 3 negatives, under the 2 x 3 cap
    assert labels[2:] == [0, 0, 0]


def test_sample_pooled_prompts_negatives_capped_by_balance():
    coords, labels = mh.sample_pooled_prompts(2, CENTROIDS, 101, 101, negative_balance=3, rng=random.Random(0))
    assert coords[0] == [50, 50] and labels == [1, 0, 0, 0]  # 4 negatives available, 1 x 3 kept


def test_sample_pooled_prompts_caps_positives_and_negatives():
    many = {1: [(i / 20, i / 20) for i in range(20)], 2: [(0.5, i / 50) for i in range(50)]}
    coords, labels = mh.sample_pooled_prompts(1, many, 100, 100, max_positives=8, negative_balance=3,
                                              rng=random.Random(0))
    assert labels.count(1) == 8 and labels.count(0) == 24
    assert len(coords) == 32


def test_sample_pooled_prompts_no_positives():
    assert mh.sample_pooled_prompts(9, CENTROIDS, 100, 100) == (None, None)


def test_sample_pooled_prompts_seeded_draw_repeats():
    many = {1: [(i / 20, 0.5) for i in range(20)], 2: CENTROIDS[2]}
    a = mh.sample_pooled_prompts(1, many, 100, 100, max_positives=4, rng=random.Random(5))
    b = mh.sample_pooled_prompts(1, many, 100, 100, max_positives=4, rng=random.Random(5))
    assert a == b


def test_sample_pooled_prompts_string_keys():
    keyed = {str(k): v for k, v in CENTROIDS.items()}
    coords, labels = mh.sample_pooled_prompts(2, keyed, 101, 101, rng=random.Random(0))
    assert coords[0] == [50, 50] and labels[0] == 1


def test_build_centroid_point_prompts_tensors():
    torch = pytest.importorskip("torch")
    coords, labels = mh.build_centroid_point_prompts(1, CENTROIDS, 101, 101, torch.device("cpu"))
    assert coords.dtype == torch.float32 and coords.shape == (5, 2)
    assert labels.dtype == torch.int64 and labels.tolist() == [1, 1, 0, 0, 0]
    again, _ = mh.build_centroid_point_prompts(1, CENTROIDS, 101, 101, torch.device("cpu"))
    assert torch.equal(coords, again)
    assert mh.build_centroid_point_prompts(9, CENTROIDS, 10, 10, "cpu") == (None, None)


# ----------------------------------------------------------------------------------------------------------------------
# Colors and COCO output
# ----------------------------------------------------------------------------------------------------------------------
def test_get_color_for_category():
    assert mh.get_color_for_category(1).tolist() == [0.0, 1.0, 0.0, 0.6]
    assert mh.get_color_for_category(99).tolist() == [0.5, 0.5, 0.5, 0.6]
    assert len(mh.COLOR_MAP) == 32


def test_init_coco_structure():
    coco = mh.init_coco_structure([{"id": 1, "name": "Water"}])
    assert coco["categories"] == [{"id": 1, "name": "Water"}]
    assert coco["images"] == [] and coco["annotations"] == []
    assert mh.init_coco_structure(None)["categories"] == [{"id": 2, "name": "Vegetation"}]


def test_mask_to_polygon_square_and_hole():
    mask = np.zeros((40, 40), np.uint8)
    mask[5:35, 5:35] = 1
    mask[15:25, 15:25] = 0      # hole
    polys = mh.mask_to_polygon(mask)
    assert len(polys) == 2
    assert all(len(p) % 2 == 0 and len(p) >= 6 for p in polys)


def test_mask_to_polygon_drops_small_and_empty():
    mask = np.zeros((20, 20), np.uint8)
    mask[2:5, 2:5] = 1          # 4 px contour area: below the default 50
    assert mh.mask_to_polygon(mask) == []
    assert mh.mask_to_polygon(mask, min_contour_area=1) != []
    assert mh.mask_to_polygon(np.zeros((5, 5))) == []


def test_add_coco_entries_and_save(tmp_path):
    coco = mh.init_coco_structure(None)
    mask = np.zeros((30, 40), np.uint8)
    mask[10:20, 5:25] = 1
    mh.add_coco_entries(coco, str(tmp_path / "img_2025_04_15_125153.jpg"), mask, np.zeros((30, 40, 3)), 7, 11)
    mh.add_coco_entries(coco, "empty.jpg", np.zeros((30, 40), np.uint8), np.zeros((30, 40, 3)), 8, 12)
    assert [i["file_name"] for i in coco["images"]] == ["img_2025_04_15_125153.jpg", "empty.jpg"]
    assert coco["images"][0]["height"] == 30 and coco["images"][0]["width"] == 40
    ann, = coco["annotations"]
    assert (ann["id"], ann["image_id"], ann["area"], ann["bbox"]) == (11, 7, 200, [5, 10, 19, 9])

    mh.save_coco_json(coco, tmp_path)
    assert json.loads((tmp_path / "predictions.json").read_text())["annotations"][0]["id"] == 11


def test_skipped_images_are_listed(tmp_path):
    out = tmp_path / "pred"
    path = mh.record_skipped_images(str(out), [("b.jpg", "could not be read"), ("c.png", "corrupt")])
    assert path == os.path.join(str(out), mh.SKIPPED_IMAGES_FILE)
    with open(path, newline="", encoding="utf-8") as f:
        assert list(csv.reader(f)) == [["image", "reason"], ["b.jpg", "could not be read"], ["c.png", "corrupt"]]
    assert mh.record_skipped_images(str(out), []) is None and not os.path.exists(path)   # old list removed
    assert mh.record_skipped_images(str(tmp_path / "none"), []) is None


def test_skipped_list_that_cannot_be_written(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert mh.record_skipped_images(str(blocker / "pred"), [("a.jpg", "bad")]) is None
    assert "Could not write the list of skipped images" in capsys.readouterr().out

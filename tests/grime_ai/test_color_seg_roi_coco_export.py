#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Color segmentation ROIs to COCO 1.0 and back: categories, polygons, boxes, areas, one copy of every ROI per
image, and reading ROIs from ROI_Masks and other COCO files."""
import json
import re
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt5.QtCore import QPoint, QRect

from GRIME_AI.dialogs.color_segmentation.color_seg_roi_coco_export import (_as_path, _bbox_and_area,
                                                                           _roi_polygon_points, export_roi_masks,
                                                                           load_roi_masks)
from GRIME_AI.dialogs.color_segmentation.color_seg_roi_data import ROIShape, roiData


def rect_roi(name, x, y, w, h):
    r = roiData()
    r.setROIName(name)
    r.setImageROI(QRect(x, y, w, h))
    return r


def poly_roi(name, pts, shape=ROIShape.POLYGON):
    r = roiData()
    r.setROIName(name)
    r.setROIShape(shape)
    r.setImagePolygon([QPoint(x, y) for x, y in pts])
    r.setImageROI(QRect(0, 0, 1, 1))
    return r


def images(folder, n=2, h=30, w=40):
    paths = []
    for i in range(n):
        p = folder / f"img_{i}.jpg"
        cv2.imwrite(str(p), np.zeros((h, w, 3), np.uint8))
        paths.append(str(p))
    return paths


# ----------------------------------------------------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_rectangle_becomes_four_corners():
    assert _roi_polygon_points(rect_roi("A", 2, 3, 10, 5)) == [2, 3, 12, 3, 12, 8, 2, 8]


def test_polygon_and_freeform_use_their_vertices():
    assert _roi_polygon_points(poly_roi("P", [(0, 0), (4, 0), (0, 3)])) == [0, 0, 4, 0, 0, 3]
    assert _roi_polygon_points(poly_roi("F", [(1, 1), (5, 1), (5, 5), (1, 5)], ROIShape.FREEFORM))[:2] == [1, 1]


def test_polygon_without_points_falls_back_to_the_rectangle():
    r = poly_roi("P", [(0, 0), (1, 1)])
    r.setImageROI(QRect(1, 1, 2, 2))
    assert _roi_polygon_points(r) == [1, 1, 3, 1, 3, 3, 1, 3]


def test_bbox_and_area():
    assert _bbox_and_area([2, 3, 12, 3, 12, 8, 2, 8]) == ([2, 3, 10, 5], 50.0)
    assert _bbox_and_area([0, 0, 4, 0, 0, 3]) == ([0, 0, 4, 3], 6.0)          # triangle, not its box
    assert _bbox_and_area([0, 0, 0, 3, 4, 0])[1] == 6.0                       # either winding


def test_as_path():
    assert _as_path("a/b.jpg") == "a/b.jpg"
    assert _as_path(SimpleNamespace(fullPathAndFilename="x.jpg")) == "x.jpg"
    assert _as_path(SimpleNamespace(fullPathAndFilename="", filename="y.jpg")) == "y.jpg"


# ----------------------------------------------------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------------------------------------------------
def test_export_replicates_every_roi_on_every_image(tmp_path):
    rois = [rect_roi("Water", 0, 0, 10, 10), poly_roi("Bank", [(0, 0), (4, 0), (0, 3)]),
            rect_roi("Water", 20, 0, 5, 5)]
    paths = images(tmp_path)
    paths.append(str(tmp_path / "missing.jpg"))
    out = export_roi_masks(rois, paths, str(tmp_path / "out"), filename="r.json")
    coco = json.loads(open(out).read())
    assert coco["categories"] == [{"id": 1, "name": "Water", "supercategory": ""},
                                  {"id": 2, "name": "Bank", "supercategory": ""}]
    assert [(im["id"], im["file_name"], im["width"], im["height"]) for im in coco["images"]] == \
        [(1, "img_0.jpg", 40, 30), (2, "img_1.jpg", 40, 30), (3, "missing.jpg", 0, 0)]
    anns = coco["annotations"]
    assert len(anns) == 9 and [a["id"] for a in anns] == list(range(1, 10))
    first = anns[:3]
    assert [a["category_id"] for a in first] == [1, 2, 1]
    assert [a["attributes"]["shape"] for a in first] == ["rectangle", "polygon", "rectangle"]
    assert first[1]["area"] == 6.0 and first[1]["bbox"] == [0, 0, 4, 3]
    assert {a["image_id"] for a in anns} == {1, 2, 3}


def test_export_default_filename(tmp_path):
    out = export_roi_masks([rect_roi("A", 0, 0, 2, 2)], images(tmp_path, 1), str(tmp_path))
    assert re.fullmatch(r"ROI_Masks_\d{8}_\d{6}\.json", out.replace("\\", "/").split("/")[-1])


def test_unnamed_roi_is_called_roi(tmp_path):
    out = export_roi_masks([rect_roi("", 0, 0, 2, 2)], ["a.jpg"], str(tmp_path), filename="r.json")
    assert json.loads(open(out).read())["categories"][0]["name"] == "roi"


@pytest.mark.parametrize("rois, imgs, message", [([], ["a.jpg"], "No ROIs"), (["x"], [], "No images")])
def test_export_errors(tmp_path, rois, imgs, message):
    with pytest.raises(ValueError, match=message):
        export_roi_masks(rois, imgs, str(tmp_path))


# ----------------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------------
def test_round_trip(tmp_path):
    rois = [rect_roi("Water", 2, 3, 10, 5), poly_roi("Bank", [(0, 0), (4, 0), (0, 3)], ROIShape.FREEFORM)]
    out = export_roi_masks(rois, images(tmp_path), str(tmp_path), filename="r.json")
    back = load_roi_masks(out, image_filename="img_1.jpg")
    assert (back["file_name"], back["width"], back["height"], back["skipped"]) == ("img_1.jpg", 40, 30, 0)
    assert back["rois"] == [
        {"name": "Water", "shape": "rectangle", "polygon": [(2, 3), (12, 3), (12, 8), (2, 8)], "bbox": (2, 3, 10, 5)},
        {"name": "Bank", "shape": "freeform", "polygon": [(0, 0), (4, 0), (0, 3)], "bbox": (0, 0, 4, 3)}]


def write_coco(path, anns, images=None, cats=None):
    coco = {"images": images if images is not None else [{"id": 7, "file_name": "a.jpg", "width": 9, "height": 8}],
            "categories": cats if cats is not None else [{"id": 1, "name": "Snow"}], "annotations": anns}
    path.write_text(json.dumps(coco))
    return str(path)


def test_other_coco_files(tmp_path):
    anns = [
        {"image_id": 7, "category_id": 1, "segmentation": [[0, 0, 2, 0, 2, 2, 0, 2], [0, 0, 9, 0, 9, 9, 0, 9, 4, 4]]},
        {"image_id": 7, "category_id": 1, "segmentation": [1.4, 1.6, 5, 1, 3, 4]},
        {"image_id": 7, "category_id": 2, "segmentation": [], "bbox": [1, 1, 3, 2]},
        {"image_id": 7, "category_id": 1, "segmentation": {"counts": "abc", "size": [8, 9]}},
        {"image_id": 99, "category_id": 1, "segmentation": [[0, 0, 1, 0, 1, 1]]},
    ]
    back = load_roi_masks(write_coco(tmp_path / "c.json", anns), image_filename="not_there.jpg")
    assert back["skipped"] == 1 and len(back["rois"]) == 3
    assert len(back["rois"][0]["polygon"]) == 5 and back["rois"][0]["shape"] == "polygon"   # longest polygon kept
    assert back["rois"][1]["polygon"] == [(1, 2), (5, 1), (3, 4)]
    assert back["rois"][2] == {"name": "roi", "shape": "rectangle", "polygon": [(1, 1), (4, 1), (4, 3), (1, 3)],
                               "bbox": (1, 1, 3, 2)}


def test_load_errors(tmp_path):
    with pytest.raises(ValueError, match="no images"):
        load_roi_masks(write_coco(tmp_path / "a.json", [], images=[]))
    with pytest.raises(ValueError, match="No polygon or box ROIs"):
        load_roi_masks(write_coco(tmp_path / "b.json", [{"image_id": 7, "segmentation": {"counts": "x"}}]))

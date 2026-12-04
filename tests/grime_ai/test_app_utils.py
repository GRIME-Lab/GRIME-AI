#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""App_Utils.py: image helpers, file lists, GRIME AI folder setup, URL checks and date ranges.

Every test runs against a temporary GRIME-AI folder (the user_root fixture), never the real one, and no
test uses the network.
"""
import json
import os

import numpy as np
import pytest
import requests

import GRIME_AI.App_Utils as au
from GRIME_AI.App_Utils import App_Utils


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def image_folder(tmp_path):
    folder = tmp_path / "images"
    (folder / "sub").mkdir(parents=True)
    for name in ("b.jpg", "a.JPG", "c.png", "notes.txt", "sub/d.jpg"):
        (folder / name).write_bytes(b"x")
    return folder


# ----------------------------------------------------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("width, height, shape", [(50, None, (25, 50, 3)), (None, 50, (50, 100, 3)),
                                                  (None, None, (50, 100, 3))])
def test_resize_with_aspect_ratio(width, height, shape):
    out = App_Utils().ResizeWithAspectRatio(np.zeros((50, 100, 3), np.uint8), width=width, height=height)
    assert out.shape == shape


def test_convert_qimage_to_mat_shape(qapp):
    from PyQt5.QtGui import QImage
    assert App_Utils().convertQImageToMat(QImage(4, 3, QImage.Format_RGB32)).shape == (3, 4, 3)


def test_convert_qimage_to_mat(qapp):
    from PyQt5.QtGui import QColor, QImage
    q = QImage(4, 3, QImage.Format_RGB32)
    q.fill(QColor(10, 20, 30))
    mat = App_Utils().convertQImageToMat(q)
    assert mat.shape == (3, 4, 3)
    assert mat[0, 0].tolist() == [10, 20, 30]


@pytest.mark.parametrize("image", [np.zeros((8, 10), np.uint8), np.zeros((8, 10, 3), np.uint8),
                                   np.zeros((8, 10, 4), np.uint8), np.zeros((8, 10), np.float32),
                                   np.zeros((8, 10), np.uint16)])
def test_show_image_window_reuses_window_by_title(qapp, image):
    utils = App_Utils()
    first = utils.show_image_window("Mask", image)
    second = utils.show_image_window("Mask", image)
    assert first is second
    assert (first.pixmap().width(), first.pixmap().height()) == (10, 8)
    first.close()


def test_separate_and_sum_channels():
    img = np.zeros((2, 2, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 1, 2, 3
    r, g, b = App_Utils().separateChannels(img)
    assert r.dtype == float and r.tolist() == [1.0] * 4
    assert App_Utils().sumChannels(r, g, b) == (4.0, 8.0, 12.0)


def test_get_max_num_color_clusters():
    class Roi:
        def __init__(self, n):
            self.n = n

        def getNumColorClusters(self):
            return self.n
    assert App_Utils().getMaxNumColorClusters([Roi(2), Roi(5), Roi(3)]) == 5
    assert App_Utils().getMaxNumColorClusters([]) == 0


def test_draw_grid_vertical_lines():
    img = np.zeros((100, 250, 3), np.uint8)
    App_Utils().drawGridOnImage(img)
    for x in (0, 100, 200):
        assert (img[:, x, 0] == 255).all()


@pytest.mark.parametrize("shape", [(250, 300, 3), (300, 250, 3)])   # wider than tall, taller than wide
def test_draw_grid_horizontal_lines_span_width(shape):
    img = np.zeros(shape, np.uint8)
    App_Utils().drawGridOnImage(img)
    for y in (0, 100, 200):
        assert (img[y, :, 0] == 255).all()


# ----------------------------------------------------------------------------------------------------------------------
# File counts and lists
# ----------------------------------------------------------------------------------------------------------------------
def test_get_image_count(image_folder):
    assert App_Utils().get_image_count(str(image_folder), [".jpg", ".png"]) == 3
    assert App_Utils().get_image_count_walk(str(image_folder), [".jpg"]) == 3


def test_get_file_list(user_root, image_folder):
    count, files = App_Utils().getFileList(str(image_folder), [".jpg"])
    assert count == 2 and [os.path.basename(f) for f in files] == ["a.JPG", "b.jpg"]
    count, files = App_Utils().getFileList(str(image_folder), [".jpg"], bFetchRecursive=True)
    assert count == 3
    assert (user_root / "sorted_list.txt").read_text().split() == ["a.JPG", "b.jpg", "d.jpg"]


def test_get_file_list_default_extension(user_root, image_folder):
    (image_folder / "README").write_bytes(b"x")
    count, files = App_Utils().getFileList(str(image_folder))
    assert sorted(os.path.basename(f) for f in files) == ["a.JPG", "b.jpg"]


@pytest.mark.parametrize("ext", ["jpg", ".jpg", "JPG"])
def test_get_file_list_single_extension_as_text(user_root, image_folder, ext):
    (image_folder / "README").write_bytes(b"x")
    count, files = App_Utils().getFileList(str(image_folder), ext)
    assert sorted(os.path.basename(f) for f in files) == ["a.JPG", "b.jpg"]


# ----------------------------------------------------------------------------------------------------------------------
# Folders and settings
# ----------------------------------------------------------------------------------------------------------------------
def test_fetch_downloads_folder_path(user_root):
    path = App_Utils().fetchDownloadsFolderPath()
    assert path == os.path.join(str(user_root), "Downloads") and os.path.isdir(path)


def test_create_grime_folders(user_root):
    App_Utils().create_GRIME_folders()
    for sub in ("Settings", "Scratchpad", "Models", "Artifacts", "plugins", "Downloads/USGS/Images",
                "Downloads/NEON/MetaData", "Downloads/KOLA/EXIF"):
        assert (user_root / sub).is_dir(), sub
    config = json.loads((user_root / "Settings" / au.APP_CONFIG_FILENAME).read_text())
    assert os.path.normpath(config["USGS_Image_Folder"]) == os.path.normpath(user_root / "Downloads/USGS/Images")
    assert os.path.normpath(config["USGS_Root_Folder"]) == os.path.normpath(user_root / "Downloads/USGS")
    assert os.path.normpath(config["Scratchpad_folder"]) == os.path.normpath(user_root / "Scratchpad")
    assert {k for k in config if k.endswith("_Image_Folder")} == {
        f"{s}_Image_Folder" for s in ("NEON", "USGS", "PBT", "OTHER", "KOLA")}


def test_create_grime_folders_keeps_existing_settings(user_root):
    App_Utils().create_GRIME_folders()
    config_path = user_root / "Settings" / au.APP_CONFIG_FILENAME
    config = json.loads(config_path.read_text())
    config["USGS_Image_Folder"] = "E:/my/usgs"
    config_path.write_text(json.dumps(config))
    App_Utils().create_GRIME_folders()
    assert json.loads(config_path.read_text())["USGS_Image_Folder"] == "E:/my/usgs"


# ----------------------------------------------------------------------------------------------------------------------
# URL check and dates
# ----------------------------------------------------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status):
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(response=self)


@pytest.mark.parametrize("outcomes, code, calls", [
    ([200], 0, 1),
    ([404, 404, 404], -1, 3),
    ([404, 200], 0, 2),
    ([requests.exceptions.ConnectionError("down")] * 3, -1, 3),
])
def test_check_url_validity(monkeypatch, outcomes, code, calls):
    seen = []

    def fake_get(self, url, timeout=None):
        seen.append(url)
        outcome = outcomes[len(seen) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)
    monkeypatch.setattr(requests.Session, "get", fake_get)
    assert App_Utils().check_url_validity("https://example.org") == code
    assert len(seen) == calls


def test_get_range_of_dates():
    assert App_Utils().getRangeOfDates("2022-11", "2023-02") == ["2022-11", "2022-12", "2023-01", "2023-02"]
    assert App_Utils().getRangeOfDates("2023-04", "2023-04") == ["2023-04"]

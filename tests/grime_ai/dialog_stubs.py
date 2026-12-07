#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Shared stand-ins for the ML Image Processing dialog tests: set answers for message boxes and file pickers (every
message shown is recorded), and small COCO training folders written on the fly."""
import json
import os

import cv2
import numpy as np


class Prompts:
    """Message boxes and file pickers answer with set values; every message shown is recorded as (kind, title, text)."""

    def __init__(self, monkeypatch):
        from PyQt5 import QtWidgets
        from GRIME_AI.App_QMessageBox import App_QMessageBox
        self.answer = QtWidgets.QMessageBox.Yes
        self.open_path = ""
        self.folder = ""
        self.shown = []
        box = QtWidgets.QMessageBox
        for kind in ("information", "warning", "critical"):
            monkeypatch.setattr(box, kind, self._recorder(kind))
        monkeypatch.setattr(box, "question", self._question)
        monkeypatch.setattr(App_QMessageBox, "displayMsgBox", lambda box, *a, **k: self._app_box(box))
        dlg = QtWidgets.QFileDialog
        monkeypatch.setattr(dlg, "getOpenFileName", lambda *a, **k: (self.open_path, ""))
        monkeypatch.setattr(dlg, "getExistingDirectory", lambda *a, **k: self.folder)

    def _recorder(self, kind):
        def record(_parent, title, text, *a, **k):
            self.shown.append((kind, title, text))
            return 0
        return record

    def _question(self, _parent, title, text, *a, **k):
        self.shown.append(("question", title, text))
        return self.answer

    def _app_box(self, box):
        self.shown.append(("app", box.windowTitle(), box.text()))
        return 0

    def titles(self):
        return [s[1] for s in self.shown]


def make_coco_folder(folder, images=("a.jpg", "b.jpg"), cats=({"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}),
                     on_disk=None, size=(24, 32), orphan=False):
    """A COCO folder: instances_default.json listing `images`, the images in `on_disk` (default: all of them)."""
    os.makedirs(folder, exist_ok=True)
    data = {"images": [{"id": i, "file_name": n, "width": size[1], "height": size[0]} for i, n in enumerate(images, 1)],
            "annotations": [{"id": 1, "image_id": 1, "category_id": cats[0]["id"] if cats else 1,
                             "segmentation": [[2, 2, 10, 2, 10, 10, 2, 10]], "bbox": [2, 2, 8, 8], "area": 64,
                             "iscrowd": 0}],
            "categories": list(cats)}
    if orphan:
        data["annotations"].append({"id": 7, "image_id": 99, "category_id": 1, "segmentation": [[0, 0, 1, 0, 1, 1]]})
    with open(os.path.join(folder, "instances_default.json"), "w") as f:
        json.dump(data, f)
    for name in (images if on_disk is None else on_disk):
        cv2.imwrite(os.path.join(folder, name), np.full((size[0], size[1], 3), 120, np.uint8))
    return str(folder)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Video and GIF creation from an image folder: frame count, image order, centering of smaller images on the
canvas, and the messages shown for problems. Message boxes and the progress wheel are replaced by recorders,
and everything is written to a temporary GRIME-AI folder."""
import time

import cv2
import imageio
import numpy as np
import pytest
from PIL import Image

import GRIME_AI.Video as video


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ui(monkeypatch, qapp, user_root):
    """Record message boxes; replace the progress wheel with a silent stand-in."""
    messages = []

    class Box:
        def __init__(self, title, text, buttons=None):
            self.title, self.text = title, text

        def displayMsgBox(self):
            messages.append((self.title, self.text))

    class Wheel:
        def __init__(self, *a):
            self.values = []

        def __getattr__(self, name):
            return lambda *a, **k: None

        def setValue(self, v):
            self.values.append(v)

    monkeypatch.setattr(video, "App_QMessageBox", Box)
    monkeypatch.setattr(video, "QProgressWheel", Wheel)
    return messages


def save(path, size, level):
    Image.new("RGB", size, (level, level, level)).save(path)
    return str(path)


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "cam"
    d.mkdir()
    for i, level in enumerate((40, 120, 200)):
        save(d / f"img_{i}.png", (64, 48), level)
    (d / "notes.txt").write_text("x")
    return d


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_canvas_is_the_largest_width_and_height(tmp_path):
    files = [save(tmp_path / "a.png", (64, 20), 0), save(tmp_path / "b.png", (30, 48), 0)]
    assert video.get_canvas_size(files) == (64, 48)


def test_center_on_canvas():
    frame = np.full((10, 20, 3), 200, np.uint8)
    out = video.center_on_canvas(frame, 30, 14, (1, 2, 3))
    assert out.shape == (14, 30, 3) and tuple(out[0, 0]) == (1, 2, 3)
    assert (out[2:12, 5:25] == 200).all()
    assert video.center_on_canvas(frame, 20, 10, (0, 0, 0)) is frame


def test_gif_time_estimate(tmp_path):
    files = [save(tmp_path / f"{i}.png", (100, 50), 0) for i in range(4)]
    assert video.estimate_gif_write_time(files) == pytest.approx(1.2 + 100 * 50 * 4.5e-7 * 4)
    assert video.estimate_gif_write_time([]) == 0.0


# ----------------------------------------------------------------------------------------------------------------------
# Video
# ----------------------------------------------------------------------------------------------------------------------
def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    ok, f = cap.read()
    while ok:
        frames.append(f)
        ok, f = cap.read()
    cap.release()
    return frames


def test_create_video(folder, ui, user_root):
    save(folder / "img_3.png", (32, 24), 250)                 # smaller image: centered on the canvas
    video.Video().createVideo(str(folder), border_color=(255, 0, 0))
    [(title, text)] = ui
    assert title == "Video Complete" and "4 images" in text
    [path] = list(user_root.rglob("*.avi"))
    frames = read_video(path)
    assert len(frames) == 4 and frames[0].shape == (48, 64, 3)
    assert [int(f[24, 32].mean()) for f in frames[:3]] == pytest.approx([40, 120, 200], abs=6)
    corner = frames[3][2, 2].astype(int)                       # border of the small image, written as BGR
    assert corner[2] > 200 and corner[0] < 60


@pytest.mark.parametrize("make, title", [(None, "Image Folder Error"), ("empty", "Video Error")])
def test_video_problems_are_reported(tmp_path, ui, make, title):
    target = tmp_path / "missing"
    if make:
        target.mkdir()
    video.Video().createVideo(str(target))
    assert ui[0][0] == title


def test_unreadable_image_is_reported(folder, ui, user_root):
    (folder / "img_9.jpg").write_bytes(b"not an image")
    video.Video().createVideo(str(folder))
    assert ui[0][0] == "Video Error" and "not created" in ui[0][1]


# ----------------------------------------------------------------------------------------------------------------------
# GIF
# ----------------------------------------------------------------------------------------------------------------------
def test_gif_writer_worker(tmp_path, qapp):
    files = [save(tmp_path / "a.png", (40, 30), 50), save(tmp_path / "b.png", (20, 30), 150)]
    out = tmp_path / "x.gif"
    w = video.GIFWriterWorker(files, str(out), canvas_size=(40, 30), border_color=(0, 0, 255))
    progress, finished, errors = [], [], []
    w.progress.connect(progress.append)
    w.finished.connect(lambda: finished.append(True))
    w.error.connect(errors.append)
    w.run()                                                    # run in this thread
    assert progress == [1, 2] and finished == [True] and errors == []
    frames = imageio.mimread(str(out))
    assert len(frames) == 2 and frames[1].shape[:2] == (30, 40)


def test_gif_writer_error_is_reported(tmp_path, qapp):
    w = video.GIFWriterWorker([str(tmp_path / "missing.png")], str(tmp_path / "x.gif"))
    errors, finished = [], []
    w.error.connect(errors.append)
    w.finished.connect(lambda: finished.append(True))
    w.run()
    assert errors and finished == [True]


def test_finalize_estimator_ticks(qapp):
    est = video.FinalizeEstimator(0.0, final_steps=4)
    ticks = []
    est.tick.connect(ticks.append)
    est.run()
    assert ticks == [1, 2, 3, 4] and est.estimated_time == 0.1


def test_create_gif(folder, ui, user_root, qapp):
    v = video.Video()
    v.createGIF(str(folder))
    deadline = time.time() + 30
    while not ui and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    assert ui and ui[0][0] == "GIF Complete" and "3 images" in ui[0][1]
    [path] = list(user_root.rglob("*.gif"))
    assert len(imageio.mimread(str(path))) == 3


@pytest.mark.parametrize("make, title", [(None, "Image Folder Error"), ("empty", "GIF Error")])
def test_gif_problems_are_reported(tmp_path, ui, make, title):
    target = tmp_path / "missing"
    if make:
        target.mkdir()
    video.Video().createGIF(str(target))
    assert ui[0][0] == title

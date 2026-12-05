#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/yolo_trainer.py: COCO polygons to YOLO labels, the YOLO dataset layout (where Ultralytics looks for each
image's label), settings, training one or more learning rates in the background thread, results.csv, validation pixel
statistics and overlays, the GRIME AI checkpoint, graphs and report, cancel and errors.

Ultralytics is replaced by a stand-in that records how it was called, calls the epoch and batch callbacks, and writes
the results.csv and best.pt files Ultralytics writes. When the real ultralytics package is installed, one more test
checks the dataset layout with Ultralytics' own label-path rule. Runs offscreen in a temporary GRIME-AI folder.
"""
import csv
import importlib.machinery
import json
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import GRIME_AI.ml_core.yolo_trainer as yt  # noqa: E402

CATEGORIES = [{"id": 1, "name": "Water"}, {"id": 2, "name": "Soil"}]


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def make_dataset(folder, n=10, size=(48, 64), prefix="site"):
    folder.mkdir(parents=True, exist_ok=True)
    h, w = size
    images, anns = [], []
    for i in range(1, n + 1):
        name = f"{prefix}_{i:02d}.jpg"
        img = np.full((h, w, 3), 90, np.uint8)
        img[8:22] = (190, 110, 30)
        cv2.imwrite(str(folder / name), img)
        images.append({"id": i, "file_name": name, "width": w, "height": h})
        anns.append({"id": 2 * i - 1, "image_id": i, "category_id": 1, "segmentation": [[0, 8, w - 1, 8, w - 1, 21, 0, 21]]})
        anns.append({"id": 2 * i, "image_id": i, "category_id": 2, "segmentation": [[0, 38, w - 1, 38, w - 1, h - 1, 0, h - 1]]})
    ann = folder / "instances_default.json"
    ann.write_text(json.dumps({"images": images, "annotations": anns, "categories": CATEGORIES}))
    return str(folder), str(ann)


def ultralytics_label_path(image_path):
    """Ultralytics' rule: the last /images/ folder becomes /labels/ and the extension becomes .txt."""
    p = os.sep + os.path.normpath(image_path)
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    return os.path.splitext(sb.join(p.rsplit(sa, 1))[1:])[0] + ".txt"


# ----------------------------------------------------------------------------------------------------------------------
# COCO to YOLO
# ----------------------------------------------------------------------------------------------------------------------
def test_polygon_to_yolo():
    assert yt.coco_segmentation_to_yolo([[0, 0, 50, 0, 50, 25]], 100, 50) == [0.0, 0.0, 0.5, 0.0, 0.5, 0.5]
    assert yt.coco_segmentation_to_yolo([[-10, 0, 150, 0, 150, 80, 7]], 100, 50) == [0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    two = yt.coco_segmentation_to_yolo([[0, 0, 10, 0, 10, 10], [1, 2], [20, 20, 30, 20, 30, 30]], 100, 100)
    assert len(two) == 12
    assert yt.coco_segmentation_to_yolo([], 10, 10) is None
    assert yt.coco_segmentation_to_yolo({"counts": "rle"}, 10, 10) is None
    assert yt.coco_segmentation_to_yolo([[1, 2, 3, 4]], 10, 10) is None


def test_label_files_from_coco(tmp_path):
    folder = tmp_path / "imgs"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.jpg"), np.zeros((20, 40, 3), np.uint8))
    cv2.imwrite(str(folder / "b.jpg"), np.zeros((20, 40, 3), np.uint8))
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 40, "height": 20},
                       {"id": 2, "file_name": "b.jpg", "width": 0, "height": 0},
                       {"id": 3, "file_name": "gone.jpg", "width": 40, "height": 20}],
            "annotations": [{"image_id": 1, "category_id": 1, "segmentation": [[0, 0, 20, 0, 20, 10]]},
                            {"image_id": 1, "category_id": 9, "segmentation": [[0, 0, 20, 0, 20, 10]]},
                            {"image_id": 1, "category_id": 2, "segmentation": []},
                            {"image_id": 2, "category_id": 2, "segmentation": [[0, 0, 40, 0, 40, 20]]}],
            "categories": CATEGORIES}
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps(coco))
    stems = yt._coco_to_yolo_label(str(ann), str(folder), str(tmp_path / "labels"), {1: 0, 2: 1})
    assert stems == ["a", "b"]
    assert (tmp_path / "labels" / "a.txt").read_text() == "0 0.000000 0.000000 0.500000 0.000000 0.500000 0.500000"
    assert (tmp_path / "labels" / "b.txt").read_text().startswith("1 0.000000 0.000000 1.000000")


# ----------------------------------------------------------------------------------------------------------------------
# Dataset layout
# ----------------------------------------------------------------------------------------------------------------------
def test_dataset_layout_lets_ultralytics_find_every_label(tmp_path):
    folder, ann = make_dataset(tmp_path / "src")
    (tmp_path / "src" / "old.cache").write_text("stale")
    yaml_path, root, mapping, n_train, n_val = yt.build_yolo_dataset([folder], [ann], str(tmp_path / "out"),
                                                                    list(reversed(CATEGORIES)), val_split=0.2)
    assert (n_train, n_val) == (8, 2) and mapping == {1: 0, 2: 1}
    assert not (tmp_path / "src" / "old.cache").exists()
    assert not (Path(root) / "_staging_labels").exists()
    for split, count in (("train", 8), ("val", 2)):
        listed = (Path(root) / f"{split}_images.txt").read_text().split()
        assert len(listed) == count
        for image in listed:
            assert os.path.isfile(image) and f"{os.sep}images{os.sep}{split}{os.sep}" in os.path.normpath(image)
            label = ultralytics_label_path(image)
            assert os.path.isfile(label) and open(label).read().count("\n") == 1
            assert os.path.samefile(image, os.path.join(folder, os.path.basename(image)))   # hard link, no copy
    text = Path(yaml_path).read_text()
    assert "nc: 2" in text and "  0: Water\n  1: Soil" in text and text.startswith("train: ")


def test_images_are_copied_when_a_link_is_not_possible(tmp_path, monkeypatch):
    def no_links(src, dst):
        raise OSError("different drive")
    monkeypatch.setattr(yt.os, "link", no_links)
    folder, ann = make_dataset(tmp_path / "src", n=5)
    _, root, _, _, _ = yt.build_yolo_dataset([folder], [ann], str(tmp_path / "out"), CATEGORIES)
    image = (Path(root) / "train_images.txt").read_text().split()[0]
    assert os.path.isfile(image) and not os.path.samefile(image, os.path.join(folder, os.path.basename(image)))


def test_dataset_from_two_folders_keeps_first_of_same_name(tmp_path):
    a = make_dataset(tmp_path / "a", n=4)
    b = make_dataset(tmp_path / "b", n=6)
    missing = str(tmp_path / "nope.json")
    _, _, _, n_train, n_val = yt.build_yolo_dataset([a[0], b[0], a[0]], [a[1], b[1], missing], str(tmp_path / "o"),
                                                    CATEGORIES, val_split=0.5)
    assert n_train + n_val == 6 and n_val == 3


def test_dataset_without_images(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    (folder / "ann.json").write_text(json.dumps({"images": [], "annotations": [], "categories": CATEGORIES}))
    with pytest.raises(RuntimeError, match="No images were successfully converted"):
        yt.build_yolo_dataset([str(folder)], [str(folder / "ann.json")], str(tmp_path / "out"), CATEGORIES)
    assert not (tmp_path / "out" / "dataset" / "_staging_labels").exists()


def test_real_ultralytics_finds_the_labels(tmp_path):
    utils = pytest.importorskip("ultralytics.data.utils")
    folder, ann = make_dataset(tmp_path / "src", n=5)
    _, root, _, _, _ = yt.build_yolo_dataset([folder], [ann], str(tmp_path / "out"), CATEGORIES)
    images = (Path(root) / "train_images.txt").read_text().split() + (Path(root) / "val_images.txt").read_text().split()
    assert all(os.path.isfile(p) for p in utils.img2label_paths(images))


# ----------------------------------------------------------------------------------------------------------------------
# Trainer with a stand-in Ultralytics
# ----------------------------------------------------------------------------------------------------------------------
class FakeYOLO:
    """Records train() calls, runs the callbacks, and writes results.csv and weights/best.pt."""
    runs = []
    loaded = []
    fail = None
    stop_after = None

    def __init__(self, path):
        FakeYOLO.loaded.append(str(path))
        self.callbacks = {}
        self.trainer = None

    def add_callback(self, event, fn):
        self.callbacks.setdefault(event, []).append(fn)

    def to(self, device):
        return self

    def train(self, **kw):
        if FakeYOLO.fail:
            raise RuntimeError(FakeYOLO.fail)
        labels_found = [os.path.isfile(ultralytics_label_path(p))
                        for p in Path(kw["data"]).with_name("train_images.txt").read_text().split()]
        FakeYOLO.runs.append(dict(kw, labels_found=labels_found))
        run = Path(kw["project"]) / kw["name"]
        (run / "weights").mkdir(parents=True, exist_ok=True)
        rows = []
        for epoch in range(kw["epochs"]):
            self.trainer = types.SimpleNamespace(epoch=epoch, batch=0, loss=torch.tensor(1.0 / (epoch + 1)), stop=False)
            for fn in self.callbacks.get("on_train_batch_end", []):
                fn(self.trainer)
            for fn in self.callbacks.get("on_train_epoch_end", []):
                fn(self.trainer)
            rows.append({"epoch": epoch + 1, "train/seg_loss": 1.0 / (epoch + 1), "train/box_loss": 0.5,
                         "val/seg_loss": 0.9 / (epoch + 1), "val/box_loss": 0.4,
                         "metrics/precision(M)": 0.5 + epoch * 0.1, "metrics/recall(M)": 0.6,
                         "metrics/mAP50(M)": kw["lr0"] * 100, "metrics/mAP50-95(M)": 0.3})
            if FakeYOLO.stop_after is not None and epoch + 1 >= FakeYOLO.stop_after:
                FakeYOLO.stop_after = None
                self.trainer.stop = True
                break
        with open(run / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        torch.save({"model": types.SimpleNamespace(names={0: "Water", 1: "Soil"})}, run / "weights" / "best.pt")

    def __call__(self, image_path, verbose=False):
        img = cv2.imread(str(image_path))
        mask = np.zeros((16, 16), np.float32)
        mask[3:8] = 1.0
        return [types.SimpleNamespace(masks=types.SimpleNamespace(data=torch.tensor(mask)[None]),
                                      boxes=types.SimpleNamespace(conf=torch.tensor([0.8])),
                                      shape=img.shape)]


@pytest.fixture
def fake_ultralytics(tmp_path, monkeypatch):
    pkg = tmp_path / "ultralytics_pkg" / "ultralytics"
    (pkg / "assets").mkdir(parents=True)
    (pkg / "assets" / "yolo11x-seg.pt").write_bytes(b"weights")
    mod = types.ModuleType("ultralytics")
    mod.YOLO = FakeYOLO
    mod.__spec__ = importlib.machinery.ModuleSpec("ultralytics", None, origin=str(pkg / "__init__.py"))
    tasks = types.ModuleType("ultralytics.nn.tasks")
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    monkeypatch.setitem(sys.modules, "ultralytics.nn", types.ModuleType("ultralytics.nn"))
    monkeypatch.setitem(sys.modules, "ultralytics.nn.tasks", tasks)
    monkeypatch.setattr(yt.device_utils, "ultralytics_device", lambda device=None: "cpu")
    monkeypatch.setattr(yt.device_utils, "get_device", lambda: "cpu")
    FakeYOLO.runs, FakeYOLO.loaded, FakeYOLO.fail, FakeYOLO.stop_after = [], [], None, None
    return pkg


def write_settings(user_root, folder="", ann="", **kw):
    cfg = {"siteName": "Hermann", "learningRates": [0.001], "weight_decay": 0.01, "number_of_epochs": 2,
           "batch_size": 4, "early_stopping": False, "patience": 5, "val_split": 0.2,
           "Path": [{"siteName": "Hermann", "directoryPaths": {"folders": [folder], "annotations": [ann]}}]}
    cfg.update(kw)
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    (settings / "site_config.json").write_text(json.dumps(cfg))
    return cfg


def test_settings(user_root):
    write_settings(user_root, val_split=0.9, number_of_epochs=7)
    t = yt.YOLOTrainer()
    assert (t.site_name, t.num_epochs, t.batch_size, t.val_split) == ("Hermann", 7, 4, 0.4)
    assert os.path.dirname(t.model_output_folder) == os.path.join(str(user_root / "Models"), "yolo")
    write_settings(user_root, val_split=0.01)
    assert yt.YOLOTrainer().val_split == 0.1


def test_training_two_learning_rates(user_root, tmp_path, qapp, fake_ultralytics):
    folder, ann = make_dataset(tmp_path / "src")
    write_settings(user_root, folder, ann, learningRates=[0.001, 0.002], early_stopping=True, patience=3)
    t = yt.YOLOTrainer()
    t.run_training_pipeline()
    assert len(FakeYOLO.runs) == 2 and all(all(r["labels_found"]) for r in FakeYOLO.runs)
    first = FakeYOLO.runs[0]
    assert (first["lr0"], first["epochs"], first["batch"], first["patience"], first["device"]) == (0.001, 2, 4, 3, "cpu")
    assert first["task"] == "segment" and first["imgsz"] == 640 and first["amp"] is False
    assert FakeYOLO.loaded[0] == str(fake_ultralytics / "assets" / "yolo11x-seg.pt")
    assert (t.num_train_images, t.num_val_images) == (8, 2)
    assert not os.path.exists(os.path.join(t.model_output_folder, "dataset"))

    out = Path(t.model_output_folder)
    for lr in ("0.00100", "0.00200"):
        run = out / f"{t.formatted_time}_Hermann_lr{lr}"
        ckpt = torch.load(next(run.glob("weights/*.torch")), map_location="cpu", weights_only=False)
        assert ckpt["base_model"] == "yolo" and ckpt["class_names"] == {0: "Water", 1: "Soil"}
        assert ckpt["epochs"] == 2 and ckpt["cat_id_to_yolo"] == {1: 0, 2: 1} and ckpt["yolo_model_base"] == "yolo11x-seg.pt"
        assert ckpt["val_loss"] == pytest.approx(0.45 + 0.4) and ckpt["miou"] == pytest.approx(float(lr) * 100)
        assert len(list((run / "validation_overlays").glob("*.png"))) == 2
    graphs = [f for _, _, fs in os.walk(out) for f in fs]
    assert any("LossCurves_lr0.00100" in f for f in graphs) and any("LossCurves_lr0.00200" in f for f in graphs)
    assert sum(f.endswith(".pdf") for f in graphs) == 2
    assert t.miou_values == [pytest.approx(0.2)] * 2 and len(t.val_true_list) == 2 * 48 * 64


def test_cancel_stops_remaining_learning_rates(user_root, tmp_path, qapp, fake_ultralytics, monkeypatch):
    folder, ann = make_dataset(tmp_path / "src")
    write_settings(user_root, folder, ann, learningRates=[0.001, 0.002], number_of_epochs=5)
    t = yt.YOLOTrainer()
    real_run = yt.YOLOTrainWorker.run

    def user_closes_wheel(self):          # closing the wheel sets the flag and asks Ultralytics to stop
        t.progress_bar_closed = True
        self.request_stop()
        FakeYOLO.stop_after = 1
        real_run(self)
    monkeypatch.setattr(yt.YOLOTrainWorker, "run", user_closes_wheel)
    t.run_training_pipeline()
    assert len(FakeYOLO.runs) == 1 and t.progress_bar_closed
    assert not os.path.exists(os.path.join(t.model_output_folder, "dataset"))
    assert not [f for _, _, fs in os.walk(t.model_output_folder) for f in fs if f.endswith((".pdf", ".torch"))]


def test_worker_stop_request_reaches_ultralytics(qapp):
    model = types.SimpleNamespace(trainer=types.SimpleNamespace(stop=False))
    worker = yt.YOLOTrainWorker(model, {})
    worker.request_stop()
    assert worker._stop_requested and model.trainer.stop is True
    yt.YOLOTrainWorker(types.SimpleNamespace(), {}).request_stop()      # no trainer yet: nothing to stop


def test_worker_marks_stop_at_epoch_end(qapp):
    seen = []

    class Model:
        def __init__(self):
            self.cb = {}

        def add_callback(self, event, fn):
            self.cb[event] = fn

        def train(self, **kw):
            trainer = types.SimpleNamespace(epoch=0, batch=3, loss=0.25, stop=False)
            worker.request_stop()
            self.cb["on_train_batch_end"](trainer)
            self.cb["on_train_epoch_end"](trainer)
            seen.append(trainer.stop)

    worker = yt.YOLOTrainWorker(Model(), {})
    epochs, batches = [], []
    worker.epoch_end.connect(lambda e, loss: epochs.append((e, loss)))
    worker.batch_end.connect(lambda e, b, loss: batches.append((e, b, loss)))
    worker.run()
    assert seen == [True] and epochs == [(1, 0.25)] and batches == [(1, 3, 0.25)]


def test_training_error_is_reported(user_root, tmp_path, qapp, fake_ultralytics, capsys):
    folder, ann = make_dataset(tmp_path / "src")
    write_settings(user_root, folder, ann)
    FakeYOLO.fail = "CUDA out of memory"
    t = yt.YOLOTrainer()
    t.run_training_pipeline()
    out = capsys.readouterr().out
    assert "Training error:\nCUDA out of memory" in out and "results.csv not found" in out
    assert not [f for _, _, fs in os.walk(t.model_output_folder) for f in fs if f.endswith(".torch")]


def test_base_weights_missing(user_root, tmp_path, qapp, fake_ultralytics):
    folder, ann = make_dataset(tmp_path / "src")
    write_settings(user_root, folder, ann, yolo_base_weights="yolo11l-seg.pt")
    t = yt.YOLOTrainer()
    with pytest.raises(FileNotFoundError, match="'yolo11l-seg.pt' not found"):
        t.run_training_pipeline()
    assert not os.path.exists(os.path.join(t.model_output_folder, "dataset"))


def test_base_weights_by_full_path(user_root, tmp_path, qapp, fake_ultralytics):
    folder, ann = make_dataset(tmp_path / "src")
    weights = tmp_path / "my_weights.pt"
    weights.write_bytes(b"w")
    write_settings(user_root, folder, ann, yolo_base_weights=str(weights), number_of_epochs=1)
    yt.YOLOTrainer().run_training_pipeline()
    assert FakeYOLO.loaded[0] == str(weights)


def test_ultralytics_not_installed(user_root, tmp_path, monkeypatch):
    folder, ann = make_dataset(tmp_path / "src")
    write_settings(user_root, folder, ann)
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(ImportError, match="pip install ultralytics"):
        yt.YOLOTrainer().run_training_pipeline()


def test_nothing_to_train(user_root, tmp_path, capsys):
    write_settings(user_root, Path=[])
    yt.YOLOTrainer().run_training_pipeline()
    blank = tmp_path / "blank.json"
    blank.write_text(json.dumps({"categories": []}))
    write_settings(user_root, str(tmp_path), str(blank))
    yt.YOLOTrainer().run_training_pipeline()
    out = capsys.readouterr().out
    assert "No training folders configured" in out and "No categories found" in out


# ----------------------------------------------------------------------------------------------------------------------
# results.csv and categories
# ----------------------------------------------------------------------------------------------------------------------
def test_results_csv_with_box_columns(user_root, tmp_path):
    write_settings(user_root)
    t = yt.YOLOTrainer()
    path = tmp_path / "results.csv"
    path.write_text("  epoch,  train/box_loss, val/box_loss, metrics/precision(B), metrics/recall(B), metrics/mAP50(B),"
                    " metrics/mAP50-95(B)\n1, 0.5, 0.4, 0.7, 0.6, 0.55, n/a\n")
    t._parse_results_csv(path)
    assert t.loss_values == [1.0] and t.val_loss_values == [0.8]
    assert (t.train_accuracy_values, t.val_accuracy_values, t.miou_values, t.val_dice_values) == (
        [0.7], [0.6], [0.55], [0.0])
    empty = tmp_path / "empty.csv"
    empty.write_text("epoch\n")
    t._parse_results_csv(empty)
    assert t.epoch_list == [1]


def test_no_graphs_without_epochs(user_root, capsys):
    write_settings(user_root)
    yt.YOLOTrainer()._plot_training_graphs(0.001)
    assert "No epoch data to plot" in capsys.readouterr().out


def test_categories_merge(user_root, tmp_path, capsys):
    write_settings(user_root)
    a, b, bad = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "bad.json"
    a.write_text(json.dumps({"categories": CATEGORIES}))
    b.write_text(json.dumps({"categories": [{"id": 2, "name": "Sky"}, {"id": 3, "name": "Water"}, {"id": 4},
                                            {"id": 5, "name": "Snow"}]}))
    bad.write_text("{ broken")
    cats = yt.YOLOTrainer()._build_unique_categories([[str(a)], str(b), str(bad), "", str(tmp_path / "none.json")])
    assert sorted((c["id"], c["name"]) for c in cats) == [(1, "Water"), (2, "Soil"), (5, "Snow")]
    out = capsys.readouterr().out
    assert "ID conflict: 2" in out and "Name conflict: 'Water'" in out and "Failed loading" in out

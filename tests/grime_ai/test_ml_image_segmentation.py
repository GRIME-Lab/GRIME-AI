#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/ml_image_segmentation.py: reading the segmentation settings, the missing-file check, the segmentation
dispatcher for SAM2, SegFormer and YOLO over one or several folders (season filter, output folders, cancel, the summary
message), SAM2 category checks, SegFormer errors, and the ROI feature export pass with its sensor file choice.

The three inference engines are replaced by stand-ins that record how they were called and return the counts the real
engines return, and message boxes are recorded instead of shown. The module imports sam2, so the stand-in sam2 package
(sam2_stub.py) is used. Runs in a temporary GRIME-AI folder. Skipped when torch, transformers, peft, omegaconf or hydra
is not installed.
"""
import json
import os
import types

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("omegaconf")
pytest.importorskip("hydra")

from .sam2_stub import fake_sam2  # noqa: E402

SITE = "MO_Missouri_River_at_Hermann___"


@pytest.fixture(scope="module")
def seg(tmp_path_factory):
    with fake_sam2(tmp_path_factory.mktemp("sam2pkg")):
        import GRIME_AI.ml_core.ml_image_segmentation as m
        yield m


class Wheel:
    made = []

    def __init__(self, title=None, total=None, on_close=None, parent=None):
        self.title, self.on_close, self.values, self.closed = title, on_close, [], False
        Wheel.made.append(self)

    def isVisible(self):
        return not self.closed

    def close(self):
        self.closed = True

    def setValue(self, v):
        self.values.append(v)

    def setRange(self, lo, hi):
        self.range = (lo, hi)


class Engines:
    """Stand-ins for the three inference engines; results per folder come from `answers`."""

    def __init__(self):
        self.calls = []
        self.answers = {}
        self.fail = None
        self.centroids = {1: [{"centroid_px": (5, 5)}]}

    def result(self, input_dir, output_dir, **extra):
        r = dict(self.answers.get(os.path.basename(input_dir),
                                  {"images_found": 2, "images_not_found": 0, "images_processed": 2}))
        r.setdefault("target_category_name", "Water")
        r.setdefault("output_dir", output_dir)
        r.update(extra)
        return r

    def sam2(self):
        engines = self

        class SAM2:
            TEST_MODE = False

            def __init__(self, **kw):
                engines.calls.append(("sam2-init", kw))
                self.category_centroids = engines.centroids
                self.target_category_name = "Water"

            def load_sam2_model(self):
                return "predictor"

            def run_inference_on_folder(self, predictor, input_dir, output_dir, copy, save, cats, wheel, **kw):
                engines.calls.append(("sam2", input_dir, output_dir, kw))
                return engines.result(input_dir, output_dir, predictor=predictor)
        return SAM2

    def segformer(self):
        engines = self

        class SegFormer:
            def __init__(self, device, model, input_dir, output_dir, class_index=1, use_tta=False):
                if engines.fail == "init":
                    raise RuntimeError("bad checkpoint")
                engines.calls.append(("segformer-init", model, class_index, use_tta))

            def run_segformer_inference(self, copy, save, cats, wheel, **kw):
                if engines.fail == "run":
                    raise engines.error
                engines.calls.append(("segformer", kw["input_dir"], kw["output_dir"], kw["image_filter"]))
                assert kw["cancel_check"]() is False
                return engines.result(kw["input_dir"], os.path.join(kw["output_dir"], "segformer"))
        return SegFormer

    def yolo(self):
        engines = self

        class YOLO:
            def __init__(self, device, yolo_model_path, input_dir, output_dir):
                engines.calls.append(("yolo-init", yolo_model_path, input_dir, output_dir))
                self.input_dir, self.output_dir = input_dir, output_dir

            def run_yolo_inference(self, copy, save, cats, wheel, cancel_check=None):
                assert cancel_check() is False
                return engines.result(self.input_dir, self.output_dir + " (yolo)")
        return YOLO


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def env(seg, user_root, qapp, monkeypatch):
    """Stand-in engines, a recorded progress wheel and recorded message boxes."""
    engines = Engines()
    shown = []
    Wheel.made = []
    monkeypatch.setattr(seg, "SAM2InferenceEngine", engines.sam2())
    monkeypatch.setattr(seg, "SegFormerInferenceEngine", engines.segformer())
    monkeypatch.setattr(seg, "YOLOInferenceEngine", engines.yolo())
    monkeypatch.setattr(seg, "QProgressWheel", Wheel)
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(seg.QMessageBox, kind, lambda *a, k=kind: shown.append((k, a[1], a[2])))
    monkeypatch.setattr(seg.App_QMessageBox, "displayMsgBox", lambda self: shown.append(("dialog", self.windowTitle(),
                                                                                        self.text())))
    engines.shown = shown
    return engines


def folders(tmp_path, *names):
    paths = []
    for n in names:
        p = tmp_path / n
        p.mkdir(parents=True, exist_ok=True)
        paths.append(str(p))
    return paths


def make(seg, tmp_path, inputs=None, **load_model):
    from omegaconf import OmegaConf
    model = tmp_path / "model.torch"
    model.write_bytes(b"m")
    inputs = inputs if inputs is not None else folders(tmp_path, "images")
    cfg = {"segmentation_images_path": inputs[0], "predictions_output_path": str(tmp_path / "predictions"),
           "SAM2_MODEL": str(model), "SEGFORMER_MODEL": str(model), "YOLO_MODEL": str(model),
           "SAM2_CHECKPOINT": "checkpoints/sam2.1_hiera_large.pt", "MODEL_CFG": "sam2.1_hiera_l.yaml"}
    if len(inputs) > 1:
        cfg["segmentation_image_folders"] = [{"path": p, "recursive": False} for p in inputs]
    cfg.update(load_model)
    return seg.MLImageSegmentation(cfg=OmegaConf.create({"load_model": cfg}))


CATS = [{"id": 1, "name": "Water"}]


def dispatch(m, mode="segformer", **kw):
    return m.ML_Segmentation_Dispatcher(copy_original_image=False, save_masks=True, selected_label_categories=CATS,
                                        mode=mode, **kw)


# ----------------------------------------------------------------------------------------------------------------------
# Settings and the missing-file check
# ----------------------------------------------------------------------------------------------------------------------
def test_settings_from_cfg(seg, env, tmp_path):
    m = make(seg, tmp_path)
    assert m.segmentation_image_folders == [{"path": os.path.normpath(str(tmp_path / "images")), "recursive": False}]
    assert m.SAM2_CHECKPOINT.endswith(os.path.join("sam2", "checkpoints", "sam2.1_hiera_large.pt"))
    assert m.missing_items == [] and env.shown == []


def test_settings_from_saved_file(seg, env, user_root, tmp_path):
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    images = folders(tmp_path, "saved")[0]
    (settings / "site_config.json").write_text(json.dumps({"load_model": {"segmentation_images_path": images}}))
    m = seg.MLImageSegmentation()
    assert m.segmentation_images_path == images and m.missing_items == []


def test_missing_input_folder_is_reported_and_stops(seg, env, tmp_path):
    m = make(seg, tmp_path, inputs=[str(tmp_path / "gone")])
    assert m.missing_items == [("Input directory", os.path.normpath(str(tmp_path / "gone")))]
    assert env.shown[0][:2] == ("dialog", "Model Configuration Error")
    assert dispatch(m) is None and env.calls == []


def test_unset_model_file_is_reported(seg, env, tmp_path):
    m = make(seg, tmp_path, YOLO_MODEL="")
    assert m._check_for_required_files("YOLO") == -1
    assert m.missing_items == [("Trained model file", os.path.normpath(""))]
    assert dispatch(m, "yolo") is None and Wheel.made == []


def test_unknown_mode_opens_no_wheel(seg, env, tmp_path):
    with pytest.raises(ValueError, match="Unknown mode: unet"):
        dispatch(make(seg, tmp_path), "unet")
    assert Wheel.made == []


# ----------------------------------------------------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------------------------------------------------
def test_segformer_one_folder(seg, env, tmp_path):
    m = make(seg, tmp_path)
    result = dispatch(m, "SegFormer", use_tta=True)
    assert result is None                                         # SegFormer returns no predictor
    assert env.calls[0] == ("segformer-init", m.SEGFORMER_MODEL, 1, True)
    assert env.calls[1][1:] == (m.segmentation_images_path, m.predictions_output_path, None)
    assert env.shown == [("information", "Inference Complete", "Category 'Water' was found in all 2 images.")]
    assert Wheel.made[0].closed


def test_sam2_several_folders_get_their_own_output(seg, env, tmp_path):
    inputs = folders(tmp_path, "2023", "2024")
    m = make(seg, tmp_path, inputs=inputs)
    env.answers = {"2023": {"images_found": 1, "images_not_found": 1, "images_processed": 2}}
    assert dispatch(m, "sam2") == "predictor"
    runs = [c for c in env.calls if c[0] == "sam2"]
    assert [(r[1], r[2]) for r in runs] == [(inputs[0], os.path.join(m.predictions_output_path, "2023")),
                                            (inputs[1], os.path.join(m.predictions_output_path, "2024"))]
    assert runs[0][3]["save_probability_maps"] is True and runs[0][3]["image_filter"] is None
    assert runs[0][3]["cancel_check"]() is False
    assert env.shown[0][1] == "Inference Complete" and "found in: 3 images" in env.shown[0][2]
    assert "not found in: 1 images" in env.shown[0][2] and "Total processed: 4" in env.shown[0][2]


def test_yolo_per_folder(seg, env, tmp_path, monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "ultralytics"
                        else real(name, *a))
    inputs = folders(tmp_path, "east", "west", "missing")
    os.rmdir(inputs[2])
    m = make(seg, tmp_path, inputs=inputs)
    dispatch(m, "yolo")
    assert [c[2] for c in env.calls if c[0] == "yolo-init"] == inputs[:2]
    assert env.shown[0][2] == "Category 'Water' was found in all 4 images."


def test_yolo_without_ultralytics(seg, env, tmp_path, monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "ultralytics"
                        else real(name, *a))
    assert dispatch(make(seg, tmp_path), "yolo") is None
    assert env.shown[0][:2] == ("critical", "ultralytics Not Installed") and Wheel.made[0].closed


def test_season_filter(seg, env, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in (f"{SITE}2023-01-05T19-00-25Z.jpg", f"{SITE}2023-07-05T19-00-25Z.png", "notes.txt"):
        (images / name).write_bytes(b"x")
    m = make(seg, tmp_path, segment_seasons=["Winter"])
    dispatch(m)
    assert env.calls[1][3] == {f"{SITE}2023-01-05T19-00-25Z.jpg"}


@pytest.mark.parametrize("answer, kind, title, text", [
    ({"images_found": 0, "images_not_found": 0, "images_processed": 0}, "warning", "No Images Processed",
     "No images were found"),
    ({"images_found": 0, "images_not_found": 3, "images_processed": 3}, "warning", "No Segmentations Found",
     "not found in any of the 3 images"),
    ({"images_found": 1, "images_not_found": 0, "images_processed": 1, "cancelled": True}, "warning",
     "Inference Cancelled", "cancelled by user"),
    ({"images_found": 0, "images_not_found": 0, "images_processed": 0, "images_skipped": 2}, "warning",
     "No Images Processed", "No image could be segmented.\n\n2 image(s) could not be read and were skipped. "
                            "They are listed in skipped_images.csv"),
    ({"images_found": 2, "images_not_found": 0, "images_processed": 2, "images_skipped": 1}, "information",
     "Inference Complete", "found in all 2 images.\n\n1 image(s) could not be read"),
    ({"images_found": 1, "images_not_found": 1, "images_processed": 2, "images_skipped": 1}, "information",
     "Inference Complete", "Total processed: 2 images\n\n1 image(s) could not be read"),
    ({"images_found": 0, "images_not_found": 2, "images_processed": 2, "images_skipped": 1}, "warning",
     "No Segmentations Found", "images processed.\n\n1 image(s) could not be read"),
    ({"images_found": 1, "images_not_found": 0, "images_processed": 1, "images_skipped": 1, "cancelled": True},
     "warning", "Inference Cancelled", "1 image(s) could not be read"),
])
def test_summary_messages(seg, env, tmp_path, answer, kind, title, text):
    env.answers = {"images": answer}
    dispatch(make(seg, tmp_path))
    assert env.shown[0][:2] == (kind, title) and text in env.shown[0][2]


def test_closing_the_wheel_stops_after_the_folder(seg, env, tmp_path, monkeypatch):
    inputs = folders(tmp_path, "a", "b")
    m = make(seg, tmp_path, inputs=inputs)

    def close_wheel(self, *a, **kw):
        Wheel.made[0].on_close()
        return env.result(kw["input_dir"], kw["output_dir"])
    monkeypatch.setattr(seg.SegFormerInferenceEngine, "run_segformer_inference", close_wheel)
    dispatch(m)
    assert m.progress_bar_closed and env.shown[0][1] == "Inference Cancelled"
    assert len([c for c in env.calls if c[0] == "segformer"]) == 0      # the stand-in run replaced the engine's


# ----------------------------------------------------------------------------------------------------------------------
# SAM2 category checks and SegFormer errors
# ----------------------------------------------------------------------------------------------------------------------
def test_sam2_category_not_in_model(seg, env, tmp_path):
    env.centroids = {2: [{"centroid_px": (1, 1)}]}
    assert dispatch(make(seg, tmp_path), "sam2") is None
    assert env.shown[0][:2] == ("critical", "Category Not Found in Model")
    assert "This model was trained on: 'Water'" in env.shown[0][2] and Wheel.made[0].closed


def test_sam2_category_without_centroids(seg, env, tmp_path):
    env.centroids = {1: []}
    assert dispatch(make(seg, tmp_path), "sam2") is None
    assert env.shown[0][:2] == ("critical", "No Training Data for Category")


def test_sam2_category_check_skipped(seg, env, tmp_path):
    m = make(seg, tmp_path)
    engine = types.SimpleNamespace(TEST_MODE=True)
    assert m._validate_sam2_categories(engine, CATS, None)
    assert m._validate_sam2_categories(types.SimpleNamespace(TEST_MODE=False), [], None)
    no_name = types.SimpleNamespace(TEST_MODE=False, category_centroids={3: [1]}, target_category_name="")
    assert not m._validate_sam2_categories(no_name, CATS, None)
    assert "Available category IDs: [3]" in env.shown[-1][2]


def test_segformer_engine_cannot_load(seg, env, tmp_path):
    env.fail = "init"
    assert dispatch(make(seg, tmp_path)) is None
    assert env.shown[0][1] == "SegFormer Segmentation Error"
    assert "unexpected error" in env.shown[0][2] and "RuntimeError: bad checkpoint" in env.shown[0][2]


def test_segformer_error_during_run(seg, env, tmp_path):
    from GRIME_AI.ml_core.segformer_errors import SegFormerError
    env.fail, env.error = "run", SegFormerError("The model has no target class.")
    assert dispatch(make(seg, tmp_path)) is None
    assert env.shown[0][2] == "SegFormer segmentation stopped.\n\nThe model has no target class."
    assert Wheel.made[0].closed


# ----------------------------------------------------------------------------------------------------------------------
# ROI feature export
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def roi(monkeypatch, seg):
    import GRIME_AI.dialogs.ML_image_processing.roi_feature_extraction as rfe
    # Import the option dialogs first: they copy load_settings when imported, and must not keep the stand-in below.
    import GRIME_AI.dialogs.ML_image_processing.SensorDataOptionsDlg  # noqa: F401
    import GRIME_AI.dialogs.ML_image_processing.FeatureExtractionOptionsDlg  # noqa: F401
    log = {"settings": {"sensor": {"enabled": False, "auto_detect": True, "sensor_file": ""}}, "pairs": [("i", "m")],
           "exports": [], "fail": None, "result": {}}
    monkeypatch.setattr(rfe, "load_settings", lambda: log["settings"])
    monkeypatch.setattr(rfe, "segmentation_pairs", lambda inp, search, flt, include_missing:
                        log.setdefault("searched", []).append((inp, search, include_missing)) or log["pairs"])
    monkeypatch.setattr(rfe, "run_prefix", lambda: "20261205_120000")

    def export(datasets, folder, settings, prefix, progress_callback, cancel_callback):
        if log["fail"]:
            raise OSError(log["fail"])
        progress_callback(1, 1)
        log["exports"].append((datasets, folder, prefix, cancel_callback()))
        r = {"csv_path": os.path.join(folder, "f.csv"), "xlsx_path": "", "rows_ok": 1, "rows_failed": 0,
             "cancelled": False}
        r.update(log["result"])
        return r
    monkeypatch.setattr(rfe, "export_datasets", export)
    log["rfe"] = rfe
    return log


def test_roi_features_after_segmentation(seg, env, roi, tmp_path):
    inputs = folders(tmp_path, "a", "b")
    m = make(seg, tmp_path, inputs=inputs, export_roi_features=True)
    os.makedirs(m.predictions_output_path)
    dispatch(m)
    datasets, folder, prefix, cancelled = roi["exports"][0]
    assert len(datasets) == 2 and datasets[0] == ([("i", "m")], None) and cancelled is False
    assert folder == os.path.join(m.predictions_output_path, "roi_features")   # the folder both outputs share
    assert roi["searched"][0] == (inputs[0], [m.predictions_output_path], True)
    assert env.shown[-1][:2] == ("information", "ROI Feature Export") and "Images exported: 1" in env.shown[-1][2]


def test_roi_features_messages(seg, env, roi, tmp_path):
    m = make(seg, tmp_path, export_roi_features=True)
    assert m._export_roi_features([("a", "b", None)], save_masks=False, user_cancelled=False).startswith(
        "ROI features were not exported because predicted masks")
    assert "no segmented images were found" in m._export_roi_features([("a", str(tmp_path / "nope"), None)], True,
                                                                     False)
    out = folders(tmp_path, "pred")[0]
    roi["result"] = {"xlsx_path": "f.xlsx", "rows_failed": 2, "cancelled": True}
    msg = m._export_roi_features([(str(tmp_path / "images"), out, None)], True, True)
    assert "f.xlsx" in msg and "could not be analyzed: 2" in msg and "stopped before all images" in msg
    assert roi["searched"][-1][2] is False
    roi["fail"] = "disk full"
    assert m._export_roi_features([(str(tmp_path / "images"), out, None)], True, False) == \
        "ROI feature export failed:\ndisk full"


def test_sensor_file_choice(seg, env, roi, tmp_path, monkeypatch):
    m = make(seg, tmp_path)
    rfe = roi["rfe"]
    settings = {"sensor": {"enabled": False, "auto_detect": True, "sensor_file": ""}}
    assert m._sensor_file_for("x", settings) is None
    sensor = tmp_path / "nwis.txt"
    sensor.write_text("data")
    fixed = {"sensor": {"enabled": True, "auto_detect": False, "sensor_file": str(sensor)}}
    assert m._sensor_file_for("x", fixed) == str(sensor)
    fixed["sensor"]["sensor_file"] = str(tmp_path / "gone.txt")
    assert m._sensor_file_for("x", fixed) is None
    auto = {"sensor": {"enabled": True, "auto_detect": True, "sensor_file": ""}}
    monkeypatch.setattr(rfe, "sister_data_folder", lambda d: "data")
    monkeypatch.setattr(rfe, "sensor_files_in", lambda folder: ["one.txt"])
    assert m._sensor_file_for("x", auto) == "one.txt"
    from PyQt5.QtWidgets import QFileDialog
    monkeypatch.setattr(rfe, "sensor_files_in", lambda folder: [])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a: ("picked.txt", "")))
    assert m._sensor_file_for("x", auto) == "picked.txt"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a: ("", "")))
    assert m._sensor_file_for("x", auto) is None
    import GRIME_AI.dialogs.ML_image_processing.SensorDataOptionsDlg as sdo

    class Chooser:
        def __init__(self, parent, files, folder):
            self.files = files

        def exec_(self):
            return True

        def selected_file(self):
            return self.files[1]
    monkeypatch.setattr(rfe, "sensor_files_in", lambda folder: ["a.txt", "b.txt"])
    monkeypatch.setattr(sdo, "SensorFileChooserDlg", Chooser)
    assert m._sensor_file_for("x", auto) == "b.txt"


def test_sensor_analysis_report(seg, env, tmp_path, monkeypatch):
    m = make(seg, tmp_path)
    assert m._write_sensor_analysis({}, str(tmp_path), "p") is None
    import GRIME_AI.SensorROIAnalysis as sra
    written = []
    monkeypatch.setattr(sra.SensorROIAnalysis, "write_report",
                        lambda self, df, xlsx, png_dir=None: written.append((xlsx, png_dir)))
    path = m._write_sensor_analysis({"sensor_columns": ["stage"], "dataframe": "df"}, str(tmp_path), "p")
    assert path == os.path.join(str(tmp_path), "p_sensor_analysis.xlsx")
    assert written == [(path, os.path.join(str(tmp_path), "p_figures"))]

    def broken(self, *a, **k):
        raise ValueError("no stage column")
    monkeypatch.setattr(sra.SensorROIAnalysis, "write_report", broken)
    assert m._write_sensor_analysis({"sensor_columns": ["stage"], "dataframe": "df"}, str(tmp_path), "p") is None


def test_real_yolo_engine_segments_every_folder(seg, env, roi, tmp_path, monkeypatch):
    """With the real YOLO engine, every folder is segmented, one summary is shown, and ROI features are read
    from the engine's own output folder."""
    import importlib.util
    import sys
    import cv2
    import numpy as np
    import torch
    import GRIME_AI.ml_core.yolo_inference_engine as yi

    class Masks:
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

    class Model:
        """Stand-in Ultralytics model: one water detection across rows 2 to 7 of every image."""
        def __init__(self, path):
            pass

        def __call__(self, image_path, **kw):
            mask = torch.zeros(1, 20, 30)
            mask[0, 2:8] = 1.0
            return [types.SimpleNamespace(masks=Masks(mask), boxes=types.SimpleNamespace(
                conf=torch.tensor([0.9]), cls=torch.tensor([0.0])))]
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Model))
    monkeypatch.setitem(sys.modules, "ultralytics.nn", types.ModuleType("ultralytics.nn"))
    monkeypatch.setitem(sys.modules, "ultralytics.nn.tasks", types.ModuleType("ultralytics.nn.tasks"))
    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "ultralytics"
                        else real_find(name, *a))
    monkeypatch.setattr(seg, "YOLOInferenceEngine", yi.YOLOInferenceEngine)

    inputs = folders(tmp_path, "east", "west")
    for folder in inputs:
        for name in ("a.jpg", "b.jpg"):
            cv2.imwrite(os.path.join(folder, name), np.full((20, 30, 3), 90, np.uint8))
    m = make(seg, tmp_path, inputs=inputs, export_roi_features=True)
    weights = tmp_path / "weights"
    weights.mkdir()
    torch.save({"categories": CATS, "cat_id_to_yolo": {1: 0}}, weights / "yolo.torch")
    (weights / "best.pt").write_bytes(b"w")
    m.YOLO_MODEL = str(weights / "yolo.torch")
    dispatch(m, "yolo")
    summaries = [s for s in env.shown if s[1] != "ROI Feature Export"]
    assert summaries == [("information", "Inference Complete", "Category 'Water' was found in all 4 images.")]
    for folder in ("east", "west"):
        out = os.path.join(m.predictions_output_path, folder) + " (yolo)"
        assert sorted(f for f in os.listdir(out) if f.endswith("_mask.png")) == ["a_mask.png", "b_mask.png"]
    assert [s[1][0] for s in roi["searched"]] == [os.path.join(m.predictions_output_path, f) + " (yolo)"
                                                  for f in ("east", "west")]

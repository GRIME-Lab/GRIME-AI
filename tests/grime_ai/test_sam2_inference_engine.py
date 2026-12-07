#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 6, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/sam2_inference_engine.py: loading a trained SAM2 checkpoint (weights, centroids, prompt protocol, blob
filter settings from the checkpoint, site_config.json or defaults), centroid prompts, segmenting a folder (image types,
order, season filter, blob filter modes, cancel), the saved overlay, mask, probability map, panel and COCO file, the
category checks, and test mode.

SAM 2 is the stand-in in fake_sam2 (see sam2_stub.py): a trained checkpoint is saved from it exactly as the SAM2
trainer saves one. For the blob filter, the predicted mask is set by each test so the kept and dropped blobs are known.
Runs in a temporary GRIME-AI folder. Skipped when torch, omegaconf or hydra is not installed.
"""
import csv
import json
import os
import types

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")
pytest.importorskip("hydra")

from .sam2_stub import fake_sam2  # noqa: E402

H, W = 48, 64
WATER = {"id": 1, "name": "Water"}


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    with fake_sam2(tmp_path_factory.mktemp("sam2pkg")):
        import GRIME_AI.ml_core.sam2_inference_engine as m
        yield m


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def centroid(x, y):
    return {"centroid_px": (x, y), "centroid_norm": (x / (W - 1), y / (H - 1))}


def save_checkpoint(path, **extra):
    from sam2.modeling.sam2_base import SAM2Base
    torch.manual_seed(1)
    ckpt = {"model_state_dict": SAM2Base().state_dict(), "categories": [WATER, {"id": 2, "name": "Soil"}],
            "site_name": "Hermann", "epochs": 3, "base_model": "sam2", "target_category_name": "Water",
            "category_centroids": {1: [centroid(20, 15)], 2: [centroid(30, 42)]},
            "prompt_protocol": {"mode": "pooled", "max_positives": 4, "negative_balance": 2},
            "blob_filter_radius": 0.25}
    ckpt.update(extra)
    for key in [k for k, v in extra.items() if v is None]:
        ckpt.pop(key)
    torch.save(ckpt, path)
    return str(path)


def make_images(folder, names=("b.jpg", "a.jpg", "c.png", "notes.txt")):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2)
    for name in names:
        if name.endswith(".txt"):
            (folder / name).write_text("not an image")
        else:
            cv2.imwrite(str(folder / name), rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    return str(folder)


@pytest.fixture
def ckpt(tmp_path):
    return save_checkpoint(tmp_path / "best.torch")


def engine(eng, ckpt, tmp_path, out="out"):
    return eng.SAM2InferenceEngine(torch.device("cpu"), "sam2.1_hiera_l.yaml", ckpt, str(tmp_path / "images"),
                                   str(tmp_path / out))


def loaded(eng, ckpt, tmp_path):
    e = engine(eng, ckpt, tmp_path)
    return e, e.load_sam2_model()


def fixed_mask(mask, score=0.9):
    """predict_with_centroids stand-in returning a known mask."""
    def predict(predictor, image_array, category_id, multimask_output=False):
        return mask, np.float32(score), np.linspace(-1, 1, 16 * 16, dtype=np.float32).reshape(16, 16)
    return predict


def two_blobs():
    """One blob around the water centroid (20, 15) and one far away in the corner."""
    m = np.zeros((H, W), np.uint8)
    m[10:20, 15:25] = 1
    m[38:46, 52:62] = 1
    return m


# ----------------------------------------------------------------------------------------------------------------------
# Loading a checkpoint
# ----------------------------------------------------------------------------------------------------------------------
def test_engine_output_folder(eng, ckpt, tmp_path):
    e = engine(eng, ckpt, tmp_path)
    assert e.predictions_output_path == str(tmp_path / "out") + " (sam2)" and e.category_centroids == {}


def test_load_reads_weights_and_settings(eng, ckpt, tmp_path, user_root):
    e, predictor = loaded(eng, ckpt, tmp_path)
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    assert all(torch.equal(v, saved[k]) for k, v in predictor.model.state_dict().items())
    assert not predictor.model.training
    assert set(e.category_centroids) == {1, 2} and e.target_category_name == "Water"
    assert (e.max_positives, e.negative_balance, e.prompt_protocol_mode) == (4, 2, "pooled")
    assert e.blob_filter_radius == 0.25 and e.blob_filter_mode == "mahalanobis"
    assert e.blob_centroid_cov is None and e.blob_centroids is None and e.blob_knn_threshold is None


def test_legacy_checkpoint_uses_every_positive(eng, tmp_path, user_root):
    from GRIME_AI.ml_core.ml_helpers import DEFAULT_NEGATIVE_BALANCE
    e, _ = loaded(eng, save_checkpoint(tmp_path / "old.torch", prompt_protocol=None), tmp_path)
    assert (e.max_positives, e.negative_balance, e.prompt_protocol_mode) == (None, DEFAULT_NEGATIVE_BALANCE, "legacy")


def test_blob_filter_settings_from_checkpoint(eng, tmp_path, user_root):
    path = save_checkpoint(tmp_path / "c.torch", blob_centroid_mean=[20, 15], blob_centroid_cov=[[4, 0], [0, 4]],
                           blob_filter_n_sigma=3.0, blob_centroids=[[20, 15], [40, 20]], blob_knn_k=2,
                           blob_knn_threshold=6.5, blob_filter_mode="KNN")
    e, _ = loaded(eng, path, tmp_path)
    assert e.blob_filter_mode == "knn" and e.blob_filter_n_sigma == 3.0 and e.blob_knn_k == 2
    assert np.allclose(e.blob_centroid_inv_cov, np.eye(2) / 4) and e.blob_centroids.shape == (2, 2)


def test_unusable_covariance_falls_back(eng, tmp_path, user_root):
    e, _ = loaded(eng, save_checkpoint(tmp_path / "c.torch", blob_centroid_cov=[[1, 1], [1, 1]]), tmp_path)
    assert e.blob_centroid_cov is None and e.blob_centroid_inv_cov is None


def write_site_config(user_root, **cfg):
    settings = user_root / "Settings"
    settings.mkdir(parents=True, exist_ok=True)
    (settings / "site_config.json").write_text(json.dumps(cfg))


@pytest.mark.parametrize("ckpt_radius, cfg, expected", [(None, {"blob_filter_radius": 0.1}, 0.1),
                                                        (0, {"blob_filter_radius": 0.1}, 0.1),
                                                        ("bad", {}, None), (None, {"blob_filter_radius": -1}, None)])
def test_blob_radius_fallbacks(eng, tmp_path, user_root, ckpt_radius, cfg, expected):
    write_site_config(user_root, **cfg)
    e, _ = loaded(eng, save_checkpoint(tmp_path / "c.torch", blob_filter_radius=ckpt_radius), tmp_path)
    default = 50.0 / np.hypot(2000, 1000)
    assert e.blob_filter_radius == pytest.approx(expected if expected is not None else default)


@pytest.mark.parametrize("ckpt_mode, cfg, expected", [(None, {"load_model": {"blob_filter_mode": "Circular"}}, "circular"),
                                                      (None, {"blob_filter_mode": "none"}, "none"),
                                                      ("unknown", {"blob_filter_mode": "sideways"}, "mahalanobis"),
                                                      (None, None, "mahalanobis")])
def test_blob_mode_fallbacks(eng, tmp_path, user_root, ckpt_mode, cfg, expected):
    if cfg is not None:
        write_site_config(user_root, **cfg)
    extra = {"blob_filter_mode": ckpt_mode} if ckpt_mode else {}
    e, _ = loaded(eng, save_checkpoint(tmp_path / "c.torch", **extra), tmp_path)
    assert e.blob_filter_mode == expected


@pytest.mark.parametrize("extra, error, message", [({"model_state_dict": None}, ValueError, "missing 'model_state_dict'"),
                                                   ({"base_model": "segformer"}, ValueError,
                                                    "is a segformer checkpoint, not a SAM2 checkpoint")])
def test_load_refuses_wrong_checkpoints(eng, tmp_path, user_root, extra, error, message):
    with pytest.raises(error, match=message):
        loaded(eng, save_checkpoint(tmp_path / "c.torch", **extra), tmp_path)


def test_load_unreadable_checkpoint(eng, tmp_path, user_root):
    bad = tmp_path / "bad.torch"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):
        loaded(eng, str(bad), tmp_path)


# ----------------------------------------------------------------------------------------------------------------------
# Prompts and prediction
# ----------------------------------------------------------------------------------------------------------------------
def test_predict_with_centroids(eng, ckpt, tmp_path, user_root, monkeypatch):
    e, predictor = loaded(eng, ckpt, tmp_path)
    seen = {}
    real = eng.build_centroid_point_prompts

    def spy(**kw):
        seen.update(kw)
        return real(**kw)
    monkeypatch.setattr(eng, "build_centroid_point_prompts", spy)
    image = np.zeros((H, W, 3), np.uint8)
    mask, score, logits = e.predict_with_centroids(predictor, image, 1)
    assert mask.shape == (H, W) and np.ndim(score) == 0 and logits.shape == (16, 16)
    assert (seen["image_w"], seen["image_h"], seen["max_positives"], seen["negative_balance"]) == (W, H, 4, 2)
    assert e.predict_with_centroids(predictor, image, 9) == (None, None, None)


def test_predict_without_prompts(eng, ckpt, tmp_path, user_root):
    e, predictor = loaded(eng, ckpt, tmp_path)
    mask, score, logits = e.predict_sam2(predictor, np.zeros((H, W, 3), np.uint8), multimask_output=True)
    assert mask.shape == (H, W)


def test_empty_prediction(eng, ckpt, tmp_path, user_root):
    e, _ = loaded(eng, ckpt, tmp_path)
    empty = types.SimpleNamespace(set_image=lambda img: None,
                                  predict=lambda **kw: (np.zeros((0, H, W)), np.array([]), np.zeros((0, 4, 4))))
    assert e.predict_sam2(empty, np.zeros((H, W, 3), np.uint8)) == (None, None, None)
    assert e.predict_with_centroids(empty, np.zeros((H, W, 3), np.uint8), 1) == (None, None, None)


# ----------------------------------------------------------------------------------------------------------------------
# Segmenting a folder
# ----------------------------------------------------------------------------------------------------------------------
def run_folder(e, predictor, tmp_path, **kw):
    return e.run_inference_on_folder(predictor, str(tmp_path / "images"), str(tmp_path / "pred"), False, True,
                                     [WATER], None, **kw)


def test_folder_with_the_stand_in_model(eng, ckpt, tmp_path, user_root):
    make_images(tmp_path / "images")
    e, predictor = loaded(eng, ckpt, tmp_path)
    e.blob_filter_mode = "none"
    result = run_folder(e, predictor, tmp_path)
    assert result["total_images_in_folder"] == 3 and result["images_processed"] == 3
    assert result["images_found"] + result["images_not_found"] == 3 and result["predictor"] is predictor
    coco = json.loads((tmp_path / "pred" / "predictions.json").read_text())
    assert len(coco["images"]) == result["images_found"]


def test_saved_outputs_and_image_order(eng, ckpt, tmp_path, user_root, monkeypatch):
    make_images(tmp_path / "images")
    e, predictor = loaded(eng, ckpt, tmp_path)
    monkeypatch.setattr(e, "predict_with_centroids", fixed_mask(two_blobs()))
    result = e.run_inference_on_folder(predictor, str(tmp_path / "images"), str(tmp_path / "pred"), True, True,
                                       [WATER], None, save_diagnostic_panels=True)
    pred = tmp_path / "pred"
    assert result["images_found"] == 3 and result["target_category_name"] == "Water"
    for base in ("a", "b", "c"):
        assert (pred / f"{base}_overlay.png").is_file() and (pred / f"{base}_mask.png").is_file()
        assert (pred / "probability_maps" / f"{base}_heatmap_jet.png").is_file()
        assert (pred / "panels" / f"{base}_panel.png").is_file()
    assert (pred / "a.jpg").is_file() and (pred / "c.png").is_file()
    coco = json.loads((pred / "predictions.json").read_text())
    assert [os.path.basename(i["file_name"]) for i in coco["images"]] == ["a.jpg", "b.jpg", "c.png"]
    panel = cv2.imread(str(pred / "panels" / "a_panel.png"))
    assert panel.shape == (2 * H, 2 * W, 3)


def test_season_filter_and_cancel(eng, ckpt, tmp_path, user_root, monkeypatch):
    make_images(tmp_path / "images")
    e, predictor = loaded(eng, ckpt, tmp_path)
    monkeypatch.setattr(e, "predict_with_centroids", fixed_mask(two_blobs()))
    assert run_folder(e, predictor, tmp_path, image_filter={"b.jpg"})["images_processed"] == 1
    calls = iter([False, True])
    result = run_folder(e, predictor, tmp_path, cancel_check=lambda: next(calls))
    assert result["cancelled"] and result["images_processed"] == 1


def test_progress_wheel_cancel_and_values(eng, ckpt, tmp_path, user_root, monkeypatch):
    make_images(tmp_path / "images")
    e, predictor = loaded(eng, ckpt, tmp_path)
    monkeypatch.setattr(e, "predict_with_centroids", fixed_mask(two_blobs()))

    class Wheel:
        def __init__(self, cancel_at):
            self.values, self.cancel_at = [], cancel_at

        def setRange(self, lo, hi):
            self.range = (lo, hi)

        def isVisible(self):
            return True

        def setValue(self, v):
            self.values.append(v)

        def wasCanceled(self):
            return len(self.values) > self.cancel_at
    wheel = Wheel(cancel_at=2)
    result = e.run_inference_on_folder(predictor, str(tmp_path / "images"), str(tmp_path / "pred"), False, False,
                                       [WATER], wheel)
    assert wheel.range == (0, 4) and wheel.values == [0, 1, 2] and result["cancelled"]
    assert result["images_processed"] == 2


@pytest.mark.parametrize("mode, extra, kept", [
    ("circular", {}, "near"),
    ("none", {}, "both"),
    ("mahalanobis", {"blob_centroid_mean": [19.5, 14.5], "blob_centroid_cov": [[9, 0], [0, 9]],
                     "blob_filter_n_sigma": 2.5}, "near"),
    ("mahalanobis", {}, "near"),                                     # no distribution: circular instead
    ("knn", {"blob_centroids": [[19.5, 14.5]], "blob_knn_threshold": 5.0}, "near"),
    ("knn", {"blob_centroids": [[19.5, 14.5], [56.5, 41.5]], "blob_knn_threshold": 5.0, "blob_knn_k": 1}, "both"),
    ("knn", {}, "near"),                                             # no centroid model: circular instead
])
def test_blob_filter_modes(eng, tmp_path, user_root, monkeypatch, mode, extra, kept):
    make_images(tmp_path / "images", names=("a.jpg",))
    path = save_checkpoint(tmp_path / "c.torch", blob_filter_mode=mode, blob_filter_radius=0.1, **extra)
    e, predictor = loaded(eng, path, tmp_path)
    monkeypatch.setattr(e, "predict_with_centroids", fixed_mask(two_blobs()))
    run_folder(e, predictor, tmp_path)
    saved = cv2.imread(str(tmp_path / "pred" / "a_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    near, far = saved[10:20, 15:25].all(), saved[38:46, 52:62].any()
    assert (near, far) == ((True, False) if kept == "near" else (True, True))


def test_every_blob_filtered_out(eng, tmp_path, user_root, monkeypatch):
    make_images(tmp_path / "images", names=("a.jpg",))
    e, predictor = loaded(eng, save_checkpoint(tmp_path / "c.torch", blob_filter_mode="circular",
                                              blob_filter_radius=0.01), tmp_path)
    far_only = np.zeros((H, W), np.uint8)
    far_only[38:46, 52:62] = 1
    monkeypatch.setattr(e, "predict_with_centroids", fixed_mask(far_only))
    result = run_folder(e, predictor, tmp_path)
    assert (result["images_found"], result["images_not_found"]) == (0, 1)
    assert not (tmp_path / "pred" / "a_overlay.png").exists()


def test_small_mask_is_resized_and_bad_images_skipped(eng, ckpt, tmp_path, user_root, monkeypatch):
    make_images(tmp_path / "images", names=("a.jpg",))
    (tmp_path / "images" / "broken.jpg").write_bytes(b"not a jpeg")
    e, predictor = loaded(eng, ckpt, tmp_path)
    e.blob_filter_mode = "none"
    small = np.ones((12, 16), np.uint8)
    monkeypatch.setattr(e, "predict_with_centroids", fixed_mask(small))
    result = run_folder(e, predictor, tmp_path)
    assert (result["images_found"], result["images_not_found"], result["images_processed"]) == (1, 0, 1)
    assert result["images_skipped"] == 1
    with open(result["skipped_file"], newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["image", "reason"] and rows[1][0] == "broken.jpg" and "could not be read" in rows[1][1]
    assert cv2.imread(str(tmp_path / "pred" / "a_mask.png"), cv2.IMREAD_GRAYSCALE).shape == (H, W)


def test_no_prediction_is_counted(eng, ckpt, tmp_path, user_root, monkeypatch):
    make_images(tmp_path / "images", names=("a.jpg",))
    e, predictor = loaded(eng, ckpt, tmp_path)
    monkeypatch.setattr(e, "predict_with_centroids", lambda *a, **k: (None, None, None))
    assert run_folder(e, predictor, tmp_path)["images_not_found"] == 1


# ----------------------------------------------------------------------------------------------------------------------
# Whole run, category checks and test mode
# ----------------------------------------------------------------------------------------------------------------------
class Wheel:
    def __init__(self):
        self.closed = False

    def isVisible(self):
        return not self.closed

    def close(self):
        self.closed = True

    def setRange(self, *a):
        pass

    def setValue(self, v):
        pass


@pytest.fixture
def dialogs(eng, monkeypatch):
    shown = []
    monkeypatch.setattr(eng.QMessageBox, "critical", lambda *a: shown.append((a[1], a[2])))
    return shown


@pytest.mark.parametrize("centroids, title, text", [({2: [centroid(1, 1)]}, "Category Not Found in Model",
                                                     "This model was trained on: 'Water'"),
                                                    ({1: [], 2: [centroid(1, 1)]}, "No Training Data for Category",
                                                     "has no centroid data")])
def test_run_checks_the_category(eng, tmp_path, user_root, dialogs, centroids, title, text):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(eng, save_checkpoint(tmp_path / "c.torch", category_centroids=centroids), tmp_path)
    wheel = Wheel()
    assert e.run_sam2_inference(False, True, [WATER], wheel) is None
    assert dialogs[0][0] == title and text in dialogs[0][1] and wheel.closed


def test_run_without_target_name_lists_ids(eng, tmp_path, user_root, dialogs):
    e = engine(eng, save_checkpoint(tmp_path / "c.torch", target_category_name=None,
                                    category_centroids={3: [centroid(1, 1)]}), tmp_path)
    e.run_sam2_inference(False, True, [WATER], None)
    assert "Available category IDs in model: [3]" in dialogs[0][1]


def test_whole_run(eng, ckpt, tmp_path, user_root, dialogs, monkeypatch):
    make_images(tmp_path / "images", names=("a.jpg",))
    e = engine(eng, ckpt, tmp_path)
    monkeypatch.setattr(eng.SAM2InferenceEngine, "predict_with_centroids",
                        lambda self, *a, **k: fixed_mask(two_blobs())(*a, **k))
    result = e.run_sam2_inference(False, True, [WATER], None)
    assert result["images_found"] == 1 and dialogs == []
    assert os.path.isfile(os.path.join(str(tmp_path / "out") + " (sam2)", "a_mask.png"))


def test_test_mode_writes_composites(eng, ckpt, tmp_path, user_root, monkeypatch):
    make_images(tmp_path / "images", names=("a.jpg", "b.jpeg"))
    (tmp_path / "images" / "broken.jpg").write_bytes(b"x")
    e = engine(eng, ckpt, tmp_path)
    e.TEST_MODE = True
    masks = iter([two_blobs(), None, np.ones((12, 16), np.uint8), two_blobs()])

    def predict(self, predictor, image, cid, multimask_output=False):
        m = next(masks)
        return (None, None, None) if m is None else (m, np.float32(0.8), None)
    monkeypatch.setattr(eng.SAM2InferenceEngine, "predict_with_centroids", predict)
    e.run_sam2_inference(True, True, [WATER], Wheel())
    out = str(tmp_path / "out") + " (sam2)"
    assert sorted(f for f in os.listdir(out) if f.endswith("_composite.png")) == ["a_composite.png",
                                                                                 "b_composite.png"]
    assert os.path.isfile(os.path.join(out, "a.jpg")) and os.path.isfile(os.path.join(out, "predictions.json"))


# ----------------------------------------------------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_overlay_label_and_border(eng, ckpt, tmp_path):
    e = engine(eng, ckpt, tmp_path)
    image = np.zeros((H, W, 3), np.uint8)
    path = str(tmp_path / "overlay.png")
    e.show_masks(path, image, two_blobs(), borders=True, category_id=1, category_name="water")
    out = cv2.imread(path)
    assert out.shape == (H, W, 3) and out[38:46, 52:62].any() and not out[40:48, 0:8].any()
    e.show_masks(path, image, np.zeros((H, W), np.uint8), category_id=1, category_name="water")
    assert not cv2.imread(path).any()


def test_flat_probability_map_and_failed_panel(eng, ckpt, tmp_path, capsys):
    e = engine(eng, ckpt, tmp_path)
    e._save_heatmap(np.full((4, 4), 0.5, np.float32), str(tmp_path), "flat")
    assert cv2.imread(str(tmp_path / "probability_maps" / "flat_heatmap_gray.png"), 0).max() == 127
    e._save_panel(np.zeros((4, 4, 3), np.uint8), np.zeros((5, 5)), np.zeros((4, 4)), str(tmp_path), "bad")
    assert "_save_panel failed for bad" in capsys.readouterr().out


def test_outputs_without_probability_map(eng, ckpt, tmp_path, capsys):
    e = engine(eng, ckpt, tmp_path)
    e.predictions_output_path = str(tmp_path)
    e.save_outputs(str(tmp_path / "gone.jpg"), np.zeros((H, W, 3), np.uint8), two_blobs(), None, 0.9,
                   save_masks=False, copy_original_image=True, category_id=1, save_diagnostic_panels=True)
    assert (tmp_path / "panels" / "gone_panel.png").is_file() and not (tmp_path / "gone_mask.png").exists()
    assert "Could not copy original image" in capsys.readouterr().out


def test_matplotlib_helpers(eng, ckpt, tmp_path):
    import matplotlib.pyplot as plt
    e = engine(eng, ckpt, tmp_path)
    fig, ax = plt.subplots()
    try:
        e.show_mask(two_blobs(), ax, category_id=1, category_name="water")
        e.show_points(np.array([[1, 2], [3, 4]]), np.array([1, 0]), ax)
        e.show_box([1, 2, 10, 12], ax)
        assert len(ax.images) == 1 and len(ax.collections) == 2 and len(ax.patches) == 1 and len(ax.texts) == 1
    finally:
        plt.close(fig)

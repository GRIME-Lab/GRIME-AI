#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# cascade_trainer.py

"""
Training for the SegFormer -> SAM2 cascade.

One run trains both models on one train/validation split and writes one
cascade .torch file:

  1. SAM2 trains through SAM2Trainer in the "cascade" prompt mode: each epoch
     the ground-truth mask is degraded to look like a SegFormer prediction and
     the prompts are taken from it (cascade_prompts.py). SAM2Trainer makes the
     split and its manifest.
  2. SegFormer trains through MLModelTraining / SegFormerTrainer with the
     usual SegFormer settings, on exactly the SAM2 training and validation
     images.
  3. The best checkpoint of each is bundled into
     <run folder>/<time>_<site>_<target>_cascade.torch, with the prompt
     settings and the split. Both models always come from the same run.
  4. The cascade segments the validation images exactly as it will at
     segmentation time (CascadeInferenceEngine), and Dice and IoU against the
     ground truth are written to <time>_<site>_<target>_cascade_validation.csv
     and saved in the cascade file. SegFormer alone is scored on the same
     images for comparison. These are the deployment numbers; the SAM2
     validation numbers come from degraded ground-truth masks.
  5. A model card (Markdown and PDF) describing both models, the prompt
     settings and the validation scores is written beside the model file.

Folder layout: <Models>/cascade/<time>_<site>/
                   sam2/        SAM2 checkpoints, graphs, report, split manifest
                   segformer/   SegFormer checkpoints, graphs, report
                   <time>_<site>_<target>_cascade.torch
                   <time>_<site>_<target>_cascade_validation.csv
                   <time>_<site>_<target>_cascade_model_card.md / .pdf

The cascade covers one target category, as SAM2 and SegFormer do.
"""

import copy
import csv
import os
from datetime import datetime

import numpy as np
import torch

from appcore.ml_core.cascade_prompts import prompt_settings_from_config

CASCADE_FORMAT_VERSION = 1

# SegFormer checkpoint keys not needed for inference (optimizer state is large).
_SEGFORMER_TRAINING_ONLY_KEYS = ("optimizer_state_dict", "scaler_state_dict")


class CascadeTrainingError(Exception):
    """Cascade training cannot continue. The message states why in plain terms."""


# ======================================================================================================================
# ======================================================================================================================
# =====     =====     =====     =====     =====    class CascadeTrainer    =====     =====     =====     =====     =====
# ======================================================================================================================
# ======================================================================================================================
class CascadeTrainer:

    def __init__(self, cfg=None, parent_widget=None, site_config: dict = None):
        if site_config is None:
            raise CascadeTrainingError("No site configuration was passed to the cascade trainer.")
        self.cfg = cfg
        self.parent_widget = parent_widget
        self.site_config = copy.deepcopy(site_config)

        self.formatted_time = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.site_name = self.site_config['siteName']

        cats = self.site_config.get("train_model", {}).get("TRAINING_CATEGORIES", [])
        names = [c["label_name"] for c in cats if c.get("label_name")]
        if len(names) != 1:
            raise CascadeTrainingError(
                f"SegFormer -> SAM2 trains one category at a time; {len(names)} are selected "
                f"({', '.join(names) or 'none'}). Select one.")
        self.target_category_name = names[0]

        # Read once and saved in the cascade file; inference uses exactly these.
        self.prompt_settings = prompt_settings_from_config(self.site_config)

        from appcore.recipe_manager.recipe_manager import get_models_root
        self.model_output_folder = os.path.join(get_models_root(), "cascade",
                                                f"{self.formatted_time}_{self.site_name}")
        os.makedirs(self.model_output_folder, exist_ok=True)

        self.sam2_trainer = None
        self.segformer_trainer = None
        self.sam2_checkpoint_path = None
        self.segformer_checkpoint_path = None
        self.cascade_checkpoint_path = None
        self.validation_summary = None
        self.validation_file = None
        self.model_card_path = None

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _folder_annotation_pairs(self):
        """One (image folder, annotation file) pair per folder, as SAM2Trainer reads them."""
        folders, anns = [], []
        for entry in self.site_config.get('Path', []):
            dp = entry.get('directoryPaths', {})
            f, a = dp.get('folders', []), dp.get('annotations', [])
            f = [f] if isinstance(f, str) else list(f)
            a = [a] if isinstance(a, str) else list(a)
            if len(f) != len(a):
                raise CascadeTrainingError(
                    f"A training entry has {len(f)} image folder(s) and {len(a)} annotation file(s); "
                    f"each folder needs its own annotation file.")
            folders += f
            anns += a
        return folders, anns

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def run_training_pipeline(self):
        from appcore.ml_core.sam2_trainer import SAM2Trainer
        from appcore.ml_core.ml_model_training import MLModelTraining
        from appcore.ml_core.coco_segmentation_datasets import MultiCocoTargetDataset

        print(f"[Cascade] Run folder: {self.model_output_folder}")
        print(f"[Cascade] Target: {self.target_category_name}")
        print(f"[Cascade] Prompt settings: {self.prompt_settings}")

        # ---------------- 1. SAM2, cascade prompt mode; makes the split ----------------
        sam2_config = dict(self.site_config, train_prompt_mode="cascade", val_prompt_mode="cascade")
        self.sam2_trainer = SAM2Trainer(self.cfg, parent_widget=self.parent_widget,
                                        site_config=sam2_config,
                                        model_output_folder=os.path.join(self.model_output_folder, "sam2"))
        print("[Cascade] Training SAM2...")
        self.sam2_trainer.run_training_pipeline()

        self.sam2_checkpoint_path = self.sam2_trainer.get_best_checkpoint_path()
        if not self.sam2_checkpoint_path or not os.path.isfile(self.sam2_checkpoint_path):
            raise CascadeTrainingError("SAM2 training saved no checkpoint, so SegFormer was not trained.")
        train_images = list(self.sam2_trainer.train_images)
        val_images = list(self.sam2_trainer.val_images)
        if not train_images or not val_images:
            raise CascadeTrainingError(
                f"The split has {len(train_images)} training and {len(val_images)} validation image(s); "
                f"both need at least one.")

        # ---------------- 2. SegFormer on the same images ----------------
        folders, anns = self._folder_annotation_pairs()

        # Both models must see the same images. Checked before SegFormer trains,
        # so a mismatch costs seconds, not a training run.
        for name, imgs in (("training", train_images), ("validation", val_images)):
            ds = MultiCocoTargetDataset(folders, anns, self.target_category_name, input_size=None,
                                        split="val", include_images=imgs)
            if len(ds) != len(imgs):
                raise CascadeTrainingError(
                    f"SegFormer found {len(ds)} of the {len(imgs)} SAM2 {name} images in the "
                    f"annotation files. Both models must use the same images.")

        mlt = MLModelTraining(self.cfg, parent_widget=self.parent_widget, site_config=self.site_config)
        mlt.formatted_time = self.formatted_time
        mlt.model_output_folder = os.path.join(self.model_output_folder, "segformer")
        os.makedirs(mlt.model_output_folder, exist_ok=True)
        mlt.categories = mlt.build_unique_categories(anns)
        seg_cfg, lora_kwargs = mlt.build_segformer_setup()

        print("[Cascade] Training SegFormer on the SAM2 split...")
        mlt.run_segformer(folders, anns, seg_cfg,
                          split_images={"train": train_images, "val": val_images}, **lora_kwargs)
        self.segformer_trainer = mlt.segformer_trainer

        ranked = getattr(self.segformer_trainer, "best_checkpoints", []) or []
        self.segformer_checkpoint_path = (ranked[0][2] if ranked
                                          else getattr(self.segformer_trainer, "_last_checkpoint_path", None))
        if not self.segformer_checkpoint_path or not os.path.isfile(self.segformer_checkpoint_path):
            raise CascadeTrainingError("SegFormer training saved no checkpoint; no cascade model was written.")

        # ---------------- 3. One cascade file ----------------
        self._write_cascade_checkpoint()
        print(f"[Cascade] Cascade model: {self.cascade_checkpoint_path}")

        # ---------------- 4. Score the cascade on the validation images ----------------
        # The model file is already written; a failure here only loses the scores.
        try:
            self._evaluate_validation()
            self._write_cascade_checkpoint()
        except Exception as e:
            import traceback
            traceback.print_exception(type(e), e, e.__traceback__)
            print(f"[Cascade] WARNING: the cascade model was saved, but it could not be scored on the "
                  f"validation images: {type(e).__name__}: {e}")

        # ---------------- 5. Model card ----------------
        try:
            self._write_model_card()
        except Exception as e:
            print(f"[Cascade] WARNING: the model card could not be written: {type(e).__name__}: {e}")
        return self.cascade_checkpoint_path

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _write_model_card(self):
        """Model card (Markdown and PDF) for the cascade file, beside it in the run folder."""
        from appcore.ml_core.model_card import write_cascade_model_card
        sam2 = torch.load(self.sam2_checkpoint_path, map_location="cpu", weights_only=False)
        seg = torch.load(self.segformer_checkpoint_path, map_location="cpu", weights_only=False)
        sam2.pop("model_state_dict", None)
        seg.pop("model_state_dict", None)
        seg.pop("optimizer_state_dict", None)
        st = self.sam2_trainer
        info = {
            "site_name": self.site_name,
            "formatted_time": self.formatted_time,
            "run_id": f"{self.formatted_time}_{self.site_name}",
            "target_label": self.target_category_name,
            "categories": sam2.get("categories"),
            "prompt_settings": self.prompt_settings,
            "validation": self.validation_summary,
            "validation_file": os.path.basename(self.validation_file) if self.validation_file else None,
            "cascade_file": os.path.basename(self.cascade_checkpoint_path),
            "split_manifest": getattr(st, "split_manifest", None),
            "split_manifest_file": (os.path.basename(st.split_manifest_path)
                                    if getattr(st, "split_manifest_path", None) else None),
            "sam2": sam2,
            "sam2_best_eval": getattr(st, "best_eval", None),
            "segformer": seg,
        }
        path = os.path.join(self.model_output_folder,
                            f"{self.formatted_time}_{self.site_name}_{self.target_category_name}_cascade_model_card.md")
        write_cascade_model_card(path, info)
        self.model_card_path = path

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _dice_iou(pred, gt):
        p, g = pred > 0, gt > 0
        inter = float(np.logical_and(p, g).sum())
        total = float(p.sum() + g.sum())
        union = float(np.logical_or(p, g).sum())
        dice = 1.0 if total == 0 else 2.0 * inter / total
        iou = 1.0 if union == 0 else inter / union
        return dice, iou

    def _evaluate_validation(self):
        """Segment the validation images with the cascade file and score them against the ground truth."""
        from PIL import Image
        from appcore.ml_core import device_utils
        from appcore.ml_core.cascade_inference_engine import CascadeInferenceEngine

        st = self.sam2_trainer
        target_id = next((c["id"] for c in st.categories if c["name"] == self.target_category_name), None)
        if target_id is None:
            raise CascadeTrainingError(f"Category '{self.target_category_name}' is not in the annotations.")

        # Free the training model before loading both models for inference.
        st.sam2_model = None
        device_utils.empty_cache()

        print(f"[Cascade] Scoring the cascade on {len(st.val_images)} validation image(s)...")
        engine = CascadeInferenceEngine(device_utils.get_device(), self.cascade_checkpoint_path, None, None)
        rows = []
        for path in st.val_images:
            res = st.dataset_util.load_true_mask(path, st.annotation_index, mode="binary", target_id=target_id)
            gt = res[0] if isinstance(res, tuple) else res
            if gt.ndim == 3:
                gt = gt[..., 0]
            with Image.open(path) as im:
                img = np.array(im.convert("RGB"))
            r = engine.predict(img)
            seg_d, seg_i = self._dice_iou(r["segformer_mask"], gt)
            cas_d, cas_i = self._dice_iou(r["mask"], gt)
            rows.append([os.path.basename(path), cas_d, cas_i, seg_d, seg_i, r["agreement_iou"]])
        del engine
        device_utils.empty_cache()

        cols = ["cascade_dice", "cascade_iou", "segformer_dice", "segformer_iou", "segformer_final_iou"]
        means = {c: float(np.mean([row[i + 1] for row in rows])) for i, c in enumerate(cols)} if rows else {}
        self.validation_summary = {"images": len(rows), "mean": means,
                                   "note": "Mean of per-image scores on the validation images, "
                                           "segmented as at segmentation time."}

        out = os.path.join(self.model_output_folder,
                           f"{self.formatted_time}_{self.site_name}_{self.target_category_name}_cascade_validation.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["image"] + cols)
            for row in rows:
                wr.writerow([row[0]] + [f"{v:.4f}" for v in row[1:]])
            wr.writerow(["MEAN"] + [f"{means[c]:.4f}" for c in cols])
        print(f"[Cascade] Validation ({len(rows)} images): cascade Dice {means.get('cascade_dice', 0):.4f}, "
              f"IoU {means.get('cascade_iou', 0):.4f} | SegFormer alone Dice {means.get('segformer_dice', 0):.4f}, "
              f"IoU {means.get('segformer_iou', 0):.4f}")
        print(f"[Cascade] Per-image scores: {out}")
        self.validation_file = out

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _write_cascade_checkpoint(self):
        """Bundle the best SAM2 and SegFormer checkpoints of this run into one file."""
        sam2 = torch.load(self.sam2_checkpoint_path, map_location="cpu", weights_only=False)
        seg = torch.load(self.segformer_checkpoint_path, map_location="cpu", weights_only=False)
        for k in _SEGFORMER_TRAINING_ONLY_KEYS:
            seg.pop(k, None)

        for name, ck in (("SAM2", sam2), ("SegFormer", seg)):
            if ck.get("target_category_name") != self.target_category_name:
                raise CascadeTrainingError(
                    f"The {name} checkpoint segments '{ck.get('target_category_name')}', "
                    f"not '{self.target_category_name}'.")

        manifest = getattr(self.sam2_trainer, "split_manifest_path", None)
        cascade = {
            "base_model": "cascade",
            "cascade_format_version": CASCADE_FORMAT_VERSION,
            "run_id": f"{self.formatted_time}_{self.site_name}",
            "creation_UTC": datetime.utcnow().strftime("%Y%m%d_%H%M%S"),
            "site_name": self.site_name,
            "target_category_name": self.target_category_name,
            "categories": sam2.get("categories"),
            "prompt_settings": dict(self.prompt_settings),
            "training_split_manifest": os.path.basename(manifest) if manifest else None,
            "split_manifest": getattr(self.sam2_trainer, "split_manifest", None),
            "validation": self.validation_summary,
            "sam2_checkpoint_file": os.path.basename(self.sam2_checkpoint_path),
            "segformer_checkpoint_file": os.path.basename(self.segformer_checkpoint_path),
            # Complete checkpoints, so each engine reads its own keys
            # (blob filter, LoRA configuration, threshold, ...) as it does now.
            "sam2": sam2,
            "segformer": seg,
        }
        path = os.path.join(self.model_output_folder,
                            f"{self.formatted_time}_{self.site_name}_{self.target_category_name}_cascade.torch")
        tmp = path + ".tmp"
        torch.save(cascade, tmp)
        os.replace(tmp, path)
        self.cascade_checkpoint_path = path

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def get_best_checkpoint_path(self):
        return self.cascade_checkpoint_path

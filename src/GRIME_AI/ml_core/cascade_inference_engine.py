#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 7, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# cascade_inference_engine.py

"""
Segmentation with a SegFormer -> SAM2 cascade model (cascade_trainer.py).

For each image:
  1. SegFormer finds the target (SegFormerInferenceEngine.predict_mask, the
     same decision rule as SegFormer alone).
  2. Point prompts are taken from inside the SegFormer mask
     (cascade_prompts.generate_prompts, no rng: the same points every run).
  3. SAM2 segments from those prompts.
  4. SAM2 regions are kept when enough of each lies inside the SegFormer mask
     (cascade_prompts.keep_regions_inside). This replaces the position-based
     blob filter, so a camera with a different view is handled the same way.
  5. Images where the SegFormer mask and the final mask disagree (IoU below
     cascade_flag_iou) are listed in flagged_images.csv for review.

Every setting comes from the cascade model file, as trained; none can be
changed at segmentation time.
"""

import csv
import os

import cv2
import numpy as np
from PIL import Image

from appcore.ml_core import device_utils
from appcore.ml_core.cascade_prompts import (generate_prompts, keep_regions_inside, mask_iou,
                                             SETTINGS_KEYS, PROMPT_KEYS, FILTER_KEYS)
from appcore.ml_core.ml_helpers import (init_coco_structure, add_coco_entries, save_coco_json,
                                        record_skipped_images)

FLAGGED_IMAGES_FILE = "flagged_images.csv"
VALID_IMAGE_EXTS = ('.jpg', '.jpeg', '.png')

# Prompt marker colours (BGR) for the diagnostic prompt images: blue and orange
# are distinguishable with the common forms of colour blindness.
_POSITIVE_BGR = (255, 128, 0)
_NEGATIVE_BGR = (0, 140, 255)


class CascadeError(Exception):
    """Cascade segmentation cannot continue. The message states why in plain terms."""


# ======================================================================================================================
# ======================================================================================================================
# =====     =====     =====     =====     =====  class CascadeInferenceEngine  =====     =====     =====     =====     =====
# ======================================================================================================================
# ======================================================================================================================
class CascadeInferenceEngine:

    def __init__(self, device, cascade_model, input_dir, output_dir, use_tta=False):
        import torch
        self.device = device
        self.CASCADE_MODEL = cascade_model
        self.segmentation_images_path = input_dir
        self.predictions_output_path = self._output_dir_for(output_dir) if output_dir else None

        if not cascade_model or not os.path.isfile(cascade_model):
            raise CascadeError(f"The SegFormer -> SAM2 model file was not found:\n{cascade_model}")
        try:
            ckpt = torch.load(cascade_model, map_location="cpu", weights_only=False)
        except Exception as e:
            raise CascadeError(f"The SegFormer -> SAM2 model file could not be read:\n{cascade_model}\n\n{e}") from e
        if not isinstance(ckpt, dict) or ckpt.get("base_model") != "cascade":
            found = ckpt.get("base_model") if isinstance(ckpt, dict) else None
            raise CascadeError(f"The selected file is not a SegFormer -> SAM2 model"
                               f"{f' (it is a {found} model)' if found else ''}:\n{cascade_model}")

        self.settings = dict(ckpt.get("prompt_settings") or {})
        missing = [k for k in PROMPT_KEYS + FILTER_KEYS if k not in self.settings]
        if missing:
            raise CascadeError(f"The model file has no value for: {', '.join(missing)}.\n{cascade_model}")
        self.target_category_name = ckpt.get("target_category_name")
        self.categories = ckpt.get("categories") or []
        self.run_id = ckpt.get("run_id")

        print(f"[Cascade] Model: {cascade_model}")
        print(f"[Cascade] Run: {self.run_id} | target: {self.target_category_name}")
        print(f"[Cascade] Settings (from the model file): "
              f"{ {k: self.settings[k] for k in SETTINGS_KEYS if k in self.settings} }")

        # SegFormer and SAM2 load from the checkpoints inside the cascade file,
        # through their own engines, so each reads its own keys as it does alone.
        from appcore.ml_core.segformer_inference_engine import SegFormerInferenceEngine
        from appcore.ml_core.sam2_inference_engine import SAM2InferenceEngine
        self.segformer = SegFormerInferenceEngine(device, cascade_model, input_dir, "",
                                                  use_tta=use_tta, checkpoint=ckpt["segformer"])
        self.sam2 = SAM2InferenceEngine(device=device, model_cfg="sam2.1_hiera_l.yaml",
                                        trained_checkpoint_path=cascade_model,
                                        input_dir=input_dir, output_dir="", checkpoint=ckpt["sam2"])
        self.predictor = self.sam2.load_sam2_model()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _output_dir_for(output_dir):
        return output_dir + " (cascade)"

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def check_category(self, selected_label_categories):
        """Error text when the selected category is not the one this model segments, else None."""
        if not selected_label_categories:
            return None
        first = selected_label_categories[0]
        name = first.get("name") if isinstance(first, dict) else str(first)
        if self.target_category_name and name != self.target_category_name:
            return (f"This SegFormer -> SAM2 model segments '{self.target_category_name}', "
                    f"not '{name}'.\nSelect '{self.target_category_name}' or a different model.")
        return None

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def predict(self, image_rgb):
        """
        Cascade prediction for one RGB image array. Returns a dict:
          segformer_mask, segformer_prob : SegFormer output at image size
          coords, labels                 : prompts given to SAM2 (None when SegFormer found nothing)
          sam2_mask                      : SAM2 output before the overlap filter
          mask                           : final mask (uint8 0/1, image size)
          score, logits                  : SAM2 score and low-resolution logits
          agreement_iou                  : IoU of segformer_mask and mask
        """
        h, w = image_rgb.shape[:2]
        seg_mask, seg_prob = self.segformer.predict_mask(image_rgb)
        out = {"segformer_mask": seg_mask, "segformer_prob": seg_prob, "coords": None, "labels": None,
               "sam2_mask": None, "mask": np.zeros((h, w), np.uint8), "score": None, "logits": None}

        coords, labels = generate_prompts(seg_mask, self.settings)
        if coords is not None:
            self.predictor.set_image(image_rgb)
            masks, scores, logits = self.predictor.predict(
                point_coords=coords, point_labels=labels, multimask_output=False)
            if len(scores):
                sam2_mask = np.asarray(masks[0]).astype(np.uint8)
                if sam2_mask.shape != (h, w):
                    sam2_mask = cv2.resize(sam2_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                out.update(coords=coords, labels=labels, sam2_mask=sam2_mask,
                           score=float(np.asarray(scores[0]).flat[0]), logits=logits[0],
                           mask=keep_regions_inside(sam2_mask, seg_mask,
                                                    self.settings["cascade_min_overlap_fraction"]))
        out["agreement_iou"] = mask_iou(seg_mask, out["mask"])
        return out

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def segment_file(self, image_path, output_dir, category_id, category_name,
                     save_masks=True, copy_original_image=True,
                     save_probability_maps=True, save_diagnostic_panels=False):
        """
        Segment one image file and write its outputs to output_dir (same files as
        SAM2: overlay, mask, probability maps, panels). Diagnostic panels also add
        a prompts/ image showing the points given to SAM2. Returns predict()'s dict
        plus image_array. Raises OSError when the image cannot be read.
        """
        with Image.open(image_path) as _img:
            pil_image = _img.convert("RGB")
        image_rgb = np.array(pil_image)
        result = self.predict(image_rgb)
        result["image_array"] = image_rgb
        if not result["mask"].any():
            return result

        h, w = image_rgb.shape[:2]
        prob_map = None
        if result["logits"] is not None:
            prob_map = cv2.resize(np.asarray(result["logits"], dtype=np.float32), (w, h),
                                  interpolation=cv2.INTER_LINEAR)

        # SAM2's own writer, pointed at this run's folder, so files match SAM2 alone.
        self.sam2.predictions_output_path = output_dir
        self.sam2.save_outputs(image_path, pil_image, result["mask"], prob_map, result["score"], save_masks,
                               copy_original_image, category_id, category_name=category_name,
                               display_label=getattr(self.sam2, "DISPLAY_LABELS", True),
                               save_probability_maps=save_probability_maps,
                               save_diagnostic_panels=save_diagnostic_panels)
        if save_diagnostic_panels and result["coords"] is not None:
            self._save_prompt_image(image_rgb, result, output_dir, image_path)
        return result

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _save_prompt_image(self, image_rgb, result, output_dir, image_path):
        """SegFormer mask outline and the SAM2 prompts drawn on the image."""
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        contours, _ = cv2.findContours(result["segformer_mask"].astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr, contours, -1, (255, 255, 255), 2)
        r = max(4, int(round(0.006 * max(bgr.shape[:2]))))     # marker size scales with the image
        for (x, y), lab in zip(result["coords"], result["labels"]):
            p = (int(round(x)), int(round(y)))
            if lab == 1:
                cv2.circle(bgr, p, r, _POSITIVE_BGR, -1)
                cv2.circle(bgr, p, r, (0, 0, 0), 1)
            else:
                cv2.drawMarker(bgr, p, _NEGATIVE_BGR, cv2.MARKER_TILTED_CROSS, 2 * r, 3)
        folder = os.path.join(output_dir, "prompts")
        os.makedirs(folder, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        cv2.imwrite(os.path.join(folder, f"{base}_prompts.png"), bgr)

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def run_inference_on_folder(self, input_dir, output_dir, copy_original_image, save_masks,
                                selected_label_categories, progressBar,
                                save_probability_maps=True, save_diagnostic_panels=False,
                                image_filter=None, cancel_check=None):
        """Segment every image in input_dir. Returns the same stats dict as the other engines."""
        out_dir = self._output_dir_for(output_dir)
        self.predictions_output_path = out_dir
        os.makedirs(out_dir, exist_ok=True)

        images_list = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(VALID_IMAGE_EXTS))
        if image_filter is not None:
            images_list = [f for f in images_list if f in image_filter]
        if progressBar is not None:
            progressBar.setRange(0, len(images_list) + 1)

        category = selected_label_categories[0] if selected_label_categories else {}
        category_id = category.get("id") if isinstance(category, dict) else None
        category_name = (category.get("name") if isinstance(category, dict) else None) \
            or self.target_category_name or "unknown"

        coco_data = init_coco_structure(selected_label_categories)
        image_id = annotation_id = 1
        found = not_found = processed = 0
        skipped, flagged = [], []
        cancelled = False
        flag_iou = float(self.settings["cascade_flag_iou"])

        for idx, name in enumerate(images_list):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            if progressBar is not None and progressBar.isVisible():
                progressBar.setValue(idx)
            path = os.path.join(input_dir, name)
            try:
                result = self.segment_file(path, out_dir, category_id, category_name,
                                           save_masks=save_masks, copy_original_image=copy_original_image,
                                           save_probability_maps=save_probability_maps,
                                           save_diagnostic_panels=save_diagnostic_panels)
            except OSError as e:
                print(f"[Cascade] Skipped {name}: could not be read ({e})")
                skipped.append((name, f"could not be read: {e}"))
                continue

            processed += 1
            if result["agreement_iou"] < flag_iou:
                flagged.append((name, f"{result['agreement_iou']:.4f}",
                                int(result["segformer_mask"].sum()), int(result["mask"].sum())))
            if result["mask"].any():
                found += 1
                add_coco_entries(coco_data, path, result["mask"], result["image_array"], image_id, annotation_id)
                image_id += 1
                annotation_id += 1
            else:
                not_found += 1

        device_utils.empty_cache(self.device)
        if processed:
            save_coco_json(coco_data, out_dir)
        skipped_file = record_skipped_images(out_dir, skipped)
        flagged_file = self._record_flagged(out_dir, flagged, flag_iou)

        return {
            "predictor": self.predictor,
            "cancelled": cancelled,
            "target_category_name": category_name,
            "total_images_in_folder": len(images_list),
            "images_processed": processed,
            "images_found": found,
            "images_not_found": not_found,
            "images_skipped": len(skipped),
            "skipped_file": skipped_file,
            "images_flagged": len(flagged),
            "flagged_file": flagged_file,
            "output_dir": out_dir,
        }

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _record_flagged(output_dir, flagged, flag_iou):
        """List images whose SegFormer and final masks agree below flag_iou. Removes an old list when none."""
        path = os.path.join(output_dir, FLAGGED_IMAGES_FILE)
        try:
            if not flagged:
                if os.path.exists(path):
                    os.remove(path)
                return None
            with open(path, "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(["image", f"segformer_final_iou (flagged below {flag_iou})",
                             "segformer_pixels", "final_pixels"])
                wr.writerows(flagged)
            print(f"[Cascade] {len(flagged)} flagged image(s) listed in {path}")
            return path
        except OSError as e:
            print(f"[Cascade] Could not write the list of flagged images {path}: {e}")
            return None

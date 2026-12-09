#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Mar 6, 2022
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# MLImageSegmentation.py

import os
from pathlib import Path
import sys
import json
import shutil
import importlib.util

import numpy as np
import torch
from PIL import Image
from PyQt5.QtWidgets import QMessageBox

from omegaconf import OmegaConf, DictConfig

# Project imports
from appcore.QProgressWheel import QProgressWheel
from appcore.App_QMessageBox import App_QMessageBox
from appcore.Save_Utils import Save_Utils

# Engines
from appcore.ml_core.sam2_inference_engine import SAM2InferenceEngine
from appcore.ml_core.segformer_inference_engine import SegFormerInferenceEngine
from appcore.ml_core.segformer_errors import SegFormerError
from appcore.ml_core.yolo_inference_engine import YOLOInferenceEngine
from appcore.ml_core.ml_helpers import add_coco_entries
from appcore.ml_core import device_utils
from ..app_identity import APP_DISPLAY_NAME


# ======================================================================================================================
# ======================================================================================================================
# ===   ===   ===   ===   ===   ===   ===       class MLImageSegmentation        ===   ===   ===   ===   ===   ===   ===
# ======================================================================================================================
# ======================================================================================================================
class MLImageSegmentation:
    def __init__(self, cfg: DictConfig = None, parent_widget=None):
        self.className = "MLImageSegmentation"
        self.progress_bar_closed = False
        self.parent_widget = parent_widget

        # Load config (same as before)
        if cfg is None or "load_model" not in cfg:
            settings_folder = os.path.normpath(Save_Utils().get_settings_folder())
            CONFIG_FILENAME = "site_config.json"
            config_file = os.path.normpath(os.path.join(settings_folder, CONFIG_FILENAME))
            with open(config_file, 'r') as file:
                self.config = json.load(file).get("load_model", {})
        else:
            self.config = OmegaConf.to_container(cfg.load_model, resolve=True)

        main_dir = os.path.dirname(importlib.util.find_spec('sam2').origin)
        self.SAM2_CHECKPOINT = os.path.normpath(os.path.join(main_dir, self.config.get("SAM2_CHECKPOINT", "")))
        self.MODEL_CFG = os.path.normpath(self.config.get("MODEL_CFG", ""))

        self.segmentation_images_path = os.path.normpath(self.config.get("segmentation_images_path", ""))
        self.predictions_output_path = os.path.normpath(self.config.get("predictions_output_path", ""))

        # Multi-folder support: list of {"path": str, "recursive": bool} — each entry is already a flat folder
        self.segmentation_image_folders = self.config.get("segmentation_image_folders", [])
        if not self.segmentation_image_folders and self.segmentation_images_path:
            # Fall back to single-folder mode for backwards compatibility
            self.segmentation_image_folders = [{"path": self.segmentation_images_path, "recursive": False}]

        self.SAM2_MODEL = os.path.normpath(self.config.get("SAM2_MODEL", ""))
        self.SAM3_MODEL = os.path.normpath(self.config.get("SAM3_MODEL", ""))
        self.SEGFORMER_MODEL = os.path.normpath(self.config.get("SEGFORMER_MODEL", ""))
        self.YOLO_MODEL = os.path.normpath(self.config.get("YOLO_MODEL", ""))
        self.CASCADE_MODEL = os.path.normpath(self.config.get("CASCADE_MODEL", ""))

        if self.SAM2_CHECKPOINT == "" or self.MODEL_CFG == "" or self.segmentation_images_path == "" or self.predictions_output_path == "" or (self.SAM2_MODEL == "" and self.SEGFORMER_MODEL == ""):
            print("ERROR: Configuration file missing items.")

        self._check_for_required_files()

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _check_for_required_files(self, mode=None):
        """
        Checks the input directory and, when a mode is given, the model file for
        that mode. Called without a mode at construction (the mode is not known
        yet) and with the mode by ML_Segmentation_Dispatcher.
        """
        nError = 0
        paths_to_check = [("Input directory", self.segmentation_images_path)]
        model_attr = {"sam2": "SAM2_MODEL", "segformer": "SEGFORMER_MODEL",
                      "yolo": "YOLO_MODEL", "cascade": "CASCADE_MODEL"}.get(str(mode).lower()) if mode else None
        if model_attr:
            paths_to_check.append(("Trained model file", getattr(self, model_attr, "")))

        # os.path.normpath("") is ".", which exists, so an unset path is reported as missing.
        unset = os.path.normpath("")
        self.missing_items = [(name, path) for name, path in paths_to_check
                              if not path or path == unset or not os.path.exists(path)]
        if self.missing_items:
            nError = -1
            self.show_missing_files_dialog(self.missing_items)
        return nError

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _abort_segformer(self, progressBar, error):
        """Close the progress wheel, report why SegFormer segmentation stopped, and release GPU memory."""
        try:
            if progressBar is not None and progressBar.isVisible():
                progressBar.close()
        except Exception:
            pass
        if isinstance(error, SegFormerError):
            msg = f"SegFormer segmentation stopped.\n\n{error}"
        else:
            import traceback
            traceback.print_exception(type(error), error, error.__traceback__)
            msg = (f"SegFormer segmentation stopped because of an unexpected error.\n\n"
                   f"{type(error).__name__}: {error}")
        print(f"[{self.className}] {msg}")
        device_utils.empty_cache()
        QMessageBox.critical(None, "SegFormer Segmentation Error", msg)

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _abort_cascade(self, progressBar, error):
        """Close the progress wheel, report why SegFormer -> SAM2 segmentation stopped, and release GPU memory."""
        try:
            if progressBar is not None and progressBar.isVisible():
                progressBar.close()
        except Exception:
            pass
        import traceback
        traceback.print_exception(type(error), error, error.__traceback__)
        msg = f"SegFormer -> SAM2 segmentation stopped.\n\n{error}"
        print(f"[{self.className}] {msg}")
        device_utils.empty_cache()
        QMessageBox.critical(None, "SegFormer -> SAM2 Segmentation Error", msg)

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def show_missing_files_dialog(self, missing_items):
        lines = [f"{name}: {path}" for name, path in missing_items]
        full_msg = "The following files or directories are missing or have been moved:\n\n" + "\n".join(lines) + "\n"
        msgBox = App_QMessageBox('Model Configuration Error', full_msg, QMessageBox.Close, icon=QMessageBox.Critical)
        msgBox.displayMsgBox()

    # ------------------------------------------------------------------------------------------------------------------
    #
    # ------------------------------------------------------------------------------------------------------------------
    def ML_Segmentation_Dispatcher(self, copy_original_image, save_masks, selected_label_categories, mode="segformer",
                                    save_probability_maps=True, save_diagnostic_panels=False,
                                    use_tta=False):
        if self.missing_items:
            return
        # Checked before the progress wheel opens, so an unknown mode cannot leave it open.
        if str(mode).lower() not in ("sam2", "segformer", "yolo", "maskrcnn", "cascade"):
            raise ValueError(f"Unknown mode: {mode}")
        if self._check_for_required_files(mode) != 0:
            return

        self.progress_bar_closed = False

        device = device_utils.get_device()

        self.num_classes = len(selected_label_categories) + 1  # +1 for background

        # Compute common root once for output mirroring
        all_paths = [os.path.normpath(e["path"]) for e in self.segmentation_image_folders]
        common_root = os.path.commonpath(all_paths) if len(all_paths) > 1 else os.path.dirname(all_paths[0])

        # Accumulated stats across all folders
        total_found = 0
        total_not_found = 0
        total_processed = 0
        total_skipped = 0
        total_flagged = 0       # SegFormer -> SAM2 only: images whose two masks disagree
        target_category_name = "unknown"
        final_predictor = None
        user_cancelled = False
        segmented_folders = []    # (input_dir, output_dir, image_filter) for the ROI feature pass

        # Single progress bar for the entire run
        self.progress_bar_closed = False
        progressBar = QProgressWheel(
            title="Segmenting images...", total=1,
            on_close=lambda: setattr(self, "progress_bar_closed", True),
            parent=self.parent_widget
        )

        # Load model once before the loop
        engine = None
        predictor = None
        if mode.lower() == "sam2":
            engine = SAM2InferenceEngine(
                device=device,
                model_cfg="sam2.1_hiera_l.yaml",
                trained_checkpoint_path=self.SAM2_MODEL,
                input_dir=self.segmentation_images_path,
                output_dir=self.predictions_output_path
            )
            # Validate categories before starting
            predictor = engine.load_sam2_model()
            if not self._validate_sam2_categories(engine, selected_label_categories, progressBar):
                return None

        elif mode.lower() == "segformer":
            # Load the model once for all folders.
            try:
                engine = SegFormerInferenceEngine(
                    device,
                    self.SEGFORMER_MODEL,
                    self.segmentation_images_path,
                    self.predictions_output_path,
                    class_index=1,   # target = class 1 in the binary (background + target) model
                    use_tta=use_tta,
                )
            except Exception as e:
                self._abort_segformer(progressBar, e)
                return None

        elif mode.lower() == "cascade":
            # SegFormer -> SAM2: both models load once from the cascade file.
            try:
                from appcore.ml_core.cascade_inference_engine import CascadeInferenceEngine
                engine = CascadeInferenceEngine(device, self.CASCADE_MODEL,
                                                self.segmentation_images_path,
                                                self.predictions_output_path, use_tta=use_tta)
                problem = engine.check_category(selected_label_categories)
                if problem:
                    raise ValueError(problem)
            except Exception as e:
                self._abort_cascade(progressBar, e)
                return None

        # ── Season filter ─────────────────────────────────────────────────────
        segment_seasons      = self.config.get("segment_seasons", [])
        season_filter_active = bool(segment_seasons)
        if season_filter_active:
            try:
                from appcore.ml_core.seasonal_only import filter_seasons_only
                print(f"[MLImageSegmentation] Season filter active: "
                      f"{', '.join(segment_seasons)} (Meteorological) — only these seasons will be segmented.")
            except ImportError:
                print("[MLImageSegmentation] WARNING: seasonal_only not available; "
                      "season filter disabled.")
                season_filter_active = False

        for folder_entry in self.segmentation_image_folders:
            input_dir = os.path.normpath(folder_entry["path"])
            if not os.path.isdir(input_dir):
                print(f"[MLImageSegmentation] Skipping missing folder: {input_dir}")
                continue

            # Mirror subfolder structure under predictions_output_path
            # Use the folder's own name as the subdirectory under predictions_output_path.
            # This avoids broken paths from relpath when the output folder is unrelated
            # to the input folders (user-specified output location).
            if len(self.segmentation_image_folders) == 1:
                output_dir = self.predictions_output_path
            else:
                output_dir = os.path.normpath(
                    os.path.join(self.predictions_output_path, Path(input_dir).name)
                )

            print(f"[MLImageSegmentation] Segmenting: {input_dir}")
            print(f"[MLImageSegmentation] Output:     {output_dir}")

            # Build filtered image list if season filter is active
            image_filter = None
            if season_filter_active:
                VALID_EXTS = {'.jpg', '.jpeg', '.png'}
                all_files = [f for f in os.listdir(input_dir)
                             if os.path.splitext(f)[1].lower() in VALID_EXTS]
                kept, excluded = filter_seasons_only(all_files, segment_seasons, "Meteorological")
                image_filter = set(kept)
                print(f"[MLImageSegmentation] Season filter: {len(kept)} images kept "
                      f"({', '.join(segment_seasons)}), {len(excluded)} excluded")

            result = None
            segmented_folders.append((input_dir, output_dir, image_filter))

            if mode.lower() == "sam2":
                result = engine.run_inference_on_folder(
                    predictor, input_dir, output_dir,
                    copy_original_image, save_masks, selected_label_categories, progressBar,
                    save_probability_maps=save_probability_maps,
                    save_diagnostic_panels=save_diagnostic_panels,
                    image_filter=image_filter,
                    cancel_check=lambda: self.progress_bar_closed,
                )

            elif mode.lower() == "segformer":
                try:
                    result = engine.run_segformer_inference(
                        copy_original_image, save_masks, selected_label_categories, progressBar,
                        save_probability_maps=save_probability_maps,
                        save_diagnostic_panels=save_diagnostic_panels,
                        image_filter=image_filter,
                        input_dir=input_dir,
                        output_dir=output_dir,
                        cancel_check=lambda: self.progress_bar_closed,
                    )
                except Exception as e:
                    del engine
                    self._abort_segformer(progressBar, e)
                    return None
                # The engine writes to its own folder; record it for the ROI feature pass.
                segmented_folders[-1] = (input_dir, result["output_dir"], image_filter)

            elif mode.lower() == "cascade":
                try:
                    result = engine.run_inference_on_folder(
                        input_dir, output_dir,
                        copy_original_image, save_masks, selected_label_categories, progressBar,
                        save_probability_maps=save_probability_maps,
                        save_diagnostic_panels=save_diagnostic_panels,
                        image_filter=image_filter,
                        cancel_check=lambda: self.progress_bar_closed,
                    )
                except Exception as e:
                    del engine
                    self._abort_cascade(progressBar, e)
                    return None
                total_flagged += result.get("images_flagged", 0)

            elif mode.lower() == "yolo":
                if importlib.util.find_spec("ultralytics") is None:
                    QMessageBox.critical(
                        None,
                        "ultralytics Not Installed",
                        "The ultralytics package is required for YOLOv11-seg inference "
                        "but is not installed in this environment.\n\n"
                        "Install it with:\n"
                        "  pip install ultralytics\n\n"
                        f"All other {APP_DISPLAY_NAME} features remain available."
                    )
                    try:
                        progressBar.close()
                    except Exception:
                        pass
                    return
                engine = YOLOInferenceEngine(
                    device=device,
                    yolo_model_path=self.YOLO_MODEL,
                    input_dir=input_dir,
                    output_dir=output_dir,
                )
                result = engine.run_yolo_inference(
                    copy_original_image, save_masks, selected_label_categories, progressBar,
                    cancel_check=lambda: self.progress_bar_closed,
                )

            elif mode.lower() == "maskrcnn":
                final_predictor = self.load_maskrcnn_model(device, selected_label_categories)
                continue

            else:
                raise ValueError(f"Unknown mode: {mode}")

            # Engines that write to their own folder report it; the ROI feature
            # pass reads the masks from there.
            if isinstance(result, dict) and result.get("output_dir"):
                segmented_folders[-1] = (input_dir, result["output_dir"], image_filter)

            # Accumulate stats from this folder
            if isinstance(result, dict):
                final_predictor = result.get("predictor")
                total_found += result.get("images_found", 0)
                total_not_found += result.get("images_not_found", 0)
                total_processed += result.get("images_processed", 0)
                total_skipped += result.get("images_skipped", 0)
                target_category_name = result.get("target_category_name", target_category_name)
                if result.get("cancelled"):
                    user_cancelled = True
            else:
                final_predictor = result

            # Print GPU memory usage after each folder
            _mem = device_utils.memory_mb(device)
            if _mem is not None:
                allocated, reserved = _mem
                print(f"[GPU Memory] After '{os.path.basename(input_dir)}': "
                      f"allocated={allocated:.1f} MB, reserved={reserved:.1f} MB")
            else:
                print(f"[GPU Memory] No GPU available — running on CPU")

            # Stop if user closed the progress bar
            if self.progress_bar_closed:
                user_cancelled = True
                break

        # Final cleanup — model loaded once, released once
        try:
            del predictor
        except Exception:
            pass
        try:
            del engine
        except Exception:
            pass
        device_utils.empty_cache(device)
        device_utils.synchronize(device)

        # Close progress bar
        try:
            if progressBar is not None and progressBar.isVisible():
                progressBar.close()
        except Exception:
            pass

        # ROI feature export: a second pass over the saved image/mask pairs, after
        # segmentation has finished and the model has been released.
        feature_export_note = ""
        if self.config.get("export_roi_features", False) and total_processed > 0:
            feature_export_note = self._export_roi_features(segmented_folders, save_masks, user_cancelled)

        # Images that could not be read were skipped; each output folder lists them.
        skipped_note = ""
        if total_skipped:
            from appcore.ml_core.ml_helpers import SKIPPED_IMAGES_FILE
            skipped_note = (f"\n\n{total_skipped} image(s) could not be read and were skipped. "
                            f"They are listed in {SKIPPED_IMAGES_FILE} in the output folder.")

        if total_flagged:
            from appcore.ml_core.cascade_inference_engine import FLAGGED_IMAGES_FILE
            skipped_note += (f"\n\n{total_flagged} image(s) where SegFormer and the final mask disagree "
                             f"are listed in {FLAGGED_IMAGES_FILE} in the output folder for review.")

        # Show one combined summary dialog
        if user_cancelled:
            QMessageBox.warning(
                None, "Inference Cancelled",
                f"Segmentation was cancelled by user.\n\n"
                f"Results for '{target_category_name}':\n"
                f"- Images processed: {total_processed}\n"
                f"- Category found in: {total_found} images\n"
                f"- Category not found in: {total_not_found} images"
                + skipped_note
            )
        elif total_processed == 0:
            QMessageBox.warning(None, "No Images Processed",
                                ("No images were found in the selected folders." if not total_skipped
                                 else "No image could be segmented.") + skipped_note)
        elif total_not_found == 0 and total_found == total_processed:
            QMessageBox.information(
                None, "Inference Complete",
                f"Category '{target_category_name}' was found in all {total_processed} images."
                + skipped_note
            )
        elif total_found == 0:
            QMessageBox.warning(
                None, "No Segmentations Found",
                f"Category '{target_category_name}' was not found in any of the {total_processed} images processed."
                + skipped_note
            )
        else:
            QMessageBox.information(
                None, "Inference Complete",
                f"Segmentation results for '{target_category_name}':\n\n"
                f"- Category found in: {total_found} images\n"
                f"- Category not found in: {total_not_found} images\n"
                f"- Total processed: {total_processed} images"
                + skipped_note
            )

        if feature_export_note:
            QMessageBox.information(None, "ROI Feature Export", feature_export_note)

        return final_predictor

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _export_roi_features(self, segmented_folders, save_masks, user_cancelled):
        """
        Second pass after segmentation: extract ROI features for every segmented image
        and its saved mask into <run date/time>_roi_features.csv (and .xlsx) in the
        roi_features subfolder of the predictions folder, beside the panels and
        probability map subfolders. Returns a message for the user.
        """
        from appcore.dialogs.ML_image_processing.roi_feature_extraction import (
            export_datasets, segmentation_pairs, load_settings, run_prefix, ROI_FEATURES_FOLDER_NAME)

        if not save_masks:
            return "ROI features were not exported because predicted masks were not saved."

        settings = load_settings()
        datasets = []
        for input_dir, output_dir, image_filter in segmented_folders:
            # Engines write masks to the folder's output dir; some write to the
            # predictions root instead, so both are searched.
            search = [d for d in (output_dir, self.predictions_output_path) if os.path.isdir(d)]
            if not search:
                continue
            # After a cancelled run, only the images that were segmented are listed.
            pairs = segmentation_pairs(input_dir, search, image_filter,
                                       include_missing=not user_cancelled)
            if pairs:
                # Each dataset carries its own sensor data in its sister data folder.
                datasets.append((pairs, self._sensor_file_for(input_dir, settings)))

        if not datasets:
            return "ROI features were not exported: no segmented images were found."

        # One file for the whole run, in the roi_features subfolder of the predictions
        # folder. With several input folders, each has its own predictions subfolder,
        # so the file goes in the folder they share.
        prediction_dirs = [os.path.normpath(d) for _, d, _ in segmented_folders]
        features_folder = os.path.join(os.path.commonpath(prediction_dirs), ROI_FEATURES_FOLDER_NAME)

        # The sensor analysis report stays in the root of the first dataset (the
        # folder holding its images and data folders).
        output_folder = os.path.dirname(os.path.normpath(segmented_folders[0][0]))
        total_pairs = sum(len(pairs) for pairs, _ in datasets)

        self.progress_bar_closed = False
        progressBar = QProgressWheel(
            title="Extracting ROI features...", total=total_pairs,
            on_close=lambda: setattr(self, "progress_bar_closed", True),
            parent=self.parent_widget
        )
        try:
            result = export_datasets(
                datasets, features_folder, settings, prefix=run_prefix(),
                progress_callback=lambda done, total: progressBar.setValue(done),
                cancel_callback=lambda: self.progress_bar_closed)
        except Exception as e:
            return f"ROI feature export failed:\n{e}"
        finally:
            try:
                progressBar.close()
            except Exception:
                pass

        analysis_path = self._write_sensor_analysis(result, output_folder, run_prefix())

        msg = (f"ROI features written to:\n{result['csv_path']}"
               + (f"\n{result['xlsx_path']}" if result["xlsx_path"] else "")
               + (f"\nSensor analysis report:\n{analysis_path}" if analysis_path else "")
               + f"\n\nImages exported: {result['rows_ok']}")
        if result["rows_failed"]:
            msg += f"\nImages that could not be analyzed: {result['rows_failed']} (see the Status column)"
        if result["cancelled"]:
            msg += "\nFeature export was stopped before all images were processed."
        return msg

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _sensor_file_for(self, input_dir, settings):
        """
        The NWIS file for one segmented folder, or None. Auto-detect uses the data
        folder beside the images and asks only when several files are there; with
        auto-detect off, the file from the sensor options is used for every folder.
        """
        from appcore.dialogs.ML_image_processing.roi_feature_extraction import (
            sister_data_folder, sensor_files_in)

        if not settings["sensor"]["enabled"]:
            return None
        if not settings["sensor"]["auto_detect"]:
            path = settings["sensor"]["sensor_file"]
            return path if path and os.path.isfile(path) else None

        folder = sister_data_folder(input_dir)
        files = sensor_files_in(folder)
        if not files:
            # The user asked for correlation, so ask where the sensor file is
            # rather than exporting without it. Cancel skips this folder.
            from PyQt5.QtWidgets import QFileDialog
            print(f"[{self.className}] No sensor data folder for {input_dir}; asking the user.")
            path, _ = QFileDialog.getOpenFileName(
                self.parent_widget,
                f"Select the NWIS sensor file for {os.path.basename(os.path.normpath(input_dir))}",
                input_dir, "NWIS sensor data (*.txt *.csv);;All files (*.*)")
            return path or None
        if len(files) == 1:
            return files[0]

        from appcore.dialogs.ML_image_processing.SensorDataOptionsDlg import SensorFileChooserDlg
        chooser = SensorFileChooserDlg(self.parent_widget, files, folder)
        return chooser.selected_file() if chooser.exec_() else None

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _write_sensor_analysis(self, result, output_folder, prefix):
        """Sensor-vs-ROI report for the combined table, when sensor columns are present."""
        if not result.get("sensor_columns") or "dataframe" not in result:
            return None
        try:
            from appcore.SensorROIAnalysis import SensorROIAnalysis
            xlsx_path = os.path.join(output_folder, f"{prefix}_sensor_analysis.xlsx")
            png_dir = os.path.join(output_folder, f"{prefix}_figures")
            SensorROIAnalysis().write_report(result["dataframe"], xlsx_path, png_dir=png_dir)
            return xlsx_path
        except Exception as e:
            print(f"[{self.className}] Could not write the sensor analysis report: {e}")
            return None

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def _validate_sam2_categories(self, engine, selected_label_categories, progressBar):
        """
        Validate that the requested category exists in the loaded model.
        Returns True if valid, False if not (and closes progress bar + shows dialog).
        Extracted from run_sam2_inference to avoid repeating per-folder.
        """
        if engine.TEST_MODE or not selected_label_categories:
            return True
        requested_category = selected_label_categories[0]
        requested_id = requested_category.get("id")
        requested_name = requested_category.get("name", "unknown")
        if int(requested_id) not in engine.category_centroids:
            try:
                if progressBar is not None and progressBar.isVisible():
                    progressBar.close()
            except Exception:
                pass
            available_msg = (f"This model was trained on: '{engine.target_category_name}'"
                             if engine.target_category_name
                             else f"Available category IDs: {list(engine.category_centroids.keys())}")
            QMessageBox.critical(None, "Category Not Found in Model",
                                 f"Category '{requested_name}' (ID: {requested_id}) not found in model.\n\n"
                                 f"{available_msg}")
            return False
        if not engine.category_centroids.get(int(requested_id)):
            try:
                if progressBar is not None and progressBar.isVisible():
                    progressBar.close()
            except Exception:
                pass
            QMessageBox.critical(None, "No Training Data for Category",
                                 f"Category '{requested_name}' has no centroid data in this model.")
            return False
        return True

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    def process_image(self, image_path, predictor, mode, device, save_masks, copy_original_image, coco_data, image_id,
                      annotation_id, category_id):
        pil_image = Image.open(image_path).convert("RGB")
        image_array = np.array(pil_image)

        if mode.lower() == "sam2":
            mask, score = predictor.predict_sam2(predictor, image_array)
        elif mode.lower() == "segformer":
            from torchvision import transforms as T
            normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
            to_tensor = T.ToTensor()
            x = to_tensor(pil_image.resize((512, 512)))
            x = normalize(x).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = predictor(pixel_values=x).logits
            probs = torch.softmax(logits, dim=1)
            water_prob = probs[0, 1]
            mask = (water_prob > 0.2).cpu().numpy().astype(np.uint8)
            score = float(water_prob.mean().item())
        elif mode.lower() == "maskrcnn":
            mask, score = self.predict_maskrcnn(predictor, pil_image, device)
        else:
            pass

        if mask is None:
            return None, None

        if mode.lower() == "segformer":
            if copy_original_image:
                shutil.copy(image_path, os.path.join(self.predictions_output_path, os.path.basename(image_path)))
            add_coco_entries(coco_data, image_path, mask, image_array, image_id, annotation_id)
        else:
            predictor.save_outputs(image_path, pil_image, mask, score, save_masks, copy_original_image, category_id)
            add_coco_entries(coco_data, image_path, mask, image_array, image_id, annotation_id)

        return image_id + 1, annotation_id + 1

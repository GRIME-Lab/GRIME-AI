#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Mar 6, 2022
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# !/usr/bin/env python3
# model_training_visualization.py
# OPTIMIZED VERSION - All fixes and improvements applied

import os
import numpy as np
from fpdf import FPDF

import matplotlib

matplotlib.use("Agg")  # non-interactive backend, no GUI overhead
import matplotlib.pyplot as plt

import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    auc
)
from ..app_identity import APP_DISPLAY_NAME
from ..dialogs.ML_image_processing.model_config_manager import ModelConfigManager
from .convergence_analysis import analyze_convergence, MIN_EPOCHS_LINE

# Validation-set sizes below which validation-derived quantities cannot be
# resolved, and the window a trustworthy F1-optimal threshold should fall in.
# MIN_VAL_IMAGES_FOR_THRESHOLD: the F1-optimal threshold is decided by the pixels
#   of intermediate probability along the target boundary. Validation subsamples
#   pixels, so below this many images only a few dozen boundary pixels reach the
#   F1 curve and the threshold moves between passes on an unchanged model.
# MIN_VAL_IMAGES_FOR_METRICS: below this, small epoch-to-epoch metric differences
#   are sampling noise rather than model change.
# Both are overridable per run via analyze_training_results().
MIN_VAL_IMAGES_FOR_THRESHOLD = 20
MIN_VAL_IMAGES_FOR_METRICS = 50
# Dice change required before the F1-optimal threshold is worth reporting.
# Where the threshold sits is not a test of anything: the F1 curve is flat near
# the top for a well-fitted model, so the argmax can land far from 0.50 with no
# gain, and can sit close to 0.50 while a real offset costs several points of
# Dice. Only the change in Dice distinguishes the two.
MIN_THRESHOLD_DICE_GAIN = 0.02
VAL_METRIC_NOISE_FLOOR = 0.02


# ======================================================================================================================
# ======================================================================================================================
#  =====     =====     =====     =====     =====     =====     =====     =====     =====     =====     =====     =====
# ======================================================================================================================
# ======================================================================================================================
class ModelTrainingVisualization:
    def __init__(self, models_folder: str, formatted_time: str, categories: list[dict]):
        """
        models_folder: path to save figures
        formatted_time: timestamp string, e.g. '2025-08-07_13-10-00'
        categories:   list of {"id": cid, "name": cname}
        """
        self.models_folder = models_folder
        self.graphs_folder = os.path.join(models_folder, "graphs")
        os.makedirs(self.graphs_folder, exist_ok=True)
        self.formatted_time = formatted_time

        # sort categories once, build label IDs + names
        sorted_cats = sorted(categories, key=lambda c: c["id"])
        self._label_ids = [c["id"] for c in sorted_cats]
        self._class_names = [c["name"] for c in sorted_cats]
        self.categories = categories

        # placeholders – populate these before plotting
        self.epoch_list = []
        self.loss_values = []
        self.train_accuracy_values = []
        self.val_accuracy_values = []
        self.val_loss_values = []

        # ✅ OPTIMIZATION: Configurable parameters
        self.max_samples = 100_000  # maximum number of points to plot
        self.plot_dpi = 150  # DPI for saved figures (consistent across all plots)
        self.grid_alpha = 0.3  # Transparency for grid lines

        # apply Seaborn global styling
        sns.set_theme(style="whitegrid", palette="deep")

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ NEW: Helper method for consistent title generation
    # ------------------------------------------------------------------------------------------------------------------
    def _make_title(self, base_title: str, site_name: str = None, lr: float = None, model_name: str = None) -> str:
        """
        Generate consistent two-line plot titles.

        Line 1: Site name
        Line 2: Model name and metric label with optional learning rate

        Args:
            base_title:  Metric label, e.g. "Accuracy" or "Loss"
            site_name:   Site identifier, e.g. "KOLA"
            lr:          Learning rate
            model_name:  Model name, e.g. "SAM2" or "SegFormer-LoRA"

        Returns:
            Formatted title string
        """
        line2 = base_title
        if model_name:
            line2 = f"{model_name} — {base_title}"
        if site_name:
            return f"{site_name}\n{line2}"
        return line2

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ NEW: Helper to draw a hyperparameter info box on any axes
    # ------------------------------------------------------------------------------------------------------------------
    def _add_info_box(
            self,
            ax,
            lr: float = None,
            epochs: int = None,
            batch_size: int = None,
            num_train_images: int = None,
            num_val_images: int = None,
            blob_radius_pct: float = None,
            weight_decay: float = None,
            lora_rank: int = None,
            lora_alpha: float = None,
            loc: str = "lower right",
    ):
        """
        Draws a small hyperparameter info box in the lower-right corner of ax.
        Only lines with non-None values are included.
        """
        lines = []
        if lr is not None:
            lines.append(f"lr: {lr:.5f}")
        if epochs is not None:
            lines.append(f"Epochs: {epochs}")
        if batch_size is not None:
            lines.append(f"Batch size: {batch_size}")
        if num_train_images is not None:
            lines.append(f"No. train images: {num_train_images}")
        if num_val_images is not None:
            lines.append(f"No. val images: {num_val_images}")
        if blob_radius_pct is not None:
            lines.append(f"Blob radius: {blob_radius_pct:.1f}%")
        if weight_decay is not None:
            lines.append(f"Weight decay: {weight_decay}")
        if lora_rank is not None:
            lines.append(f"LoRA rank: {lora_rank}")
        if lora_alpha is not None:
            lines.append(f"LoRA alpha: {lora_alpha}")

        if not lines:
            return

        text = "\n".join(lines)
        x = 0.97 if "right" in loc else 0.03
        y = 0.03 if "lower" in loc else 0.97
        va = "bottom" if "lower" in loc else "top"
        ha = "right" if "right" in loc else "left"
        ax.text(
            x, y, text,
            transform=ax.transAxes,
            fontsize=7,
            verticalalignment=va,
            horizontalalignment=ha,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.7, edgecolor="gray", linewidth=0.5),
            family="monospace",
        )

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ FIXED: Added grid, standardized DPI, used title helper
    # ------------------------------------------------------------------------------------------------------------------
    def plot_accuracy(
            self,
            train_epochs: list[int],
            train_acc: list[float],
            val_epochs: list[int],
            val_acc: list[float],
            site_name: str,
            lr: float,
            model_name: str = None,
            epochs: int = None,
            batch_size: int = None,
            num_train_images: int = None,
            num_val_images: int = None,
            blob_radius_pct: float = None,
            weight_decay: float = None,
            lora_rank: int = None,
            lora_alpha: float = None,
    ):
        if not train_epochs or not train_acc or not val_epochs or not val_acc:
            return

        # vectorize inputs
        tr_ep = np.asarray(train_epochs)
        tr_acc = np.asarray(train_acc)
        vl_ep = np.asarray(val_epochs)
        vl_acc = np.asarray(val_acc)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(tr_ep, tr_acc, label="Train Accuracy", lw=1, color="tab:blue")
        ax.plot(vl_ep, vl_acc, label="Val Accuracy", lw=1, color="tab:orange")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Pixel accuracy")
        ax.set_title(self._make_title("Pixel Accuracy (includes background)", site_name, lr, model_name))
        _yall = list(tr_acc) + list(vl_acc)
        _ymin, _ymax = min(_yall), max(_yall)
        _ypad = max(0.005, (_ymax - _ymin) * 0.05)
        ax.set_ylim(max(0.0, _ymin - _ypad), _ymax + _ypad)
        ax.legend(loc="lower left")
        self._add_info_box(ax, lr=lr, epochs=len(vl_acc), batch_size=batch_size,
                           num_train_images=num_train_images, num_val_images=num_val_images,
                           blob_radius_pct=blob_radius_pct, weight_decay=weight_decay,
                           lora_rank=lora_rank, lora_alpha=lora_alpha, loc="lower right")
        ax.grid(True, alpha=self.grid_alpha)  # ✅ Added grid

        out_file = os.path.join(
            self.graphs_folder,
            f"{self.formatted_time}_{site_name}_AccuracyCurves_lr{lr:.5f}.png"
        )
        fig.tight_layout()
        fig.savefig(out_file, dpi=self.plot_dpi, bbox_inches="tight")  # ✅ Consistent DPI
        plt.close(fig)

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ FIXED: Added grid, used title helper
    # ------------------------------------------------------------------------------------------------------------------
    def plot_loss_curves(
            self,
            train_epochs: list[int],
            train_loss: list[float],
            val_epochs: list[int],
            val_loss: list[float],
            site_name: str,
            lr: float,
            model_name: str = None,
            epochs: int = None,
            batch_size: int = None,
            num_train_images: int = None,
            num_val_images: int = None,
            blob_radius_pct: float = None,
            weight_decay: float = None,
            lora_rank: int = None,
            lora_alpha: float = None,
    ):
        if not train_epochs or not train_loss or not val_epochs or not val_loss:
            return

        # vectorize + subsample if too many points
        tr_ep = np.asarray(train_epochs)
        tr = np.asarray(train_loss)
        vl_ep = np.asarray(val_epochs)
        vl = np.asarray(val_loss)

        if tr_ep.size > self.max_samples:
            idxs = np.linspace(0, tr_ep.size - 1, self.max_samples, dtype=int)
            tr_ep = tr_ep[idxs]
            tr = tr[idxs]
            print(f"[plot_loss_curves] downsampled train to {tr_ep.size} points")

        if vl_ep.size > self.max_samples:
            idxs = np.linspace(0, vl_ep.size - 1, self.max_samples, dtype=int)
            vl_ep = vl_ep[idxs]
            vl = vl[idxs]
            print(f"[plot_loss_curves] downsampled val to {vl_ep.size} points")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(tr_ep, tr, label="Train Loss", color="tab:blue", lw=1)
        ax.plot(vl_ep, vl, label="Val Loss", color="tab:orange", lw=1)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(self._make_title("Loss", site_name, lr, model_name))  # ✅ Use helper
        ax.legend(loc="upper right")
        _yall = list(tr) + list(vl)
        _ymin, _ymax = min(_yall), max(_yall)
        _ypad = max(0.005, (_ymax - _ymin) * 0.05)
        ax.set_ylim(_ymin - _ypad, _ymax + _ypad)
        self._add_info_box(ax, lr=lr, epochs=len(vl), batch_size=batch_size,
                           num_train_images=num_train_images, num_val_images=num_val_images,
                           blob_radius_pct=blob_radius_pct, weight_decay=weight_decay,
                           lora_rank=lora_rank, lora_alpha=lora_alpha, loc="lower left")
        ax.grid(True, alpha=self.grid_alpha)  # ✅ Added grid

        out_file = os.path.join(
            self.graphs_folder,
            f"{self.formatted_time}_{site_name}_LossCurves_lr{lr:.5f}.png"
        )
        fig.tight_layout()
        fig.savefig(out_file, dpi=self.plot_dpi, bbox_inches="tight")  # ✅ Already consistent
        plt.close(fig)

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ CRITICAL FIX: Memory leak fixed - capture fig reference and close it properly
    # ✅ FIXED: Standardized DPI
    # ------------------------------------------------------------------------------------------------------------------
    def plot_confusion_matrix(
            self,
            y_true: list[int],
            y_pred: list[int],
            site_name: str = "",
            lr: float = 0.0,
            normalize: bool = False,
            file_prefix: str = "",
            target_label: str = "",
            sample_weight=None,
    ):
        # val_true_list and val_pred_list are binary: 0 = background, 1 = target class.
        pos_name = target_label if target_label else "target"
        labels = [0, 1]
        class_names = ["background", pos_name]

        # force inclusion of both classes even if one is absent
        # sample_weight undoes class-stratified pixel sampling, so counts
        # estimate full-image pixel counts.
        cm = confusion_matrix(y_true, y_pred, labels=labels,
                              sample_weight=sample_weight if sample_weight else None)

        if normalize:
            # compute row sums (shape: [n_classes, 1])
            row_sums = cm.sum(axis=1, keepdims=True).astype(float)

            # safe divide: wherever row_sums != 0, do cm/row_sums, else leave zeros
            cm = np.divide(
                cm.astype(float),
                row_sums,
                out=np.zeros_like(cm, dtype=float),
                where=(row_sums != 0)
            )
            fmt = ".2f"
            title = "Normalized Confusion Matrix"
        else:
            fmt = "d"
            title = "Confusion Matrix"

        fig = plt.figure(figsize=(6, 5))  # ✅ CRITICAL: Capture figure reference
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.title(title)

        prefix_tag = f"{file_prefix}_" if file_prefix else ""
        norm_tag = "_norm" if normalize else ""
        filename = (
            f"{self.formatted_time}_{site_name}_"
            f"{prefix_tag}ConfusionMatrix_{lr}{norm_tag}.png"
        )
        png_path = os.path.join(self.graphs_folder, filename)

        plt.tight_layout()
        plt.savefig(png_path, dpi=self.plot_dpi)  # ✅ Consistent DPI
        plt.close(fig)  # ✅ CRITICAL: Close the specific figure (was plt.close())
        return png_path

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ FIXED: Added grid, used title helper, simplified downsampling
    # ------------------------------------------------------------------------------------------------------------------
    def plot_precision_recall(
            self,
            y_true,
            y_scores,
            site_name=None,
            lr=None,
            model_name=None,
            file_prefix=None,
            sample_weight=None,
    ):
        # vectorize & cast
        y_true_arr = np.asarray(y_true)
        y_scores_arr = np.asarray(y_scores)  # ✅ Let numpy decide dtype
        w_arr = (np.asarray(sample_weight, dtype=np.float64) if sample_weight
                 else np.ones(y_true_arr.shape, dtype=np.float64))

        if y_true_arr.size == 0 or y_scores_arr.size == 0:
            print("Cannot plot precision-recall: empty inputs.")
            return

        # enforce binary
        labels = np.unique(y_true_arr)
        if not np.all(np.isin(labels, [0, 1])):
            y_true_arr = (y_true_arr == labels.max()).astype(int)

        # subsample raw inputs
        if y_scores_arr.size > self.max_samples:
            idxs = np.linspace(0, y_scores_arr.size - 1, self.max_samples, dtype=int)
            y_true_arr = y_true_arr[idxs]
            y_scores_arr = y_scores_arr[idxs]
            w_arr = w_arr[idxs]
            print(f"[plot_precision_recall] downsampled to {y_true_arr.size} points")

        precision, recall, _ = precision_recall_curve(y_true_arr, y_scores_arr, sample_weight=w_arr)
        ap = float(average_precision_score(y_true_arr, y_scores_arr, sample_weight=w_arr))
        # No-skill baseline = fraction of pixels that are target (weighted)
        baseline = float((w_arr * y_true_arr).sum() / w_arr.sum()) if w_arr.sum() > 0 else 0.0

        # subsample PR curve
        if precision.size > self.max_samples:
            idxs = np.linspace(0, precision.size - 1, self.max_samples, dtype=int)
            precision = precision[idxs]
            recall = recall[idxs]

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(recall, precision, lw=1, color="tab:blue", label=f"AP={ap:.3f}")
        ax.axhline(baseline, color="black", lw=1, linestyle="--",
                   label=f"No-skill baseline (target fraction {baseline:.4f})")
        ax.legend(loc="lower left")
        ax.set_title(self._make_title("Precision-Recall Curve (target class)", site_name, lr, model_name))
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.grid(True, alpha=self.grid_alpha)  # ✅ Added grid
        fig.tight_layout()

        if file_prefix:
            filename = f"{file_prefix}_precision_recall_curve.png"
            pr_path = os.path.join(self.graphs_folder, filename)
            fig.savefig(pr_path, dpi=self.plot_dpi)  # ✅ Consistent DPI
            plt.close(fig)
            print(f"PR plot saved to {filename}")
            return pr_path
        else:
            plt.close(fig)  # ✅ Ensure cleanup even if not saving

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ FIXED: Removed redundant try-catch, added grid, used title helper
    # ------------------------------------------------------------------------------------------------------------------
    def plot_roc_curve(
            self,
            y_true,
            y_scores,
            site_name=None,
            lr=None,
            model_name=None,
            file_prefix=None,
            sample_weight=None,
    ):
        # vectorize & cast
        y_true_arr = np.asarray(y_true)
        y_scores_arr = np.asarray(y_scores)  # ✅ Let numpy decide dtype
        w_arr = (np.asarray(sample_weight, dtype=np.float64) if sample_weight
                 else np.ones(y_true_arr.shape, dtype=np.float64))

        if y_true_arr.size == 0 or y_scores_arr.size == 0:
            print("Cannot plot ROC: empty inputs.")
            return

        labels = np.unique(y_true_arr)
        if not np.all(np.isin(labels, [0, 1])):
            y_true_arr = (y_true_arr == labels.max()).astype(int)

        # Downsample before computing ROC (prevents memory issues)
        if y_scores_arr.size > self.max_samples:
            idxs = np.linspace(0, y_scores_arr.size - 1, self.max_samples, dtype=int)
            y_true_arr = y_true_arr[idxs]
            y_scores_arr = y_scores_arr[idxs]
            w_arr = w_arr[idxs]
            print(f"[plot_roc_curve] downsampled to {y_true_arr.size} points")

        fpr, tpr, _ = roc_curve(y_true_arr, y_scores_arr, sample_weight=w_arr)
        roc_auc = auc(fpr, tpr)

        # subsample ROC curve points if still too large
        if fpr.size > self.max_samples:
            idxs = np.linspace(0, fpr.size - 1, self.max_samples, dtype=int)
            fpr, tpr = fpr[idxs], tpr[idxs]

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(fpr, tpr, color="tab:blue", lw=1, label=f"AUC={roc_auc:.2f}")
        ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")

        ax.set_title(self._make_title("ROC Curve (includes background pixels)", site_name, lr, model_name))
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=self.grid_alpha)  # ✅ Added grid
        fig.tight_layout()

        if file_prefix:
            filename = f"{file_prefix}_roc_curve.png"
            roc_path = os.path.join(self.graphs_folder, filename)
            fig.savefig(roc_path, dpi=self.plot_dpi)  # ✅ Consistent DPI
            plt.close(fig)
            print(f"ROC plot saved to {filename}")
            return roc_path
        else:
            plt.close(fig)  # ✅ Ensure cleanup

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ FIXED: Added grid, used title helper
    # ------------------------------------------------------------------------------------------------------------------
    def plot_f1_score(
            self,
            y_true,
            y_scores,
            site_name: str = None,
            lr: float = None,
            model_name: str = None,
            file_prefix: str = None,
            sample_weight=None,
    ):
        y_true_arr = np.asarray(y_true)
        y_scores_arr = np.asarray(y_scores)  # ✅ Let numpy decide dtype
        w_arr = (np.asarray(sample_weight, dtype=np.float64) if sample_weight
                 else np.ones(y_true_arr.shape, dtype=np.float64))

        if y_true_arr.size == 0 or y_scores_arr.size == 0:
            print("Cannot plot F1: empty inputs.")
            return

        labels = np.unique(y_true_arr)
        if not np.all(np.isin(labels, [0, 1])):
            y_true_arr = (y_true_arr == labels.max()).astype(int)

        precision, recall, thresholds = precision_recall_curve(y_true_arr, y_scores_arr, sample_weight=w_arr)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)

        f1 = f1_scores[:-1]
        thr = thresholds

        best_idx = np.argmax(f1)
        best_thr = thr[best_idx]
        best_f1 = f1[best_idx]

        if f1.size > self.max_samples:
            idxs = np.linspace(0, f1.size - 1, self.max_samples, dtype=int)
            f1 = f1[idxs]
            thr = thr[idxs]
            print(f"[plot_f1_score] downsampled to {f1.size} points")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(thr, f1, color="tab:green", lw=1, label="F1 Score")
        ax.scatter(
            best_thr,
            best_f1,
            color="red",
            s=50,
            zorder=5,
            label=f"Max F1={best_f1:.2f} @thr={best_thr:.2f}"
        )

        ax.set_title(self._make_title("F1 (= Dice) vs Threshold, target class", site_name, lr, model_name))  # ✅ Use helper
        ax.set_xlabel("Threshold")
        ax.set_ylabel("F1 Score")
        ax.legend(loc="best")
        ax.grid(True, alpha=self.grid_alpha)  # ✅ Added grid
        fig.tight_layout()

        if file_prefix:
            filename = f"{file_prefix}_f1_curve.png"
            f1_path = os.path.join(self.graphs_folder, filename)
            fig.savefig(f1_path, dpi=self.plot_dpi)  # ✅ Consistent DPI
            plt.close(fig)
            print(f"F1 plot saved to {filename}")
            return f1_path
        else:
            plt.close(fig)  # ✅ Ensure cleanup

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ FIXED: Used title helper (grid already present)
    # ------------------------------------------------------------------------------------------------------------------
    def plot_miou_curve(
            self,
            epochs: list[int],
            miou_values: list[float],
            site_name: str = None,
            lr: float = None,
            model_name: str = None,
            file_prefix: str = "miou",
            num_epochs: int = None,
            batch_size: int = None,
            num_train_images: int = None,
            num_val_images: int = None,
            blob_radius_pct: float = None,
            weight_decay: float = None,
            lora_rank: int = None,
            lora_alpha: float = None,
    ):
        """
        Plots Mean IoU vs. epoch. Ensures x and y have the same length by
        truncating to the smaller size if they differ, then applies optional
        downsampling to max_samples.
        """
        # Early exit on empty data
        if not epochs or not miou_values:
            print("Cannot plot Mean IoU curve: empty inputs.")
            return

        # Convert to numpy arrays
        ep = np.asarray(epochs)
        mi = np.asarray(miou_values)

        # Dimension check: truncate to the smaller of two lengths
        if ep.size != mi.size:
            print(
                f"[plot_miou_curve] dimension mismatch: "
                f"epochs ({ep.size}) != miou ({mi.size}); "
                "truncating to the smaller length."
            )
            min_len = min(ep.size, mi.size)
            ep = ep[:min_len]
            mi = mi[:min_len]

        # Optional downsampling if still more points than max_samples
        if ep.size > self.max_samples:
            idxs = np.linspace(0, ep.size - 1, self.max_samples, dtype=int)
            ep = ep[idxs]
            mi = mi[idxs]
            print(f"[plot_miou_curve] downsampled to {ep.size} points")

        # Plotting
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ep, mi, color="tab:blue", lw=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Pooled IoU (target)")
        ax.set_title(self._make_title("Pooled IoU, Target Class (sampled pixels)", site_name, lr, model_name))
        _yall = list(mi)
        _ymin, _ymax = min(_yall), max(_yall)
        _ypad = max(0.005, (_ymax - _ymin) * 0.05)
        ax.set_ylim(max(0.0, _ymin - _ypad), _ymax + _ypad)
        self._add_info_box(ax, lr=lr, epochs=len(mi), batch_size=batch_size,
                           num_train_images=num_train_images, num_val_images=num_val_images,
                           blob_radius_pct=blob_radius_pct, weight_decay=weight_decay,
                           lora_rank=lora_rank, lora_alpha=lora_alpha)
        ax.grid(True, alpha=self.grid_alpha)  # ✅ Already present, now uses consistent alpha
        fig.tight_layout()

        # Save or show
        if file_prefix:
            filename = f"{file_prefix}_miou_curve.png"
            miou_path = os.path.join(self.graphs_folder, filename)
            fig.savefig(miou_path, dpi=self.plot_dpi)  # ✅ Consistent DPI
            plt.close(fig)
            print(f"Pooled IoU plot saved to {filename}")
            return miou_path
        else:
            plt.close(fig)  # ✅ Ensure cleanup

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ FIXED: Used title helper (grid already present)
    # ------------------------------------------------------------------------------------------------------------------
    def plot_dice_curve(
            self,
            epochs: list[int],
            dice_values: list[float],
            site_name: str = None,
            lr: float = None,
            model_name: str = None,
            file_prefix: str = "dice",
            num_epochs: int = None,
            batch_size: int = None,
            num_train_images: int = None,
            num_val_images: int = None,
            blob_radius_pct: float = None,
            weight_decay: float = None,
            lora_rank: int = None,
            lora_alpha: float = None,
    ):
        if not epochs or not dice_values:
            print("Cannot plot Dice curve: empty inputs.")
            return

        ep = np.asarray(epochs)
        dv = np.asarray(dice_values)

        if ep.size != dv.size:
            print(
                f"[plot_dice_curve] dimension mismatch: "
                f"epochs ({ep.size}) != dice ({dv.size}); "
                "truncating to the smaller length."
            )
            min_len = min(ep.size, dv.size)
            ep = ep[:min_len]
            dv = dv[:min_len]

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ep, dv, color="tab:purple", lw=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Dice")
        ax.set_title(self._make_title("Validation Dice over Epochs", site_name, lr, model_name))  # ✅ Use helper
        _yall = list(dv)
        _ymin, _ymax = min(_yall), max(_yall)
        _ypad = max(0.005, (_ymax - _ymin) * 0.05)
        ax.set_ylim(max(0.0, _ymin - _ypad), _ymax + _ypad)
        self._add_info_box(ax, lr=lr, epochs=len(dv), batch_size=batch_size,
                           num_train_images=num_train_images, num_val_images=num_val_images,
                           blob_radius_pct=blob_radius_pct, weight_decay=weight_decay,
                           lora_rank=lora_rank, lora_alpha=lora_alpha)
        ax.grid(True, alpha=self.grid_alpha)  # ✅ Already present, now uses consistent alpha
        fig.tight_layout()

        if file_prefix:
            filename = f"{file_prefix}_dice_curve.png"
            dice_path = os.path.join(self.graphs_folder, filename)
            fig.savefig(dice_path, dpi=self.plot_dpi)  # ✅ Consistent DPI
            plt.close(fig)
            print(f"Dice plot saved to {filename}")
            return dice_path
        else:
            plt.close(fig)  # ✅ Ensure cleanup

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ FIXED: Used title helper (grid already present)
    # ------------------------------------------------------------------------------------------------------------------
    def plot_iou_curve(
            self,
            epochs: list[int],
            iou_values: list[float],
            site_name: str = None,
            lr: float = None,
            model_name: str = None,
            file_prefix: str = "iou",
            num_epochs: int = None,
            batch_size: int = None,
            num_train_images: int = None,
            num_val_images: int = None,
            blob_radius_pct: float = None,
            weight_decay: float = None,
            lora_rank: int = None,
            lora_alpha: float = None,
    ):
        if not epochs or not iou_values:
            print("Cannot plot IoU curve: empty inputs.")
            return

        ep = np.asarray(epochs)
        iv = np.asarray(iou_values)

        if ep.size != iv.size:
            print(
                f"[plot_iou_curve] dimension mismatch: "
                f"epochs ({ep.size}) != iou ({iv.size}); "
                "truncating to the smaller length."
            )
            min_len = min(ep.size, iv.size)
            ep = ep[:min_len]
            iv = iv[:min_len]

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ep, iv, color="tab:green", lw=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("IoU")
        ax.set_title(self._make_title("Validation IoU over Epochs", site_name, lr, model_name))  # ✅ Use helper
        _yall = list(iv)
        _ymin, _ymax = min(_yall), max(_yall)
        _ypad = max(0.005, (_ymax - _ymin) * 0.05)
        ax.set_ylim(max(0.0, _ymin - _ypad), _ymax + _ypad)
        self._add_info_box(ax, lr=lr, epochs=len(iv), batch_size=batch_size,
                           num_train_images=num_train_images, num_val_images=num_val_images,
                           blob_radius_pct=blob_radius_pct, weight_decay=weight_decay,
                           lora_rank=lora_rank, lora_alpha=lora_alpha)
        ax.grid(True, alpha=self.grid_alpha)  # ✅ Already present, now uses consistent alpha
        fig.tight_layout()

        if file_prefix:
            filename = f"{file_prefix}_iou_curve.png"
            iou_path = os.path.join(self.graphs_folder, filename)
            fig.savefig(iou_path, dpi=self.plot_dpi)  # ✅ Consistent DPI
            plt.close(fig)
            print(f"IoU plot saved to {filename}")
            return iou_path
        else:
            plt.close(fig)  # ✅ Ensure cleanup
    # ------------------------------------------------------------------------------------------------------------------
    # ✅ NEW: Rule-based training diagnostics — fully offline, no AI API required
    # ------------------------------------------------------------------------------------------------------------------
    def analyze_training_results(
            self,
            train_acc: list[float],
            val_acc: list[float],
            train_loss: list[float],
            val_loss: list[float],
            site_name: str = "",
            lr: float = None,
            miou_values: list[float] = None,
            dice_values: list[float] = None,
            plateau_window: int = 5,
            overfit_gap_threshold: float = 0.05,
            underfit_threshold: float = 0.75,
            instability_std_threshold: float = 0.015,
            good_val_acc_threshold: float = 0.90,
            min_val_images_for_threshold: int = MIN_VAL_IMAGES_FOR_THRESHOLD,
            min_val_images_for_metrics: int = MIN_VAL_IMAGES_FOR_METRICS,
            val_threshold_dice_gain: float = None,
            min_threshold_dice_gain: float = MIN_THRESHOLD_DICE_GAIN,
            lr_scheduler_enabled: bool = None,
            lr_reductions: int = None,
            config: dict = None,
            num_train_images: int = None,
            num_val_images: int = None,
            early_stopped: bool = False,
            best_epoch: int = None,
            val_best_threshold: float = None,
            train_dice: list[float] = None,
            val_dice: list[float] = None,
            seconds_per_epoch: float = None,
    ) -> dict:
        """
        Analyzes training curves and returns a structured diagnostic report.

        Detects:
          - Overfitting (persistent train/val accuracy gap)
          - Underfitting (both curves plateau below acceptable threshold)
          - Early plateau (val accuracy stops improving too soon)
          - Training instability (high variance in val curve)
          - Loss divergence (val loss increasing while train loss decreases)
          - Good convergence (all checks pass)

        Args:
            train_acc:                Per-epoch train accuracy values.
            val_acc:                  Per-epoch validation accuracy values.
            train_loss:               Per-epoch train loss values.
            val_loss:                 Per-epoch validation loss values.
            site_name:                Site identifier for report labeling.
            lr:                       Learning rate used during training.
            miou_values:              Optional per-epoch mean IoU values.
            dice_values:              Optional per-epoch Dice values.
            plateau_window:           Epochs at end of training to check for plateau.
            overfit_gap_threshold:    Train/val gap above which overfitting is flagged.
            underfit_threshold:       Val accuracy below which underfitting is flagged.
            instability_std_threshold: Std dev of val accuracy flagging instability.
            good_val_acc_threshold:   Val accuracy above which convergence is good.
            min_val_images_for_threshold: Validation images needed before the
                                      F1-optimal threshold is treated as a real
                                      measurement rather than sampling noise.
            min_val_images_for_metrics: Validation images needed before small
                                      epoch-to-epoch metric differences mean anything.
            val_threshold_dice_gain:  Absolute Dice change from moving the decision
                                      threshold off 0.50 to the F1-optimal value.
            min_threshold_dice_gain:  Dice change below which that move is treated
                                      as immaterial and not reported.
            lr_scheduler_enabled:     Whether an LR scheduler was active (suppresses
                                      the "add a scheduler" suggestion).
            lr_reductions:            Number of LR reductions the scheduler performed.
            config:                   site_config dict actually used for the run. Enables
                                      concrete recommendations (key: current -> suggested).
            num_train_images / num_val_images: dataset sizes.
            early_stopped:            Whether early stopping terminated the run.
            best_epoch:               1-based epoch of the best checkpoint.
            val_best_threshold:       F1-optimal probability threshold on the final
                                      validation pass (0.5 == well calibrated).
            seconds_per_epoch:        Average wall-clock time per epoch, used to state
                                      the time cost of a projected improvement.

        Returns:
            dict with keys:
              - 'severity':     'good' | 'warning' | 'critical'
              - 'findings':     list of (severity, finding_text) tuples
              - 'suggestions':  list of suggestion strings
              - 'recommendations': list of dicts {key, current, suggested, reason}
                                 -- concrete config changes for the next run
              - 'summary':      single human-readable summary string
              - 'report_text':  full formatted report string
        """
        findings = []
        suggestions = []

        if not train_acc or not val_acc or not train_loss or not val_loss:
            return {
                "severity": "warning",
                "findings": [("warning", "Insufficient data to analyze training results.")],
                "suggestions": ["Ensure training ran for at least 2 epochs with validation enabled."],
                "recommendations": [],
                "summary": "Insufficient data for analysis.",
                "report_text": "No training data available for analysis."
            }

        tr_acc = np.asarray(train_acc)
        vl_acc = np.asarray(val_acc)
        tr_loss = np.asarray(train_loss)
        vl_loss = np.asarray(val_loss)

        final_train_acc = float(tr_acc[-1])
        final_val_acc = float(vl_acc[-1])

        # Quality metric for every rule below. Pixel accuracy counts background
        # pixels, so for a small target (staff gage) it sits near 1.0 regardless
        # of segmentation quality. Dice on the target class does not, so it is
        # used whenever both train and validation Dice series are available.
        if train_dice and val_dice and len(train_dice) == len(val_dice) and \
                not any(v is None for v in list(train_dice) + list(val_dice)):
            metric_name = "Dice"
            tr_acc = np.asarray(train_dice, dtype=float)
            vl_acc = np.asarray(val_dice, dtype=float)
        else:
            metric_name = "pixel accuracy"

        n_epochs = len(vl_acc)
        final_val_q = float(vl_acc[-1])
        final_train_loss = float(tr_loss[-1])
        final_val_loss = float(vl_loss[-1])

        # 1. Overfitting
        window = min(plateau_window, n_epochs)
        mean_gap = float(np.mean(tr_acc[-window:] - vl_acc[-window:]))
        window_txt = f"over the final {window} epochs" if window > 1 else "at the final epoch"

        overfit = mean_gap > overfit_gap_threshold * 2
        if overfit:
            findings.append(("critical", f"Severe overfitting: train/val {metric_name} gap is {mean_gap:.3f} {window_txt}."))
        elif mean_gap > overfit_gap_threshold:
            findings.append(("warning", f"Mild overfitting: train/val {metric_name} gap is {mean_gap:.3f} {window_txt}."))
            suggestions.append("Deploy the saved best checkpoint (lowest validation loss) rather than the final epoch.")

        # 2. Underfitting
        max_val_acc = float(np.max(vl_acc))
        underfit = max_val_acc < underfit_threshold

        # Overfit + underfit together (train high, val low from epoch 1) is not a
        # capacity or LR problem -- it is a train/val protocol mismatch (prompts,
        # preprocessing, label mapping). Don't emit contradictory LR/epoch advice.
        if overfit and underfit:
            findings.append(("critical", "Large train/val gap with low peak validation accuracy indicates a train/validation pipeline mismatch (prompting, preprocessing, or label mapping), not a hyperparameter problem."))
            suggestions.append("Verify that validation uses the same prompt protocol, preprocessing, and label mapping as training before tuning hyperparameters.")
        elif overfit:
            suggestions.append("Reduce training epochs or add regularization (increase weight decay or dropout).")
            suggestions.append("Consider using more training images or stronger data augmentation.")
        elif underfit:
            suggestions.append("Increase the number of training epochs.")
            suggestions.append("Try a higher learning rate — current value may be too conservative.")
            suggestions.append("Check annotation quality: low Dice/accuracy may indicate label errors.")
            if lr is not None and lr < 1e-4:
                suggestions.append(f"Learning rate {lr:.5f} may be too low — consider trying 3e-4 or 1e-3.")
        if underfit:
            findings.append(("critical", f"Underfitting: peak validation {metric_name} is only {max_val_acc:.3f} (threshold: {underfit_threshold:.2f})."))

        # 3. Early plateau
        if n_epochs >= plateau_window * 2:
            midpoint = n_epochs // 2
            early_max = float(np.max(vl_acc[:midpoint]))
            late_max = float(np.max(vl_acc[midpoint:]))
            best_epoch_1b = int(np.argmax(vl_acc)) + 1
            # Only a plateau if the best epoch is in the FIRST half; a curve
            # that is still (slowly) improving and peaks at the end is not one.
            if late_max - early_max < 0.005 and best_epoch_1b <= midpoint:
                plateau_epoch = best_epoch_1b
                findings.append(("warning", f"Validation {metric_name} plateaued at epoch {plateau_epoch} ({early_max:.3f}) with no meaningful improvement in the second half of training."))
                suggestions.append(f"Consider stopping training at epoch {plateau_epoch} to save time.")
                if lr_scheduler_enabled is False:
                    suggestions.append("A learning rate scheduler (e.g., ReduceLROnPlateau) may help break through the plateau.")
                elif lr_scheduler_enabled and (lr_reductions is not None and lr_reductions > 0):
                    suggestions.append(f"LR scheduler was active and reduced the rate {lr_reductions} time(s) without breaking the plateau; the model has likely converged for this data.")

        # 4. Instability
        if n_epochs >= 5:
            # Measure over the tail only; a steep early rise is learning, not instability.
            val_std = float(np.std(vl_acc[-window:]))
            if val_std > instability_std_threshold:
                findings.append(("warning", f"Unstable validation {metric_name} over the final {window} epochs (std dev: {val_std:.4f})."))
                suggestions.append("Reduce the learning rate — instability often indicates the learning rate is too high.")
                suggestions.append("Increase batch size if GPU memory allows.")

        # 5. Loss divergence
        if n_epochs >= 2:
            train_loss_trend = float(tr_loss[-1]) - float(tr_loss[-window])
            val_loss_trend = float(vl_loss[-1]) - float(vl_loss[-window])
            if train_loss_trend < -0.01 and val_loss_trend > 0.01:
                findings.append(("critical", f"Loss divergence: train loss decreasing ({train_loss_trend:.4f}) while val loss increasing ({val_loss_trend:.4f})."))
                suggestions.append("Stop training — the model is memorizing training data.")
                suggestions.append("Use the checkpoint from the epoch with the lowest validation loss.")

        # 6. mIoU check
        if miou_values and len(miou_values) > 0:
            max_miou = float(np.max(miou_values))
            if max_miou < 0.5:
                findings.append(("critical", f"Pooled IoU is very low (peak: {max_miou:.3f}). Segmentation quality is poor."))
                suggestions.append("Review mask annotations — very low IoU may indicate annotation errors or class imbalance.")
            elif max_miou < 0.70:
                findings.append(("warning", f"Pooled IoU is moderate (peak: {max_miou:.3f}). Further tuning may improve segmentation quality."))

        # 7. Dice check
        if dice_values and len(dice_values) > 0:
            max_dice = float(np.max(dice_values))
            if max_dice < 0.60:
                findings.append(("critical", f"Dice score is low (peak: {max_dice:.3f}). Segmentation boundary quality is poor."))
                suggestions.append("Consider increasing annotated images, particularly for difficult cases (shadows, glare, low water).")

        # 8. Good convergence fallback
        if not findings:
            findings.append(("good", f"Good convergence: validation {metric_name} reached {final_val_q:.3f} with a train/val gap of {mean_gap:.3f}."))

        # 9. Convergence of validation loss: trend (decaying curve or straight line,
        # chosen by AICc), noise around the trend, and the epochs needed for the
        # next meaningful decrease. Same test early stopping uses.
        k_sigmas = float((config or {}).get("improvement_threshold_sigmas")
                         or ModelConfigManager.get_default("improvement_threshold_sigmas"))
        convergence = analyze_convergence(np.arange(1, len(vl_loss) + 1), vl_loss, k_sigmas)
        if not convergence.enough_epochs:
            findings.append(("good", f"Convergence not assessed: {len(vl_loss)} validation epoch(s); "
                                     f"at least {MIN_EPOCHS_LINE} are needed to separate the trend from noise."))
        elif convergence.levelled_off:
            findings.append(("good", f"Validation loss has levelled off: the remaining possible decrease "
                                     f"({convergence.remaining_gain:.3g}) is below {k_sigmas:g}x the noise "
                                     f"({convergence.noise:.3g}); more epochs will not give a meaningful gain."))
        elif convergence.not_decreasing:
            findings.append(("good", "Validation loss is no longer decreasing (straight-line trend is flat or rising); "
                                     "more epochs will not give a meaningful gain."))

        # ------------------------------------------------------------------
        # Concrete, config-aware recommendations for the next run.
        # Each is {key, current, suggested, reason}; key is the site_config
        # key so the user can act on it.
        # ------------------------------------------------------------------
        recommendations = self._build_recommendations(
            config=config or {},
            n_epochs=n_epochs, vl_acc=vl_acc, vl_loss=vl_loss,
            mean_gap=mean_gap, max_val_acc=max_val_acc,
            overfit=overfit, underfit=underfit,
            lr=lr, lr_scheduler_enabled=lr_scheduler_enabled,
            lr_reductions=lr_reductions,
            num_train_images=num_train_images, num_val_images=num_val_images,
            early_stopped=early_stopped, best_epoch=best_epoch,
            val_best_threshold=val_best_threshold,
            underfit_threshold=underfit_threshold,
            min_val_images_for_threshold=min_val_images_for_threshold,
            min_val_images_for_metrics=min_val_images_for_metrics,
            val_threshold_dice_gain=val_threshold_dice_gain,
            min_threshold_dice_gain=min_threshold_dice_gain,
            metric_name=metric_name,
            convergence=convergence,
            seconds_per_epoch=seconds_per_epoch,
        )
        for r in recommendations:
            if r.get("severity") == "warning":
                findings.append(("warning", r["reason"]))

        # Deduplicate suggestions
        seen = set()
        unique_suggestions = []
        for s in suggestions:
            if s not in seen:
                seen.add(s)
                unique_suggestions.append(s)

        # Overall severity
        severities = [f[0] for f in findings]
        if "critical" in severities:
            overall_severity = "critical"
        elif "warning" in severities:
            overall_severity = "warning"
        else:
            overall_severity = "good"

        # Build report text
        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append(f"  {APP_DISPLAY_NAME} TRAINING DIAGNOSTIC REPORT")
        report_lines.append("=" * 70)
        report_lines.append(f"  Site:             {site_name}")
        if lr is not None:
            report_lines.append(f"  Learning Rate:    {lr:.5f}")
        report_lines.append(f"  Epochs:           {n_epochs}")
        report_lines.append(f"  Final Train Acc:  {final_train_acc:.4f}")
        report_lines.append(f"  Final Val Acc:    {final_val_acc:.4f}")
        report_lines.append(f"  Final Train Loss: {final_train_loss:.4f}")
        report_lines.append(f"  Final Val Loss:   {final_val_loss:.4f}")
        if miou_values:
            report_lines.append(f"  Final Pooled IoU: {float(miou_values[-1]):.4f}")
        if dice_values:
            report_lines.append(f"  Final Dice:       {float(dice_values[-1]):.4f}")
        report_lines.append(f"  Diagnostics on:   {metric_name}")
        report_lines.append("-" * 70)
        report_lines.append(f"  Overall Status:   {overall_severity.upper()}")
        report_lines.append("-" * 70)
        report_lines.append("  FINDINGS:")
        tags = {"good": "[OK]      ", "warning": "[WARNING] ", "critical": "[CRITICAL]"}
        for sev, msg in findings:
            report_lines.append(f"    {tags[sev]} {msg}")
        if unique_suggestions:
            report_lines.append("-" * 70)
            report_lines.append("  SUGGESTIONS:")
            for i, s in enumerate(unique_suggestions, 1):
                report_lines.append(f"    {i}. {s}")
        if recommendations:
            report_lines.append("-" * 70)
            report_lines.append("  RECOMMENDED SETTINGS FOR NEXT RUN:")
            for r in recommendations:
                if r['current'] == r['suggested']:
                    report_lines.append(f"    [{r['key']}] {r['reason']}")
                else:
                    report_lines.append(f"    {r['key']}: {r['current']} -> {r['suggested']}   ({r['reason']})")
        report_lines.append("=" * 70)
        report_text = "\n".join(report_lines)

        summary = f"[{overall_severity.upper()}] " + " | ".join(f[1] for f in findings[:2])

        return {
            "severity": overall_severity,
            "findings": findings,
            "suggestions": unique_suggestions,
            "recommendations": recommendations,
            "summary": summary,
            "report_text": report_text,
        }

    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _build_recommendations(config, n_epochs, vl_acc, vl_loss, mean_gap, max_val_acc,
                               overfit, underfit, lr, lr_scheduler_enabled, lr_reductions,
                               num_train_images, num_val_images, early_stopped, best_epoch,
                               val_best_threshold, underfit_threshold, metric_name="accuracy",
                               convergence=None, seconds_per_epoch=None,
                               min_val_images_for_threshold=MIN_VAL_IMAGES_FOR_THRESHOLD,
                               min_val_images_for_metrics=MIN_VAL_IMAGES_FOR_METRICS,
                               val_threshold_dice_gain=None,
                               min_threshold_dice_gain=MIN_THRESHOLD_DICE_GAIN):
        """
        Rule-based translation of diagnostics into concrete config changes.
        Deterministic and explainable: every entry names the site_config key,
        the value used, the value to try, and why.
        """
        recs = []

        def _get(key, fallback=None):
            v = config.get(key, None)
            return fallback if v in (None, "", []) else v

        def _add(key, current, suggested, reason, severity=None):
            if current == suggested:
                return
            recs.append({"key": key, "current": current, "suggested": suggested,
                         "reason": reason, "severity": severity})

        epochs_cfg = int(_get("number_of_epochs", n_epochs))
        patience = int(_get("patience", 3))
        es_on = bool(_get("early_stopping", False))
        sched_pat = int(_get("lr_scheduler_patience", 3))
        sched_on = bool(_get("lr_scheduler_enabled", True)) if lr_scheduler_enabled is None else bool(lr_scheduler_enabled)
        lr_val = float(lr) if lr is not None else float((_get("learningRates", [1e-4]) or [1e-4])[0])
        best = int(best_epoch) if best_epoch else int(np.argmax(vl_acc)) + 1
        # Meaningful-improvement test (see convergence_analysis): a projected decrease
        # larger than improvement_threshold_sigmas x the noise around the fitted trend.
        val_still_improving = bool(convergence is not None
                                   and convergence.epochs_to_meaningful_gain is not None)
        val_converged = bool(convergence is not None and convergence.enough_epochs
                             and (convergence.levelled_off or convergence.not_decreasing))

        # --- Validation set size, then threshold calibration (highest priority)
        # The F1-optimal threshold is decided by the pixels of intermediate
        # probability, which lie along the target boundary. Validation subsamples
        # pixels (max_pixel_samples, class-stratified), so with few validation
        # images only a few dozen boundary pixels reach the F1 curve, each
        # carrying a large stratification weight. The curve is then flat across
        # the middle of its range and the argmax lands anywhere in it: the
        # threshold moves between passes on unchanged weights while the Dice at
        # that threshold barely changes. A threshold away from 0.50 is evidence
        # of a train/validation mismatch only once the validation set is large
        # enough to hold it steady.
        thr_gain = (abs(float(val_threshold_dice_gain))
                    if val_threshold_dice_gain is not None else None)
        thr_matters = (val_best_threshold is not None and thr_gain is not None
                       and thr_gain >= min_threshold_dice_gain)
        val_too_small_for_thr = (num_val_images is not None
                                 and num_val_images < min_val_images_for_threshold)

        if val_too_small_for_thr:
            # Dataset sizes and what they cannot resolve. Whether the model
            # trained acceptably is a separate question from whether the
            # validation set can measure it, so both are stated.
            n_tr = num_train_images if num_train_images is not None else "unknown"
            resolvable = ("the F1-optimal threshold, checkpoint ranking and early stopping"
                          if val_best_threshold is not None
                          else "checkpoint ranking and early stopping")
            trained_ok = (" Model training itself is adequate."
                          if not underfit and not overfit else "")
            recs.append({
                "key": "validation images",
                "current": num_val_images,
                "suggested": f">= {min_val_images_for_threshold}",
                "reason": (f"Not enough training and validation images ({n_tr} training, "
                           f"{num_val_images} validation) to resolve small validation "
                           f"differences, including {resolvable}.{trained_ok}"),
                "severity": None})
        elif thr_matters:
            recs.append({
                "key": "train_prompt_mode / val_prompt_mode",
                "current": f"{_get('train_prompt_mode', 'pooled')} / {_get('val_prompt_mode', 'pooled')}",
                "suggested": "pooled / pooled",
                "reason": (f"Moving the decision threshold from 0.50 to {val_best_threshold:.2f} "
                           f"changes Dice by {thr_gain:.3f} on {num_val_images} validation images. "
                           f"Inference applies 0.50, so that difference is lost at deployment. "
                           f"Check that validation prompts and preprocessing match training."),
                "severity": "warning"})
        if overfit and underfit:
            return recs  # pipeline-mismatch finding already emitted upstream

        # --- Early stopping ----------------------------------------------------
        if es_on and early_stopped and (n_epochs - best) <= patience and best >= n_epochs - patience - 1 \
                and patience < 5:
            _add("patience", patience, max(5, patience + 3),
                 f"Early stopping fired at epoch {n_epochs} with the best checkpoint at epoch {best}; "
                 f"patience {patience} is too short to distinguish noise from a real plateau.")
        if not es_on and epochs_cfg > 15:
            _add("early_stopping", False, True,
                 "Long runs without early stopping waste time past convergence and risk overfitting.")

        # --- Not converged -------------------------------------------------------
        if not early_stopped and val_still_improving:
            def _cost(epochs):
                if not seconds_per_epoch:
                    return ""
                secs = epochs * seconds_per_epoch
                return f" (about {secs / 60.0:.0f} min)" if secs >= 60 else f" (about {secs:.0f} s)"

            steps = convergence.epochs_to_meaningful_gain
            reason = (f"Validation loss is still decreasing ({convergence.trend.kind} fitted to {n_epochs} epochs). "
                      f"A decrease of {convergence.projected_gain:.3g}, more than {convergence.k_sigmas:g}x the noise "
                      f"({convergence.noise:.3g}), is projected after {steps} more epoch(s){_cost(steps)}.")
            if convergence.epochs_to_level_off is not None:
                # Decaying curve: run until the remaining possible decrease is within the noise.
                more = convergence.epochs_to_level_off
                reason += (f" The curve is projected to level off after {more} more epoch(s){_cost(more)}, "
                           f"when the remaining possible decrease falls below {convergence.k_sigmas:g}x the noise.")
            else:
                # Straight line: no level-off point can be projected yet.
                more = steps
                reason += " The trend is a straight line, so the point where it levels off cannot be projected yet."
            _add("number_of_epochs", epochs_cfg, max(epochs_cfg, n_epochs) + more, reason)

        # --- Scheduler / ES interplay ------------------------------------------------
        if sched_on and es_on and sched_pat >= patience:
            _add("lr_scheduler_patience", sched_pat, max(1, patience // 2),
                 f"lr_scheduler_patience ({sched_pat}) >= patience ({patience}): training stops before "
                 f"the learning rate is ever reduced.")
        if sched_on and lr_reductions and lr_reductions >= 2 and val_converged and not early_stopped:
            _add("number_of_epochs", epochs_cfg, max(5, best + 3),
                 f"LR was reduced {lr_reductions} times with no further validation gain after epoch {best}; "
                 f"the model has converged.")

        # --- Capacity / data ----------------------------------------------------------
        if overfit and not underfit:
            wd = float(_get("weight_decay", 0.01))
            _add("weight_decay", wd, round(min(wd * 5, 0.1), 4),
                 f"Train/val {metric_name} gap of {mean_gap:.3f} with good validation {metric_name}: more regularization "
                 f"or more training images will narrow it.")
            if num_train_images is not None and num_train_images < 200:
                _add("training images", num_train_images, ">= 200",
                     "Small training sets overfit quickly; add annotated images, especially difficult conditions.")
        if underfit and not overfit:
            if lr_val < 1e-4:
                _add("learningRates", [lr_val], [1e-4],
                     f"Peak validation {metric_name} {max_val_acc:.3f} < {underfit_threshold:.2f} with a low "
                     f"learning rate; 1e-4 is a safe step up for decoder-only SAM2 fine-tuning.")
            if n_epochs < 10:
                _add("number_of_epochs", epochs_cfg, max(epochs_cfg, 30),
                     "Too few epochs to judge underfitting; allow the run to converge.")

        # --- Validation set size ------------------------------------------------------
        # Sizes below min_val_images_for_threshold already got the warning above.
        if num_val_images is not None and not val_too_small_for_thr \
                and num_val_images < min_val_images_for_metrics:
            recs.append({
                "key": "val_split", "current": _get("val_split", 0.2), "suggested": _get("val_split", 0.2),
                "reason": (f"Only {num_val_images} validation images: epoch-to-epoch changes below "
                           f"~{VAL_METRIC_NOISE_FLOOR:g} are noise. Increase the dataset or the split "
                           f"before trusting small differences."),
                "severity": None})

        return recs

    # ------------------------------------------------------------------------------------------------------------------
    # ✅ NEW: Save diagnostic report as a formatted PDF using fpdf2
    # ------------------------------------------------------------------------------------------------------------------
    def save_training_report(
            self,
            train_acc: list[float],
            val_acc: list[float],
            train_loss: list[float],
            val_loss: list[float],
            site_name: str = "",
            lr: float = None,
            miou_values: list[float] = None,
            dice_values: list[float] = None,
            graph_paths: list[str] = None,
            # Model identity
            model_type: str = None,           # e.g. "SAM2" or "SegFormer-LoRA"
            # Dataset info
            num_train_images: int = None,
            num_val_images: int = None,
            # SAM2-specific
            blob_radius_pct: float = None,    # blob filter radius as % of image diagonal
            weight_decay: float = None,        # optimizer weight decay
            batch_size: int = None,            # batch size (SegFormer)
            # Annotation info
            categories: list[dict] = None,    # list of {"id": int, "name": str}
            # Checkpoint info
            best_epoch: int = None,           # epoch with best val accuracy/mIoU
            best_val_acc: float = None,       # val accuracy at best epoch
            early_stopped: bool = False,      # whether early stopping triggered
            early_stop_epoch: int = None,     # epoch at which training stopped early
            training_time_seconds: float = None,  # total wall-clock training time
            lr_scheduler_enabled: bool = None,    # was ReduceLROnPlateau active
            lr_reductions: int = None,            # number of LR reductions performed
            config: dict = None,                  # site_config used for the run
            val_best_threshold: float = None,     # F1-optimal threshold from validator
            val_dice_best_threshold: float = None,  # Dice at that threshold
            check_threshold_calibration: bool = True,  # False when the threshold is the model's
                                                       # decision rule (SegFormer), not a SAM2
                                                       # train/validation consistency check
            time_breakdown: dict = None,          # {"encode","train","validate"} seconds
            best_eval: dict = None,               # metrics of the saved best checkpoint
            foreground_stats: dict = None,        # {"train": {...}, "val": {...}} target pixel fraction
            train_dice: list[float] = None,       # per-epoch train Dice (diagnostics)
            platform: dict = None,                # device_utils.platform_info(); detected if None
    ) -> dict:
        """
        Runs analyze_training_results() and saves a formatted PDF report
        in models_folder alongside the training graphs.

        Args:
            train_acc:          Per-epoch train accuracy values.
            val_acc:            Per-epoch validation accuracy values.
            train_loss:         Per-epoch train loss values.
            val_loss:           Per-epoch validation loss values.
            site_name:          Site identifier.
            lr:                 Learning rate used.
            miou_values:        Optional per-epoch mean IoU values.
            dice_values:        Optional per-epoch Dice values.
            graph_paths:        Optional list of PNG paths to embed in the PDF.
            model_type:         Model name string, e.g. "SAM2" or "SegFormer-LoRA".
            num_train_images:   Number of images used for training.
            num_val_images:     Number of images used for validation.
            blob_radius_pct:    SAM2 blob filter radius as % of image diagonal.
            categories:         List of {"id": int, "name": str} annotation categories.
            best_epoch:         Epoch number with best validation performance.
            best_val_acc:       Validation accuracy at best epoch.
            early_stopped:      True if early stopping triggered before max epochs.
            early_stop_epoch:   Epoch at which early stopping triggered.

        Returns:
            dict with keys: severity, findings, suggestions, summary, report_text
        """
        # If training was cancelled before any epoch completed, nothing to report.
        if not train_acc or not val_acc or not train_loss or not val_loss:
            print("[ModelTrainingVisualization] save_training_report: no epoch data — skipping report.")
            return {"severity": "critical", "findings": [], "suggestions": [],
                    "summary": "Training cancelled before first epoch completed.",
                    "report_text": ""}

        # Does the F1-optimal threshold matter? Compare Dice at 0.50 with Dice at
        # that threshold. Both sides must be POOLED over pixels: the Dice at the
        # optimal threshold is pooled, while best_eval["dice"] and dice_values
        # are means of per-image Dice. Those two aggregations diverge whenever the
        # target fraction varies across images, and the difference has nothing to
        # do with the threshold. Pooled Dice at 0.50 is recovered from the pooled
        # precision and recall of the same pass: 2PR / (P + R).
        _p_half = (best_eval or {}).get("precision")
        _r_half = (best_eval or {}).get("recall")
        _d_half = None
        if _p_half is not None and _r_half is not None and (_p_half + _r_half) > 0:
            _d_half = 2.0 * float(_p_half) * float(_r_half) / (float(_p_half) + float(_r_half))
        _d_opt = (best_eval or {}).get("dice_at_f1_optimal_threshold")
        if _d_opt is None:
            _d_opt = val_dice_best_threshold
        _thr_gain = (abs(float(_d_opt) - float(_d_half))
                     if _d_opt is not None and _d_half is not None else None)

        result = self.analyze_training_results(
            train_acc=train_acc,
            val_acc=val_acc,
            train_loss=train_loss,
            val_loss=val_loss,
            site_name=site_name,
            lr=lr,
            miou_values=miou_values,
            dice_values=dice_values,
            lr_scheduler_enabled=lr_scheduler_enabled,
            lr_reductions=lr_reductions,
            config=config,
            num_train_images=num_train_images,
            num_val_images=num_val_images,
            early_stopped=early_stopped,
            best_epoch=best_epoch,
            val_best_threshold=val_best_threshold if check_threshold_calibration else None,
            val_threshold_dice_gain=_thr_gain,
            train_dice=train_dice,
            val_dice=dice_values,
            seconds_per_epoch=(training_time_seconds / len(train_loss)
                               if training_time_seconds and train_loss else None),
        )

        severity = result["severity"]
        recommendations = result.get("recommendations", [])
        findings = result["findings"]
        suggestions = result["suggestions"]

        severity_colors = {
            "good":     (34,  139, 34),
            "warning":  (210, 140, 0),
            "critical": (180, 30,  30),
        }
        banner_rgb = severity_colors[severity]

        # ------------------------------------------------------------------
        # Build PDF
        # ------------------------------------------------------------------

        def _safe(text: str) -> str:
            """Replace non-latin-1 characters so Helvetica doesn't choke."""
            return text.encode("latin-1", errors="replace").decode("latin-1")

        def _section_header(title: str):
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_fill_color(230, 230, 230)
            pdf.set_text_color(0, 0, 0)
            pdf.cell(page_w, 7, _safe(title), border=0, ln=True, fill=True)
            pdf.ln(2)

        def _meta_table(rows: list[tuple[str, str]]):
            col_w = page_w / 2
            for i, (label, value) in enumerate(rows):
                fill = i % 2 == 0
                pdf.set_fill_color(245, 245, 245) if fill else pdf.set_fill_color(255, 255, 255)
                pdf.set_font("Helvetica", "B", 10)
                pdf.set_text_color(0, 0, 0)
                pdf.cell(col_w, 6, _safe(f"  {label}"), border=0, fill=fill)
                pdf.set_font("Helvetica", "", 10)
                pdf.cell(col_w, 6, _safe(str(value)), border=0, ln=True, fill=fill)
            pdf.ln(6)

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_margins(15, 15, 15)
        page_w = pdf.w - 30

        # --- Header banner ---
        pdf.set_fill_color(*banner_rgb)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(page_w, 12, _safe(f"{APP_DISPLAY_NAME}  -  Training Diagnostic Report"), border=0, ln=True, align="C", fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(4)

        # --- Status badge ---
        pdf.set_fill_color(*banner_rgb)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(page_w, 8, _safe(f"Overall Status: {severity.upper()}"), border=0, ln=True, align="C", fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(6)

        def _f(v, fmt="{:.4f}"):
            return fmt.format(v) if v is not None else "N/A"

        # State what moving off 0.50 is worth, rather than a bare reference the
        # reader has to evaluate against a row further up. Below
        # MIN_VAL_IMAGES_FOR_THRESHOLD the threshold is set by the few dozen
        # boundary pixels that survive validation pixel subsampling, so the
        # report says so instead of quoting a number that will not reproduce.
        if num_val_images is not None and num_val_images < MIN_VAL_IMAGES_FOR_THRESHOLD:
            _thr_note = f"not resolvable, {num_val_images} val images"
        elif _thr_gain is not None:
            _thr_note = f"{float(_d_opt) - float(_d_half):+.3f} Dice vs 0.50"
        else:
            _thr_note = "0.50 = calibrated"

        # --- Saved model (best checkpoint) ---
        if best_eval:
            _section_header(f"Saved Model: Best Checkpoint (epoch {best_eval.get('epoch')}, "
                            f"lowest validation loss)")
            _meta_table([
                ("Checkpoint File",          best_eval.get("checkpoint_file") or "N/A"),
                ("Val Dice (target)",        _f(best_eval.get("dice"))),
                ("Val IoU (target)",         _f(best_eval.get("iou"))),
                ("Val Precision (target)",   _f(best_eval.get("precision"))),
                ("Val Recall (target)",      _f(best_eval.get("recall"))),
                ("Average Precision (PR)",   _f(best_eval.get("average_precision"))),
                ("Val Loss",                 _f(best_eval.get("val_loss"))),
                ("Dice @ F1-opt thr",        f"{_f(best_eval.get('dice_at_f1_optimal_threshold'))} "
                                             f"(thr {_f(best_eval.get('f1_optimal_threshold'), '{:.2f}')}; "
                                             f"{_thr_note})"),
                ("Pixel Accuracy (incl. background)", _f(best_eval.get("pixel_accuracy"))),
            ])

        # --- Training Summary ---
        _section_header("Training Summary (final epoch, for reference)")
        meta_rows = [
            ("Site",               site_name or "N/A"),
            ("Model",              model_type or "N/A"),
            ("Learning Rate",      f"{lr:.5f}" if lr is not None else "N/A"),
            ("Epochs Completed",   str(len(val_acc))),
            ("Final Train Loss",     f"{train_loss[-1]:.4f}" if train_loss else "N/A"),
            ("Final Val Loss",       f"{val_loss[-1]:.4f}"   if val_loss  else "N/A"),
        ]
        if dice_values:
            meta_rows.append(("Final Val Dice", f"{float(dice_values[-1]):.4f}"))
        if miou_values:
            meta_rows.append(("Final Pooled IoU (target)", f"{float(miou_values[-1]):.4f}"))
        meta_rows.append(("Final Train Pixel Acc (incl. bg)", f"{train_acc[-1]:.4f}" if train_acc else "N/A"))
        meta_rows.append(("Final Val Pixel Acc (incl. bg)", f"{val_acc[-1]:.4f}" if val_acc else "N/A"))
        if val_best_threshold is not None and not best_eval:
            _thr = f"{val_best_threshold:.2f}"
            _d = f"{val_dice_best_threshold:.4f}" if val_dice_best_threshold is not None else "N/A"
            if check_threshold_calibration:
                meta_rows.append(("Dice @ F1-opt thr", f"{_d} (thr {_thr}; {_thr_note})"))
            else:
                meta_rows.append(("Dice @ F1-opt thr", f"{_d} (thr {_thr})"))
        if time_breakdown and any(v is not None for v in time_breakdown.values()):
            def _fmt(v):
                if v is None: return "N/A"
                v = int(round(v)); return f"{v // 60}m {v % 60:02d}s"
            meta_rows.append(("Time encode / train / val",
                              f"{_fmt(time_breakdown.get('encode'))} / {_fmt(time_breakdown.get('train'))} / {_fmt(time_breakdown.get('validate'))}"))
        if weight_decay is not None:
            meta_rows.append(("Weight Decay", str(weight_decay)))
        if batch_size is not None:
            meta_rows.append(("Batch Size", str(batch_size)))
        if config is not None:
            # Short rows: the value column does not wrap.
            from appcore.ml_core.augmentation import augmentation_settings
            _aug = augmentation_settings(config)
            if _aug["use_augmentation"]:
                _flips = [n for n, k in (("horizontal", "aug_horizontal_flip"), ("vertical", "aug_vertical_flip"))
                          if _aug[k] > 0]
                meta_rows.append(("Augmentation", f"On, {_aug['augmentation_percent']:g}% of images per epoch"))
                meta_rows.append(("Augmentation flips", ", ".join(_flips) if _flips else "none"))
                meta_rows.append(("Rotation / brightness / contrast",
                                  f"\u00b1{_aug['aug_rotation']:g}\u00b0 / \u00b1{100 * _aug['aug_brightness']:g}% / "
                                  f"\u00b1{100 * _aug['aug_contrast']:g}%"))
            else:
                meta_rows.append(("Augmentation", "Off"))
            if config.get("segformer_input_size") is not None:
                from appcore.ml_core import segformer_sizing
                meta_rows.append(("Input size", segformer_sizing.describe(config["segformer_input_size"])))
        if best_epoch is not None:
            meta_rows.append(("Best Checkpoint Epoch", str(best_epoch)))
        if best_val_acc is not None and not best_eval:
            meta_rows.append(("Best Val Pixel Acc (incl. bg)", f"{best_val_acc:.4f}"))
        if early_stopped:
            stop_ep = str(early_stop_epoch) if early_stop_epoch is not None else "unknown"
            meta_rows.append(("Early Stopping",        f"Triggered at epoch {stop_ep}"))
        if training_time_seconds is not None:
            h = int(training_time_seconds // 3600)
            m = int((training_time_seconds % 3600) // 60)
            s = int(training_time_seconds % 60)
            if h > 0:
                time_str = f"{h}h {m}m {s}s"
            elif m > 0:
                time_str = f"{m}m {s}s"
            else:
                time_str = f"{s}s"
            meta_rows.append(("Training Time", time_str))
        _meta_table(meta_rows)

        # --- Dataset Info ---
        if num_train_images is not None or num_val_images is not None:
            _section_header("Dataset")
            ds_rows = []
            if num_train_images is not None:
                ds_rows.append(("Training Images", str(num_train_images)))
            if num_val_images is not None:
                ds_rows.append(("Validation Images", str(num_val_images)))
            for split in ("train", "val"):
                st = (foreground_stats or {}).get(split) or {}
                if st.get("count"):
                    ds_rows.append((f"Target Pixel Fraction ({split})",
                                    f"mean {st['mean']:.4f}, median {st['median']:.4f}, "
                                    f"std {st['std']:.4f}"))
            _meta_table(ds_rows)

        # --- Platform (where the model was trained) ---
        from appcore.ml_core import device_utils
        _plat = platform or device_utils.platform_info()
        _section_header("Platform")
        _meta_table([(label, str(_plat.get(key, "N/A"))) for key, label in device_utils.PLATFORM_LABELS])

        # --- Model Parameters (SAM2-specific) ---
        if blob_radius_pct is not None:
            _section_header("Model Parameters")
            param_rows = [("Blob Filter Radius", f"{blob_radius_pct:.1f}% of image diagonal")]

            _meta_table(param_rows)

        # --- Annotation Labels ---
        cats_to_show = categories if categories is not None else self.categories
        if cats_to_show:
            _section_header("Annotation Categories")
            sorted_cats = sorted(cats_to_show, key=lambda c: c["id"])
            label_rows = [(f"ID {c['id']}", c["name"]) for c in sorted_cats]
            label_rows.insert(0, ("Total Categories", str(len(sorted_cats))))
            _meta_table(label_rows)

        # --- Findings ---
        _section_header("Findings")
        finding_colors = {
            "good":     (34,  139, 34),
            "warning":  (210, 140, 0),
            "critical": (180, 30,  30),
        }
        badge_labels = {"good": "OK", "warning": "WARNING", "critical": "CRITICAL"}

        for sev, msg in findings:
            r, g, b = finding_colors[sev]
            badge_w = 22
            pdf.set_fill_color(r, g, b)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 8)
            pdf.cell(badge_w, 7, _safe(badge_labels[sev]), border=0, fill=True, align="C")
            pdf.set_text_color(0, 0, 0)
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(page_w - badge_w, 7, _safe(f"  {msg}"), border=0)
            pdf.ln(1)
        pdf.ln(4)

        # --- Suggestions ---
        if suggestions:
            _section_header("Suggestions")
            pdf.set_font("Helvetica", "", 10)
            for i, s in enumerate(suggestions, 1):
                pdf.set_x(15)
                pdf.multi_cell(page_w, 6, _safe(f"  {i}.  {s}"), border=0)
                pdf.ln(1)
            pdf.ln(4)

        # --- Recommended settings for next run ---
        if recommendations:
            _section_header("Recommended Settings for Next Run")
            for r in recommendations:
                pdf.set_x(15)
                pdf.set_font("Helvetica", "B", 10)
                head = (f"  {r['key']}" if r['current'] == r['suggested']
                        else f"  {r['key']}:  {r['current']}  ->  {r['suggested']}")
                pdf.multi_cell(page_w, 6, _safe(head), border=0)
                pdf.set_x(15)
                pdf.set_font("Helvetica", "", 9)
                pdf.multi_cell(page_w, 5, _safe(f"      {r['reason']}"), border=0)
                pdf.ln(2)
            pdf.ln(4)

        # --- Embedded graphs ---
        if graph_paths:
            valid_graphs = [p for p in graph_paths if p and os.path.isfile(p)]
            if valid_graphs:
                _section_header("Training Graphs")
                pdf.ln(2)
                for img_path in valid_graphs:
                    img_w = page_w
                    img_h = img_w * 0.67
                    if pdf.get_y() + img_h > pdf.h - 20:
                        pdf.add_page()
                    pdf.image(img_path, x=15, w=img_w, h=img_h)
                    pdf.ln(6)

        # --- Footer ---
        pdf.set_y(-15)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(128, 128, 128)
        pdf.cell(page_w, 5, _safe(
            f"Generated by {APP_DISPLAY_NAME}  |  {self.formatted_time}  |  Site: {site_name}"
            + (f"  |  Model: {model_type}" if model_type else "")
        ), align="C")

        # --- Save PDF ---
        lr_str = f"_lr{lr:.5f}" if lr is not None else ""
        pdf_filename = f"{self.formatted_time}_{site_name}_Training_Report{lr_str}.pdf"
        pdf_path = os.path.join(self.models_folder, pdf_filename)

        try:
            pdf.output(pdf_path)
            print(f"Training report saved to {pdf_path}")
        except OSError as e:
            print(f"[save_training_report] Could not write PDF: {e}")

        return result

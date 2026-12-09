#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 8, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# augmentation.py
#
# Training augmentation settings shared by SegFormer and SAM2, and the SAM2
# augmentation itself.
#
# Settings (site_config keys; defaults in ModelConfigManager):
#   use_augmentation       on/off (default off)
#   augmentation_percent   percent of training images augmented each epoch
#   aug_horizontal_flip    chance an augmented image is mirrored left-right
#   aug_vertical_flip      chance an augmented image is flipped upside down
#   aug_rotation           largest rotation, degrees either way
#   aug_brightness         largest brightness change, fraction either way
#   aug_contrast           largest contrast change, fraction either way
#
# SegFormer applies these through segformer_trainer.apply_augmentation. SAM2
# uses augment_image_mask() and transform_points() below: the image and its
# ground-truth mask get the same flips and rotation, the image alone gets the
# brightness and contrast change, and any fixed prompt points are moved with
# the image.

import math

import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF

from appcore.dialogs.ML_image_processing.model_config_manager import ModelConfigManager

AUGMENTATION_KEYS = ("use_augmentation", "augmentation_percent", "aug_horizontal_flip",
                     "aug_vertical_flip", "aug_rotation", "aug_brightness", "aug_contrast")


# ======================================================================================================================
# Settings
# ======================================================================================================================
def augmentation_settings(config) -> dict:
    """The augmentation settings in `config` (a site_config dict), with defaults for missing keys."""
    config = config or {}
    D = ModelConfigManager.get_default

    def val(key):
        v = config.get(key)
        return D(key) if v is None else v

    return {
        "use_augmentation": bool(val("use_augmentation")),
        "augmentation_percent": float(val("augmentation_percent")),
        "aug_horizontal_flip": float(val("aug_horizontal_flip")),
        "aug_vertical_flip": float(val("aug_vertical_flip")),
        "aug_rotation": float(val("aug_rotation")),
        "aug_brightness": float(val("aug_brightness")),
        "aug_contrast": float(val("aug_contrast")),
    }


def augmentation_summary(settings) -> str:
    """One line for training reports and model cards."""
    if not settings:
        return "Not recorded"
    if not settings.get("use_augmentation"):
        return "Off"
    flips = [name for name, key in (("horizontal", "aug_horizontal_flip"), ("vertical", "aug_vertical_flip"))
             if float(settings.get(key) or 0) > 0]
    parts = [f"{float(settings.get('augmentation_percent', 0)):g}% of training images per epoch",
             "flips: " + (", ".join(flips) if flips else "none"),
             f"rotation ±{float(settings.get('aug_rotation', 0)):g}°",
             f"brightness ±{100 * float(settings.get('aug_brightness', 0)):g}%",
             f"contrast ±{100 * float(settings.get('aug_contrast', 0)):g}%"]
    return "On: " + "; ".join(parts)


def pick_images_to_augment(images, settings, rng) -> set:
    """The images to augment this epoch: augmentation_percent of `images`, drawn anew each call."""
    images = list(images)
    if not settings.get("use_augmentation") or not images:
        return set()
    n = int(round(len(images) * float(settings["augmentation_percent"]) / 100.0))
    n = max(0, min(len(images), n))
    return set(rng.sample(images, n))


# ======================================================================================================================
# SAM2: one augmentation applied to an image, its mask and its prompt points
# ======================================================================================================================
def draw_params(settings, rng) -> dict:
    """Random flips, rotation, brightness and contrast for one image (ranges from `settings`)."""
    rot = float(settings["aug_rotation"])
    bri = float(settings["aug_brightness"])
    con = float(settings["aug_contrast"])
    return {
        "hflip": rng.random() < float(settings["aug_horizontal_flip"]),
        "vflip": rng.random() < float(settings["aug_vertical_flip"]),
        "angle": rng.uniform(-rot, rot) if rot > 0 else 0.0,
        "brightness": 1.0 + rng.uniform(-bri, bri) if bri > 0 else 1.0,
        "contrast": 1.0 + rng.uniform(-con, con) if con > 0 else 1.0,
    }


def augment_image_mask(image, mask, params):
    """
    Apply `params` to an RGB image (H, W, 3 uint8) and its mask (H, W).
    Flips and rotation move image and mask together (mask with nearest-neighbor,
    so labels stay 0/1); brightness and contrast change the image only.
    Returns (image uint8, mask uint8), same size as the input.
    """
    img = Image.fromarray(np.asarray(image, dtype=np.uint8))
    msk = Image.fromarray(np.asarray(mask, dtype=np.uint8))
    if params["hflip"]:
        img, msk = TF.hflip(img), TF.hflip(msk)
    if params["vflip"]:
        img, msk = TF.vflip(img), TF.vflip(msk)
    if params["angle"]:
        img = TF.rotate(img, params["angle"], interpolation=TF.InterpolationMode.BILINEAR)
        msk = TF.rotate(msk, params["angle"], interpolation=TF.InterpolationMode.NEAREST)
    if params["brightness"] != 1.0:
        img = TF.adjust_brightness(img, params["brightness"])
    if params["contrast"] != 1.0:
        img = TF.adjust_contrast(img, params["contrast"])
    return np.array(img, dtype=np.uint8), np.array(msk, dtype=np.uint8)


def transform_points(points, params, width, height):
    """
    Move pixel points [[x, y], ...] the way augment_image_mask() moves the image.
    Returns (moved points, indices of the input points kept); points that end up
    outside the image after rotation are dropped.
    """
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    a = math.radians(params["angle"])
    cos_a, sin_a = math.cos(a), math.sin(a)
    out, kept = [], []
    for i, (x, y) in enumerate(points):
        x, y = float(x), float(y)
        if params["hflip"]:
            x = (width - 1) - x
        if params["vflip"]:
            y = (height - 1) - y
        if params["angle"]:
            dx, dy = x - cx, y - cy
            # Counterclockwise on screen (y points down), as TF.rotate turns the image.
            x, y = cx + dx * cos_a + dy * sin_a, cy - dx * sin_a + dy * cos_a
        if 0 <= x <= width - 1 and 0 <= y <= height - 1:
            out.append([x, y])
            kept.append(i)
    return out, kept


def mask_region_centers(mask):
    """Centers [[x, y], ...] of the separate regions of a 0/1 mask (the SAM2 GT prompts)."""
    import cv2
    n, labels = cv2.connectedComponents(np.asarray(mask, dtype=np.uint8))
    centers = []
    for lbl in range(1, n):
        ys, xs = np.nonzero(labels == lbl)
        if xs.size:
            centers.append([float(xs.mean()), float(ys.mean())])
    return centers

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 8, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# segformer_sizing.py
#
# The size SegFormer sees each image at, shared by training, inference and the
# SegFormer -> SAM2 training masks so all three use the same rule.
#
# Setting (site_config key; default in ModelConfigManager):
#   segformer_input_size   largest long side (px) an image is given to SegFormer at
#
# Rule: the image keeps its aspect ratio. Its long side becomes the setting, or
# stays at its own length when that is smaller (images are never enlarged).
# Both sides are then rounded to a multiple of SIZE_MULTIPLE, the total stride
# of SegFormer's encoder, so every stage divides evenly.
#
# Checkpoints saved before this setting existed were trained on images squashed
# to LEGACY_SQUARE_SIZE x LEGACY_SQUARE_SIZE; inference uses that size for them.

SIZE_MULTIPLE = 32          # SegFormer encoder total stride (4 stages: 4, 2, 2, 2)
OUTPUT_STRIDE = 4           # SegFormer predicts at 1/4 of its input size
LEGACY_SQUARE_SIZE = 512    # fixed square input used before segformer_input_size existed

# Checkpoint keys
CKPT_INPUT_SIZE = "segformer_input_size"
CKPT_SIZE_RULE = "segformer_size_rule"
SIZE_RULE_KEEP_ASPECT = "long_side_keep_aspect"


def _round_to_multiple(value: float) -> int:
    return max(SIZE_MULTIPLE, int(round(value / SIZE_MULTIPLE)) * SIZE_MULTIPLE)


def input_size(width: int, height: int, max_long_side) -> tuple:
    """
    (width, height) SegFormer sees a width x height image at.

    max_long_side: the segformer_input_size setting. None means a checkpoint
    from before the setting existed: the old fixed square size is returned.
    """
    if max_long_side is None:
        return LEGACY_SQUARE_SIZE, LEGACY_SQUARE_SIZE
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"Image size must be positive; got {width} x {height}.")
    max_long_side = int(max_long_side)
    if max_long_side < SIZE_MULTIPLE:
        raise ValueError(f"segformer_input_size must be at least {SIZE_MULTIPLE}; got {max_long_side}.")
    scale = min(1.0, max_long_side / float(max(width, height)))
    return _round_to_multiple(width * scale), _round_to_multiple(height * scale)


def output_size(width: int, height: int, max_long_side) -> tuple:
    """(width, height) of SegFormer's prediction for a width x height image."""
    w, h = input_size(width, height, max_long_side)
    return w // OUTPUT_STRIDE, h // OUTPUT_STRIDE


def checkpoint_input_size(ckpt: dict):
    """
    The segformer_input_size a checkpoint was trained with, or None for a
    checkpoint saved before the setting existed (square LEGACY_SQUARE_SIZE input).
    """
    if not isinstance(ckpt, dict) or ckpt.get(CKPT_SIZE_RULE) != SIZE_RULE_KEEP_ASPECT:
        return None
    value = ckpt.get(CKPT_INPUT_SIZE)
    return int(value) if value is not None else None


def describe(max_long_side) -> str:
    """Text for model cards and reports."""
    if max_long_side is None:
        return f"{LEGACY_SQUARE_SIZE} x {LEGACY_SQUARE_SIZE} square"
    return f"{int(max_long_side)} px long side (aspect kept)"

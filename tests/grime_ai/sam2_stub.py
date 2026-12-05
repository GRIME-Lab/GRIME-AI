#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Puts the stand-in sam2 package (fake_sam2) in place of the real one for a group of tests.

The package is copied to a temporary folder with a freshly saved base checkpoint at
checkpoints/sam2.1_hiera_large.pt, where GRIME AI looks for it. Any real sam2 already imported is set aside and
restored afterwards, together with the GRIME AI modules that import sam2, so other tests are not affected.
"""
import contextlib
import importlib
import shutil
import sys
from pathlib import Path

FAKE = Path(__file__).parent / "fake_sam2"
# GRIME AI modules that import sam2 when they load; reloaded against the stand-in.
DEPENDENTS = ("ml_core.sam2_trainer", "ml_core.sam2_inference_engine", "ml_core.ml_image_segmentation")


def _drop(names):
    out = {}
    for key in list(sys.modules):
        if key in names or any(key.startswith(n + ".") for n in names):
            out[key] = sys.modules.pop(key)
    return out


@contextlib.contextmanager
def fake_sam2(folder):
    import torch
    root = Path(folder) / "fake_sam2"
    shutil.copytree(FAKE, root)
    dependents = [p + "." + d for p in ("GRIME_AI", "appcore") for d in DEPENDENTS]
    saved = _drop(["sam2"] + dependents)
    sys.path.insert(0, str(root))
    try:
        importlib.invalidate_caches()
        from sam2.modeling.sam2_base import SAM2Base
        torch.manual_seed(0)
        (root / "sam2" / "checkpoints").mkdir()
        torch.save({"model": SAM2Base().state_dict()}, root / "sam2" / "checkpoints" / "sam2.1_hiera_large.pt")
        yield root
    finally:
        _drop(["sam2"] + dependents)
        sys.path.remove(str(root))
        sys.modules.update(saved)

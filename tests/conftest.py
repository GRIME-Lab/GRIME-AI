#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Oct 29, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Shared test setup: make the src/ packages importable and keep Qt headless."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import GRIME_AI  # noqa: E402  registers the appcore import alias used inside the package


@pytest.fixture
def rng():
    """Seeded random generator so every run sees the same synthetic images."""
    return np.random.default_rng(12345)


@pytest.fixture
def textured_image(rng):
    """Sharp, mid-brightness, full-contrast 8-bit grayscale image (256 x 256)."""
    return rng.integers(0, 256, size=(256, 256), dtype=np.uint8)


@pytest.fixture
def without_sam2_package():
    """The SAM2 trainer and engine import the sam2 package when they load. Where it is not installed (CI), small
    stand-in modules let them import; the tests replace the network itself. The stand-ins, and the SAM2 modules
    imported under them, are removed after the test, so later tests import the real modules as before."""
    import importlib.util
    import types
    try:
        installed = "sam2" in sys.modules or importlib.util.find_spec("sam2") is not None
    except ValueError:            # a "sam2" module without a spec is already in sys.modules
        installed = True
    except ImportError:
        installed = False
    if installed:
        yield
        return
    pred = types.ModuleType("sam2.sam2_image_predictor")
    pred.SAM2ImagePredictor = lambda model: object()
    base = types.ModuleType("sam2.modeling.sam2_base")
    base.__file__ = "<sam2 stand-in>"
    modeling = types.ModuleType("sam2.modeling")
    modeling.__path__, modeling.sam2_base = [], base
    pkg = types.ModuleType("sam2")
    pkg.__path__, pkg.modeling, pkg.sam2_image_predictor = [], modeling, pred
    stand_ins = {"sam2": pkg, "sam2.modeling": modeling, "sam2.modeling.sam2_base": base,
                 "sam2.sam2_image_predictor": pred}
    users = [f"{p}.ml_core.{m}" for p in ("appcore", "GRIME_AI") for m in ("sam2_inference_engine", "sam2_trainer")]
    saved = {n: sys.modules.pop(n) for n in users if n in sys.modules}
    sys.modules.update(stand_ins)
    try:
        yield
    finally:
        for n in list(stand_ins) + users:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
        for n in users:
            parent, _, child = n.rpartition(".")
            if parent in sys.modules:
                if n in saved:
                    setattr(sys.modules[parent], child, saved[n])
                elif hasattr(sys.modules[parent], child):
                    delattr(sys.modules[parent], child)


@pytest.fixture
def user_root(tmp_path, monkeypatch):
    """Point GRIME AI's Documents/GRIME-AI folders at a temporary folder, so tests never read or
    write the real settings, recipes, models or downloads."""
    import importlib
    root = tmp_path / "GRIME-AI"
    folders = {"USER_ROOT": root, "SETTINGS_DIR": root / "Settings", "MODELS_DIR": root / "Models",
               "ARTIFACTS_DIR": root / "Artifacts", "DOWNLOADS_DIR": root / "Downloads",
               "SCRATCHPAD_DIR": root / "Scratchpad", "PLUGINS_DIR": root / "plugins"}
    for name in ("GRIME_AI.app_identity", "GRIME_AI.Save_Utils", "GRIME_AI.App_Utils"):
        module = importlib.import_module(name)
        for attr, value in folders.items():
            if hasattr(module, attr):
                monkeypatch.setattr(module, attr, value)
    return root

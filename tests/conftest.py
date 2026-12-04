#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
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

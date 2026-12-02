#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John Edward Stranzl, Jr.
# Affiliation(s): University of Nebraska-Lincoln
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

# plugin_lib/ocr.py
#
# One EasyOCR reader for every plugin (Extract Gauge Measurements, Image Timestamp
# Sidecar), built once and kept: loading the models takes seconds and about 100 MB.
#
# Models live beside the plugins folder, under the application's user root, so this
# works for any build without naming the application here. Sets left by other tools
# are used where they are, rather than downloading a second copy. Deployments that
# pre-install the models (conda, Docker, an air-gapped machine) set
#   EASYOCR_MODEL_PATH      the folder holding craft_mlt_25k.pth and english_g2.pth
#   EASYOCR_ALLOW_DOWNLOAD  0 forbids fetching them at runtime

import os
from pathlib import Path

try:
    from appcore.app_identity import PLUGINS_DIR
    USER_ROOT = Path(str(PLUGINS_DIR)).parent
except Exception:
    USER_ROOT = Path(__file__).resolve().parent.parent.parent      # beside the plugins folder

OCR_LANGUAGES = ["en"]
MODEL_FILE_SUFFIX = ".pth"

EASYOCR_MODEL_DIR = str(USER_ROOT / "EasyOCR")
EASYOCR_ENV_DIR = os.environ.get("EASYOCR_MODEL_PATH", "")
EASYOCR_ALLOW_DOWNLOAD = os.environ.get("EASYOCR_ALLOW_DOWNLOAD", "1").strip().lower() \
    not in ("0", "false", "no", "off")
EASYOCR_SEARCH_DIRS = [
    EASYOCR_ENV_DIR,
    EASYOCR_MODEL_DIR,
    str(Path.home() / "Documents" / "GRIME-AI" / "EasyOCR"),
    str(Path.home() / "Documents" / "OpsiLumAI" / "EasyOCR"),
    str(Path.home() / ".EasyOCR" / "model"),
]

_reader = None
_download_approved = False          # set by a GUI when the user agrees to fetch the models


def easyocr_model_dir():
    """The first folder holding EasyOCR model files, or None if there is none."""
    for folder in EASYOCR_SEARCH_DIRS:
        try:
            if os.path.isdir(folder) and any(f.endswith(MODEL_FILE_SUFFIX) for f in os.listdir(folder)):
                return folder
        except Exception:
            continue
    return None


def approve_model_download(approved=True):
    """Allow (or forbid) fetching the models on the next get_reader call that needs them."""
    global _download_approved
    _download_approved = bool(approved)


def get_reader(allow_download=None):
    """
    The shared EasyOCR reader, using whichever model folder already has the models.
    With none found, the models are fetched once into EASYOCR_MODEL_DIR when
    downloading is allowed (allow_download, or by default EASYOCR_ALLOW_DOWNLOAD and
    the user's approval); otherwise FileNotFoundError says where to put them.
    """
    global _reader
    if _reader is None:
        import easyocr
        if allow_download is None:
            allow_download = EASYOCR_ALLOW_DOWNLOAD and _download_approved
        folder = easyocr_model_dir()
        download = folder is None and allow_download
        if folder is None:
            if not allow_download:
                raise FileNotFoundError(
                    "EasyOCR models were not found and were not downloaded. "
                    "Put craft_mlt_25k.pth and english_g2.pth in "
                    + (EASYOCR_ENV_DIR or EASYOCR_MODEL_DIR)
                    + ", or set EASYOCR_MODEL_PATH to the folder holding them.")
            folder = EASYOCR_MODEL_DIR
            os.makedirs(folder, exist_ok=True)
        _reader = easyocr.Reader(OCR_LANGUAGES, gpu=False, verbose=False,
                                 model_storage_directory=folder, download_enabled=download)
    return _reader

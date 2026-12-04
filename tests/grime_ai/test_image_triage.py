#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Image triage without the GUI: flagging, moving, the CSV/XLSX/JSON report, and image alignment,
on synthetic images whose answers are known. Runs in a temporary GRIME-AI folder."""
import csv
import json

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook

from GRIME_AI.ImageTriage import ImageTriage

HEADER = ['Blur Score (frequency-based)', 'Blur Attrib.', 'Blur Score (edge-based)', 'Brightness',
          'Brightness Attrib.', 'Overexposed Area (%)', 'Overexposed Attrib.', 'Dominant Color (%)',
          'Color Balance Attrib.', 'Quality', 'Rotation', 'H. Shift', 'V. Shift', 'Filename', 'Moved']


def scene(seed=0, h=240, w=320):
    """Blocky texture with mid-range brightness: sharp, neither dark nor bright."""
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 216, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def save(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return path


@pytest.fixture
def folder(tmp_path, user_root):
    d = tmp_path / "images"
    d.mkdir()
    save(d / "a_good.png", scene())
    save(d / "b_dark.png", np.full((240, 320, 3), 5, np.uint8))
    save(d / "c_bright.png", np.full((240, 320, 3), 250, np.uint8))
    (d / "notes.txt").write_text("not an image")
    return d


def run(folder, **kw):
    args = dict(folder=str(folder), bFetchRecursive=False, brightnessMin=30, brightnessMAX=220,
                bCreateReport=True, bMoveImages=False, bCorrectAlignment=False, bSavePolylines=False,
                strReferenceImageFilename="", rotationThreshold=1.0, use_fft_blur=False, use_laplacian=True,
                laplacian_threshold=50.0)
    args.update(kw)
    ImageTriage(show_gui=False).cleanImages(**args)


def report(folder, ext):
    files = list(folder.glob(f"ImageTriage_*{ext}"))
    assert len(files) == 1, files
    return files[0]


def read_csv(folder):
    with open(report(folder, ".csv"), newline="") as fh:
        rows = list(csv.reader(fh, skipinitialspace=True))
    return rows[0], rows[1:]


def test_report_flags_dark_and_bright_images(folder):
    run(folder)
    header, rows = read_csv(folder)
    assert header == HEADER
    by_name = {r[13].split('"')[3]: r for r in rows}    # =HYPERLINK("path", "name")
    assert set(by_name) == {"a_good.png", "b_dark.png", "c_bright.png"}
    assert by_name["a_good.png"][9] == "Nominal" and by_name["a_good.png"][1] == "Nominal"
    assert by_name["b_dark.png"][4] == "Too Dark" and by_name["b_dark.png"][9] == "Review"
    assert by_name["c_bright.png"][4] == "Too Bright"
    assert all(r[14] == "N" for r in rows)
    assert by_name["a_good.png"][0] == ""      # FFT blur not run


def test_xlsx_and_settings_sidecar(folder):
    run(folder)
    wb = load_workbook(report(folder, ".xlsx"))
    ws = wb["Triage Results"]
    assert [c.value for c in ws[1]] == HEADER and ws.max_row == 4
    assert ws.cell(2, 14).value == "a_good.png" and ws.cell(2, 14).hyperlink.target.endswith("a_good.png")
    settings = {r[0].value: r[1].value for r in wb["Triage Settings"].iter_rows(min_row=2)}
    assert settings["images_processed"] == 3 and settings["images_flagged"] == 2
    sidecar = json.loads(report(folder, "_settings.json").read_text())
    assert sidecar["brightness_min"] == 30 and sidecar["use_fft_blur"] is False
    assert sidecar["software_version"] and sidecar["focus_roi"] is None


def test_flagged_images_are_moved(folder):
    run(folder, bMoveImages=True)
    moved = sorted(p.name for p in (folder / "MovedImages").iterdir())
    assert moved == ["b_dark.png", "c_bright.png"]
    assert (folder / "a_good.png").exists()
    _, rows = read_csv(folder)
    assert sorted(r[14] for r in rows) == ["N", "Y", "Y"]
    assert all("MovedImages" in r[13] for r in rows if r[14] == "Y")


def test_no_report_and_nothing_flagged(tmp_path, user_root, capsys):
    d = tmp_path / "ok"
    d.mkdir()
    save(d / "a.png", scene())
    run(d, bCreateReport=False)
    assert sorted(p.name for p in d.iterdir()) == ["a.png"]
    assert "No poor-quality images found." in capsys.readouterr().out


def test_recursive_search(tmp_path, user_root):
    d = tmp_path / "top"
    (d / "sub").mkdir(parents=True)
    save(d / "sub" / "dark.png", np.full((60, 80, 3), 5, np.uint8))
    run(d, bFetchRecursive=False)
    assert read_csv(d)[1] == []
    for f in d.glob("ImageTriage_*"):
        f.unlink()
    run(d, bFetchRecursive=True, bMoveImages=True)
    assert (d / "sub" / "MovedImages" / "dark.png").exists()


# ----------------------------------------------------------------------------------------------------------------------
# Alignment
# ----------------------------------------------------------------------------------------------------------------------
def test_shift_of_translated_image():
    ref = scene(1)
    moved = np.zeros_like(ref)
    moved[:, 12:] = ref[:, :-12]                     # 12 pixels to the right
    gray = cv2.cvtColor(moved, cv2.COLOR_RGB2GRAY)
    dx, dy = ImageTriage(show_gui=False).checkImageShift(ref, gray)
    assert dx == pytest.approx(12, abs=1.0) and dy == pytest.approx(0, abs=1.0)


def test_alignment_of_rotated_image_leaves_input_unchanged():
    ref = scene(2)
    h, w = ref.shape[:2]
    rot = cv2.warpAffine(ref, cv2.getRotationMatrix2D((w / 2, h / 2), 5, 1.0), (w, h))
    before = rot.copy()
    angle, poly, warp = ImageTriage(show_gui=False).checkImageAlignment(ref, rot)
    assert abs(angle) == pytest.approx(5, abs=1.0)
    assert warp.shape == rot.shape and poly.shape[1] == 2 * w
    np.testing.assert_array_equal(rot, before)


def test_featureless_images_do_not_stop_alignment():
    flat = np.full((120, 160, 3), 128, np.uint8)
    t = ImageTriage(show_gui=False)
    assert t.checkImageShift(scene(), cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)) == (0.0, 0.0)
    assert t.checkImageAlignment(scene(), flat) == (0.0, None, None)


def test_triage_with_alignment_writes_poly_and_warp(folder, tmp_path):
    ref = save(tmp_path / "ref.png", scene())
    h, w = 240, 320
    save(folder / "d_rotated.png", cv2.warpAffine(scene(), cv2.getRotationMatrix2D((w / 2, h / 2), 4, 1.0), (w, h)))
    run(folder, bCorrectAlignment=True, bSavePolylines=True, strReferenceImageFilename=str(ref))
    assert (folder / "warp" / "d_rotated.png_align.jpg").exists()
    poly = {p.name for p in (folder / "poly").iterdir()}
    assert {"a_good.png_poly.jpg", "d_rotated.png_poly.jpg"} <= poly
    _, rows = read_csv(folder)
    rotated = next(r for r in rows if "d_rotated.png" in r[13])
    assert abs(float(rotated[10])) == pytest.approx(4, abs=1.0)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 4, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Color segmentation feature export: masks, masked texture, column layout, CSV rows and the XLSX workbook,
checked on synthetic images whose answers are known."""
import csv
import io
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook

import GRIME_AI.dialogs.color_segmentation.color_seg_feature_export as fx
from GRIME_AI.Texture import GLCMTexture
from GRIME_AI.vegetation_indices import GreennessIndex, Vegetation_Indices

ALL_TEXTURE = {"glcm": True, "gabor": True, "lbp": True, "wavelet": True, "fourier": True}
ALL_FLAGS = {"wholeImage": True, "ROI": True, "Intensity": True, "ShannonEntropy": True,
             "Texture": True, "HSV": True}
IMAGE_NAME = "SITE___2026-07-01T12-00-00Z.png"   # PNG: lossless, so colors are exact


@pytest.fixture
def export():
    return fx.ColorSegFeatureExport()


def write_rgb(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return str(path)


def two_color_image(h=64, w=64):
    """Left half green (0, 200, 0), right half red (200, 0, 0)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, : w // 2] = (0, 200, 0)
    img[:, w // 2:] = (200, 0, 0)
    return img


def rect_spec(name, x, y, w, h, n_clusters=1):
    return {"name": name, "nClusters": n_clusters, "rect": (x, y, w, h), "shape": 0, "polygon": []}


# ----------------------------------------------------------------------------------------------------------------------
# Per-image masks
# ----------------------------------------------------------------------------------------------------------------------
def test_load_image_mask_binary(tmp_path):
    m = np.zeros((10, 12), np.uint8)
    m[2:5, 3:7] = 255
    cv2.imwrite(str(tmp_path / "img_mask.png"), m)
    mask, reason = fx.load_image_mask("x/img.jpg", {"folder": str(tmp_path), "value": None}, (10, 12, 3))
    assert reason is None
    assert mask.dtype == bool and mask.sum() == 12


def test_load_image_mask_class_index(tmp_path):
    m = np.zeros((10, 12), np.uint8)
    m[0:2, :] = 1
    m[5:6, :] = 2
    cv2.imwrite(str(tmp_path / "img_mask.png"), m)
    mask, _ = fx.load_image_mask("img.jpg", {"folder": str(tmp_path), "value": 2}, (10, 12))
    assert mask.sum() == 12 and mask[5].all()


def test_load_image_mask_color_file_is_converted_to_gray(tmp_path):
    m = np.zeros((8, 8, 3), np.uint8)
    m[:4] = (255, 255, 255)
    cv2.imwrite(str(tmp_path / "img_mask.png"), m)
    mask, _ = fx.load_image_mask("img.jpg", {"folder": str(tmp_path), "value": None}, (8, 8))
    assert mask.sum() == 32


@pytest.mark.parametrize("make, expected", [
    (None, "no mask file"),
    ((5, 5), "mask is 5x5, image is 12x10"),
    ((10, 12), "mask is empty"),
])
def test_load_image_mask_reasons(tmp_path, make, expected):
    if make:
        cv2.imwrite(str(tmp_path / "img_mask.png"), np.zeros(make, np.uint8))
    mask, reason = fx.load_image_mask("img.jpg", {"folder": str(tmp_path), "value": None}, (10, 12))
    assert mask is None and reason.startswith(expected)


# ----------------------------------------------------------------------------------------------------------------------
# Masked texture helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_erode_shrinks_by_kernel_and_treats_border_as_outside():
    m = np.ones((10, 10), bool)
    e = fx._erode(m, 3, 3)
    assert e.sum() == 64 and not e[0].any() and e[1:9, 1:9].all()


def test_masked_glcm_contrast_matches_unmasked_glcm(textured_image):
    full = np.ones(textured_image.shape, bool)
    assert fx._masked_glcm_contrast(textured_image, full) == \
        pytest.approx(GLCMTexture().compute_features(textured_image)["contrast"], rel=1e-9)


def test_masked_glcm_contrast_of_checkerboard():
    """Horizontal and vertical neighbors differ by 255, diagonal neighbors are equal:
    the four-direction mean is 255^2 / 2."""
    cb = (np.indices((20, 20)).sum(0) % 2 * 255).astype(np.uint8)
    assert fx._masked_glcm_contrast(cb, np.ones(cb.shape, bool)) == pytest.approx(255 ** 2 / 2)


def test_masked_glcm_ignores_pixels_outside_mask():
    """Noise outside the mask does not change the result; the inside is flat."""
    g = np.random.default_rng(0).integers(0, 256, (30, 30)).astype(np.uint8)
    g[5:25, 5:25] = 80
    m = np.zeros(g.shape, bool)
    m[5:25, 5:25] = True
    assert fx._masked_glcm_contrast(g, m) == 0.0


def test_masked_texture_with_too_few_samples_is_none():
    g = np.zeros((20, 20), np.uint8)
    m = np.zeros((20, 20), bool)
    m[0:2, 0:2] = True
    for fn in (fx._masked_glcm_contrast, fx._masked_gabor_rms, fx._masked_lbp_entropy,
               fx._masked_wavelet_detail_var, fx._masked_fourier_mean):
        assert fn(g, m) is None, fn.__name__


def test_masked_lbp_entropy_of_flat_region_is_zero():
    assert fx._masked_lbp_entropy(np.full((20, 20), 50, np.uint8), np.ones((20, 20), bool)) == 0.0


def test_masked_wavelet_detail_var_of_flat_region_is_zero():
    assert fx._masked_wavelet_detail_var(np.full((32, 32), 50, np.uint8), np.ones((32, 32), bool)) == 0.0


def test_block_all_marks_only_fully_inside_blocks():
    m = np.ones((5, 6), bool)
    m[0, 0] = False
    b = fx._block_all(m, 2)
    # 3 x 3 blocks; the first is broken by (0, 0); the last row of blocks runs past the edge
    np.testing.assert_array_equal(b, [[False, True, True], [True, True, True], [False, False, False]])


def _brute_largest_rect(m):
    best = 0
    H, W = m.shape
    for r0 in range(H):
        for r1 in range(r0 + 1, H + 1):
            for c0 in range(W):
                for c1 in range(c0 + 1, W + 1):
                    if m[r0:r1, c0:c1].all():
                        best = max(best, (r1 - r0) * (c1 - c0))
    return best


@pytest.mark.parametrize("seed", range(6))
def test_largest_inside_rect_matches_brute_force(seed):
    m = np.random.default_rng(seed).random((7, 8)) > 0.25
    r0, r1, c0, c1 = fx._largest_inside_rect(m)
    assert m[r0:r1, c0:c1].all()
    assert (r1 - r0) * (c1 - c0) == _brute_largest_rect(m)


def test_largest_inside_rect_of_full_mask_is_whole_image():
    assert fx._largest_inside_rect(np.ones((4, 9), bool)) == (0, 4, 0, 9)


def test_compute_texture_scalars_order_and_selection(export, textured_image):
    out = export.compute_texture_scalars(textured_image, {"lbp": True, "glcm": True})
    assert [n for n, _ in out] == ["GLCM_contrast", "LBP_entropy"]


def test_compute_texture_scalars_all_methods_on_flat_image(export):
    out = dict(export.compute_texture_scalars(np.full((40, 40), 9, np.uint8), ALL_TEXTURE))
    assert list(out) == [label for _, label in fx._TEXTURE_METHODS]
    for name in ("GLCM_contrast", "LBP_entropy", "Wavelet_detail_var", "Fourier_radial_mean"):
        assert out[name] == 0.0, name


def test_compute_texture_scalars_too_small_writes_placeholder(export):
    out = dict(export.compute_texture_scalars(np.zeros((3, 3), np.uint8), ALL_TEXTURE))
    assert set(out.values()) == {-999.0}


def test_compute_texture_scalars_downsamples_large_images(export, monkeypatch):
    seen = []
    monkeypatch.setattr(fx, "_masked_glcm_contrast", lambda g, m: seen.append(g.shape) or 1.0)
    export.compute_texture_scalars(np.zeros((1000, 2000), np.uint8), {"glcm": True})
    assert seen == [(256, 512)]


# ----------------------------------------------------------------------------------------------------------------------
# Entropy and hyperlinks
# ----------------------------------------------------------------------------------------------------------------------
def test_entropy_of_flat_image_is_zero(export):
    assert export.calcEntropy(np.full((10, 10), 77, np.uint8)) == 0.0


def test_entropy_of_two_equal_levels_is_one_bit(export):
    img = np.zeros((10, 10), np.uint8)
    img[:, 5:] = 100
    assert export.calcEntropy(img) == pytest.approx(1.0, abs=1e-6)


def test_entropy_counts_white_pixels(export):
    img = np.zeros((10, 10), np.uint8)
    img[:, 5:] = 255
    assert export.calcEntropy(img) == pytest.approx(1.0, abs=1e-6)


def test_entropy_accepts_inside_pixel_strip(export):
    strip = np.array([[0], [100], [0], [100]], np.uint8)
    assert export.calcEntropy(strip) == pytest.approx(1.0, abs=1e-6)


def test_create_hyperlink_is_one_quoted_csv_field(export):
    """The formula has a comma between its arguments, so it is always quoted for CSV."""
    assert export.create_hyperlink(' "C:/data/img.jpg" ') == '"=HYPERLINK(""C:/data/img.jpg"", ""img.jpg"")"'


def test_create_hyperlink_with_comma_in_path(export):
    link = export.create_hyperlink("C:/a,b/img.jpg")
    assert next(csv.reader(io.StringIO(link + ",2026-07-01\n"))) == \
        ['=HYPERLINK("C:/a,b/img.jpg", "img.jpg")', "2026-07-01"]


# ----------------------------------------------------------------------------------------------------------------------
# Column layout and CSV formatting
# ----------------------------------------------------------------------------------------------------------------------
def test_region_layout_whole_image_columns():
    items = fx._region_layout("whole", "Whole Image", True, 2, ALL_FLAGS, ["GCC"], {"glcm": True})
    cols = [c for _, _, c, _ in items]
    assert cols == ["Intensity", "Entropy", "GLCM_contrast", "GCC",
                    "H_0", "S_0", "V_0", "Coverage_0", "H_1", "S_1", "V_1", "Coverage_1"]
    assert {s for _, s, _, _ in items} == {fx.SHEET_WHOLE}


def test_region_layout_roi_columns_are_prefixed_and_split_by_sheet():
    items = fx._region_layout("roi0", "Water", False, 1, ALL_FLAGS, ["GCC"], {"lbp": True})
    assert [(s, c) for _, s, c, _ in items] == [
        (fx.SHEET_FEATURES, "Water: Intensity"), (fx.SHEET_FEATURES, "Water: Entropy"),
        (fx.SHEET_TEXTURE, "Water: LBP_entropy"), (fx.SHEET_GREENNESS, "Water: GCC"),
        (fx.SHEET_COLORS, "Water: H_0"), (fx.SHEET_COLORS, "Water: S_0"),
        (fx.SHEET_COLORS, "Water: V_0"), (fx.SHEET_COLORS, "Water: Coverage_0")]


def test_region_layout_mask_adds_area_columns():
    items = fx._region_layout("mask", "Snow", False, 1, {"Intensity": True}, [], None, is_mask=True)
    assert [c for _, _, c, _ in items] == ["Snow: Area_px", "Snow: Area_frac", "Snow: Intensity"]


def test_texture_columns_need_the_texture_flag():
    assert fx._texture_labels({"Texture": False}, ALL_TEXTURE) == []
    assert fx._texture_labels({"Texture": True}, None) == []


def test_layout_order_whole_rois_then_mask():
    specs = [rect_spec("A", 0, 0, 2, 2), rect_spec("B", 0, 0, 2, 2)]
    groups = [g for g, _, _, _ in fx._layout(1, {"wholeImage": True, "ROI": True, "Intensity": True}, [], None,
                                             specs, {"name": "M"})]
    assert groups == ["whole", "roi0", "roi1", "mask", "mask", "mask"]


def test_csv_line_inserts_blank_column_between_groups():
    assert fx._csv_line("a,b,c", [("whole", "1"), ("whole", "2"), ("roi0", "3")]) == "a,b,c, 1, 2,, 3\n"


@pytest.mark.parametrize("key, value, text", [
    ("Intensity", 12.345678, "12.3457"),
    ("H_0", 120.0, "120.00"),
    ("Coverage_0", 0.5, "0.5000"),
    ("GCC", -999, "-999"),
])
def test_fmt(key, value, text):
    assert fx._fmt(key, value) == text


def test_flags_from_params():
    p = SimpleNamespace(wholeImage=1, ROI=0, Intensity=1, ShannonEntropy=0, Texture=0, HSV=1)
    assert fx._flags_from_params(p) == {"wholeImage": True, "ROI": False, "Intensity": True,
                                        "ShannonEntropy": False, "Texture": False, "HSV": True}


def test_roi_specs_from_roi_objects():
    from PyQt5.QtCore import QPoint, QRect
    from GRIME_AI.dialogs.color_segmentation.color_seg_roi_data import ROIShape, roiData
    rect = roiData()
    rect.setROIName("R")
    rect.setNumColorClusters(3)
    rect.setImageROI(QRect(1, 2, 3, 4))
    poly = roiData()
    poly.setROIName("P")
    poly.setNumColorClusters(2)
    poly.setROIShape(ROIShape.POLYGON)
    poly.setImagePolygon([QPoint(0, 0), QPoint(5, 0), QPoint(5, 5)])
    specs = fx._roi_specs([rect, poly])
    assert specs[0] == {"name": "R", "nClusters": 3, "rect": (1, 2, 3, 4), "shape": 0, "polygon": []}
    assert specs[1]["shape"] == 1 and specs[1]["polygon"] == [(0, 0), (5, 0), (5, 5)]


# ----------------------------------------------------------------------------------------------------------------------
# Feature values
# ----------------------------------------------------------------------------------------------------------------------
def test_roi_values_use_only_pixels_inside_the_roi(export):
    img = two_color_image()
    out = export.calculate_ROI_scalars(img, [rect_spec("Green", 0, 0, 32, 64), rect_spec("Red", 32, 0, 32, 64)],
                                       {"Intensity": True, "HSV": True}, [GreennessIndex(Vegetation_Indices.GCC)])
    assert out["roi0"]["g:GCC"] == pytest.approx(1.0)
    assert out["roi1"]["g:GCC"] == pytest.approx(0.0)
    expected_green = cv2.cvtColor(np.uint8([[[0, 200, 0]]]), cv2.COLOR_RGB2GRAY)[0, 0]
    assert out["roi0"]["Intensity"] == pytest.approx(expected_green)


def test_polygon_roi_excludes_bounding_box_corners(export):
    """A triangle over the green half whose bounding box reaches into the red half."""
    img = two_color_image()
    spec = {"name": "T", "nClusters": 1, "rect": (0, 0, 0, 0), "shape": 1,
            "polygon": [(0, 0), (31, 0), (0, 63)]}
    img[40:, 20:32] = (200, 0, 0)    # red pixels inside the bounding box, outside the triangle
    out = export.calculate_ROI_scalars(img, [spec], {}, [GreennessIndex(Vegetation_Indices.GCC)])
    assert out["roi0"]["g:GCC"] == pytest.approx(1.0)


def test_hsv_hue_is_reported_in_degrees(export):
    img = two_color_image()
    out = export.calculate_ROI_scalars(img, [rect_spec("Green", 0, 0, 32, 64)], {"HSV": True}, [])
    assert out["roi0"]["H_0"] == pytest.approx(120.0, abs=2.0)
    assert out["roi0"]["Coverage_0"] == pytest.approx(1.0)


def test_uniform_region_with_more_clusters_than_colors(export):
    img = np.full((40, 40, 3), (0, 200, 0), np.uint8)
    out = export.calculate_ROI_scalars(img, [rect_spec("G", 0, 0, 40, 40, n_clusters=3)], {"HSV": True}, [])
    vals = out["roi0"]
    assert sum(vals[f"Coverage_{i}"] for i in range(3)) == pytest.approx(1.0)
    for i in range(3):
        if vals[f"Coverage_{i}"] == 0.0:
            assert vals[f"H_{i}"] == -999


@pytest.mark.parametrize("rect", [(100, 100, 10, 10), (0, 0, 0, 5)])
def test_roi_outside_image_gets_no_values(export, rect):
    out = export.calculate_ROI_scalars(two_color_image(), [rect_spec("X", *rect)], {"Intensity": True}, [])
    assert out == {}


def test_roi_smaller_than_clustering_needs_gets_no_values(export):
    out = export.calculate_ROI_scalars(two_color_image(), [rect_spec("X", 0, 0, 2, 2, n_clusters=2)],
                                       {"HSV": True}, [])
    assert out == {}


# ----------------------------------------------------------------------------------------------------------------------
# One image: CSV row, record and XLSX
# ----------------------------------------------------------------------------------------------------------------------
def _params(**kw):
    p = dict(wholeImage=True, ROI=True, Intensity=True, ShannonEntropy=True, Texture=True, HSV=True,
             numColorClusters=2)
    p.update(kw)
    return SimpleNamespace(**p)


def _roi_objects():
    from PyQt5.QtCore import QRect
    from GRIME_AI.dialogs.color_segmentation.color_seg_roi_data import roiData
    rois = []
    for name, x in (("Green", 0), ("Red", 32)):
        r = roiData()
        r.setROIName(name)
        r.setNumColorClusters(2)
        r.setImageROI(QRect(x, 0, 32, 64))
        rois.append(r)
    return rois


def test_header_and_row_have_the_same_columns(export, tmp_path):
    path = write_rgb(tmp_path / IMAGE_NAME, two_color_image())
    params = _params()
    rois = _roi_objects()
    greens = [GreennessIndex(Vegetation_Indices.GCC), GreennessIndex(Vegetation_Indices.GLI)]
    header = export.build_scalar_header(2, rois, params, greens, ALL_TEXTURE)
    row, record = fx._build_feature_row(export, fx.Color(), path, 2, fx._flags_from_params(params), greens,
                                        ALL_TEXTURE, fx._roi_specs(rois))
    assert len(next(csv.reader(io.StringIO(header)))) == len(next(csv.reader(io.StringIO(row))))
    assert record["date"] == "2026-07-01" and record["time"] == "12:00:00"
    # The 32-pixel-wide ROIs are narrower than the lowest-frequency Gabor kernel, so only Gabor is -999.
    cols = next(csv.reader(io.StringIO(header)))
    vals = next(csv.reader(io.StringIO(row)))
    assert [c.strip() for c, v in zip(cols, vals) if "-999" in v] == ["Green: Gabor_RMS", "Red: Gabor_RMS"]


def test_feature_row_mask_region(export, tmp_path):
    img = two_color_image()
    path = write_rgb(tmp_path / IMAGE_NAME, img)
    m = np.zeros(img.shape[:2], np.uint8)
    m[:, :16] = 255
    cv2.imwrite(str(tmp_path / (os.path.splitext(IMAGE_NAME)[0] + "_mask.png")), m)
    flags = {"ROI": True, "Intensity": True}
    _, record = fx._build_feature_row(export, fx.Color(), path, 1, flags,
                                      [GreennessIndex(Vegetation_Indices.GCC)], None, [],
                                      {"name": "Veg", "folder": str(tmp_path), "value": None})
    cells = {c: v for _, _, c, v in record["cells"]}
    assert cells["Veg: Area_px"] == 16 * 64
    assert cells["Veg: Area_frac"] == pytest.approx(0.25)
    assert cells["Veg: GCC"] == pytest.approx(1.0)


def test_feature_row_missing_mask_writes_placeholders(export, tmp_path):
    path = write_rgb(tmp_path / IMAGE_NAME, two_color_image())
    _, record = fx._build_feature_row(export, fx.Color(), path, 1, {"ROI": True, "Intensity": True}, [], None,
                                      [], {"name": "Veg", "folder": str(tmp_path), "value": None})
    assert {v for _, _, _, v in record["cells"]} == {-999}


def test_compute_image_row_missing_file(tmp_path):
    assert fx._compute_image_row((3, str(tmp_path / "gone.jpg"), 1, {}, [], None, [], None)) == (3, None, None)


def test_compute_image_row_bad_image_does_not_raise(tmp_path):
    bad = tmp_path / IMAGE_NAME
    bad.write_bytes(b"not an image")
    assert fx._compute_image_row((0, str(bad), 1, {"wholeImage": True, "Intensity": True}, [], None, [], None)) \
        == (0, None, None)


def test_write_feature_xlsx_sheets_and_separators(export, tmp_path):
    path = write_rgb(tmp_path / IMAGE_NAME, two_color_image())
    params = _params(Texture=False)
    rois = _roi_objects()
    _, record = fx._build_feature_row(export, fx.Color(), path, 2, fx._flags_from_params(params),
                                      [GreennessIndex(Vegetation_Indices.GCC)], None, fx._roi_specs(rois))
    out = fx._write_feature_xlsx(str(tmp_path / "f.xlsx"), [record, None])
    wb = load_workbook(out)
    assert wb.sheetnames == [fx.SHEET_WHOLE, fx.SHEET_FEATURES, fx.SHEET_GREENNESS, fx.SHEET_COLORS]
    ws = wb[fx.SHEET_GREENNESS]
    header = [c.value for c in ws[1]]
    assert header == ["Image", "Date (ISO)", "Time (ISO)", "Green: GCC", None, "Red: GCC"]
    row = [c.value for c in ws[2]]
    assert row[0] == IMAGE_NAME and ws["A2"].hyperlink.target == path
    assert row[3] == pytest.approx(1.0) and row[4] is None and row[5] == pytest.approx(0.0)
    assert ws["E1"].fill.start_color.rgb.endswith(fx.SEPARATOR_FILL)


def test_write_feature_xlsx_with_no_records(tmp_path):
    assert fx._write_feature_xlsx(str(tmp_path / "f.xlsx"), [None, None]) is None
    assert not (tmp_path / "f.xlsx").exists()


class _Bar:
    def __init__(self):
        self.values = []

    def setValue(self, v):
        self.values.append(v)


def test_extract_roi_features_writes_csv_and_xlsx_in_order(export, tmp_path):
    names = [f"SITE___2026-07-01T12-{m:02d}-00Z.png" for m in (0, 15, 30)]
    files = []
    for i, n in enumerate(names):
        img = two_color_image()
        img[:, :32] = (0, 200 - 50 * i, 0)
        files.append(SimpleNamespace(fullPathAndFilename=write_rgb(tmp_path / n, img)))
    files.append(SimpleNamespace(fullPathAndFilename=str(tmp_path / "missing.jpg")))
    csv_path = tmp_path / "out.csv"
    bar = _Bar()
    with open(csv_path, "w", newline="") as fh:
        export.extract_ROI_features(fh, str(tmp_path / "out.xlsx"), files, _roi_objects(),
                                    _params(Texture=False, HSV=False),
                                    [GreennessIndex(Vegetation_Indices.GCC)], 1, bar)
    lines = csv_path.read_text().splitlines()
    assert lines[0].startswith("Image, Date (ISO), Time (ISO)")
    links = [next(csv.reader(io.StringIO(l)))[0] for l in lines[1:]]
    assert links == [f'=HYPERLINK("{f.fullPathAndFilename}", "{n}")' for f, n in zip(files, names)]
    wb = load_workbook(tmp_path / "out.xlsx")
    assert [wb[fx.SHEET_WHOLE].cell(r, 1).value for r in (2, 3, 4)] == names
    assert bar.values


def test_extract_features_with_nothing_selected_returns_early(export, tmp_path, monkeypatch):
    monkeypatch.setattr(fx, "QProgressWheel", lambda *a: pytest.fail("no progress wheel expected"))
    export.ExtractFeatures([], str(tmp_path), [], _params(wholeImage=False, ROI=False), [])
    export.ExtractFeatures([], str(tmp_path), [], _params(wholeImage=False, ROI=True), [])
    assert list(tmp_path.iterdir()) == []


def test_training_data_filenames_share_a_stem(export, tmp_path):
    fh, xlsx = export.create_training_data_filename(str(tmp_path))
    fh.close()
    assert os.path.splitext(fh.name)[0] == os.path.splitext(xlsx)[0]
    assert os.path.basename(xlsx).startswith("TrainingData_")


# ----------------------------------------------------------------------------------------------------------------------
# Texture report with Fourier plot
# ----------------------------------------------------------------------------------------------------------------------
def test_extract_texture_and_save_file_option(export, tmp_path, textured_image):
    import matplotlib
    matplotlib.use("Agg")
    xlsx = tmp_path / "tex.xlsx"
    export.extract_texture_and_save(textured_image[:64, :64], str(xlsx), str(tmp_path / "plots"), "img1",
                                    plot_option="file")
    assert (tmp_path / "plots" / "img1_fourier_profile.png").is_file()
    assert {"img1_GLCM", "img1_Fourier"} <= set(load_workbook(xlsx).sheetnames)


def test_extract_texture_and_save_closes_its_figure(export, tmp_path, textured_image):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.close("all")
    export.extract_texture_and_save(textured_image[:64, :64], str(tmp_path / "t.xlsx"), str(tmp_path / "p"),
                                    "img1", plot_option="file")
    assert plt.get_fignums() == []


def test_extract_texture_and_save_embed_leaves_no_temp_file(export, tmp_path, textured_image, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    export.extract_texture_and_save(textured_image[:64, :64], str(tmp_path / "t.xlsx"), str(tmp_path / "p"),
                                    "img1", plot_option="embed")
    assert list(work.iterdir()) == []
    assert len(load_workbook(tmp_path / "t.xlsx")["img1_Fourier"]._images) == 1

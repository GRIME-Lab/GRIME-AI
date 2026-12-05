#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Composite slice images: one strip per image, placed side by side, split into several files when the
composite would exceed the JPEG width limit. Images are synthetic, each a single known gray level."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PyQt5.QtCore import QRect

from GRIME_AI.CompositeSlices import CompositeSlices

MAX_JPG_WIDTH = 65500


def frames(folder, n, w=40, h=20):
    """Image i is solid gray level 40 * (i + 1), so each strip in the composite identifies its image."""
    items = []
    for i in range(n):
        p = folder / f"f{i:03d}.png"
        Image.new("RGB", (w, h), (40 * (i + 1),) * 3).save(p)
        items.append(SimpleNamespace(fullPathAndFilename=str(p)))
    return items


def composites(folder):
    return sorted(folder.glob("CompositeImage - *.jpg"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))


def test_crop_takes_exactly_the_rectangle():
    img = Image.fromarray(np.arange(100, dtype=np.uint8).reshape(10, 10))
    crop = CompositeSlices(QRect(2, 3, 4, 5), show_gui=False).crop_side(img)
    assert crop.size == (4, 5)
    np.testing.assert_array_equal(np.asarray(crop), np.arange(100).reshape(10, 10)[3:8, 2:6])


def test_composite_places_one_full_strip_per_image(tmp_path):
    out = tmp_path / "out"
    CompositeSlices(QRect(10, 0, 3, 20), show_gui=False).create_composite_image(frames(tmp_path, 5), str(out))
    [path] = composites(out)
    comp = np.asarray(Image.open(path).convert("L")).astype(int)
    assert comp.shape == (20, 15)
    for i in range(5):
        strip = comp[:, 3 * i: 3 * i + 3]
        assert strip.mean() == pytest.approx(40 * (i + 1), abs=4), f"strip {i}"   # JPEG blurs strip edges a little


@pytest.mark.parametrize("width, strip", [(10000 * 7, 7), (700 * 100, 100), (6000 * 13, 13), (40000 * 3, 3)])
def test_widths_split_at_the_jpeg_limit(width, strip):
    n, widths, per = CompositeSlices(QRect(), show_gui=False).check_image_width(width, strip)
    assert n == len(widths) == len(per) and sum(per) == width // strip
    assert all(w % strip == 0 and w <= MAX_JPG_WIDTH for w in widths)


def test_narrow_composite_is_one_image():
    assert CompositeSlices(QRect(), show_gui=False).check_image_width(500, 5) == (1, [500], [100])


def test_equal_split_option():
    n, widths, per = CompositeSlices(QRect(), show_gui=False).check_image_width(70000, 10, option=2)
    assert n == 2 and widths == [35000, 35000] and per == [3500, 3500]


def test_split_composite_keeps_every_strip_in_order(tmp_path, monkeypatch):
    """Five images in strips of 3 over a composite limited to 2 strips: files of 2, 2 and 1 strips."""
    cs = CompositeSlices(QRect(0, 0, 3, 20), show_gui=False)
    monkeypatch.setattr(cs, "check_image_width", lambda w, s, option=1: (3, [6, 6, 3], [2, 2, 1]))
    out = tmp_path / "out"
    cs.create_composite_image(frames(tmp_path, 5), str(out))
    files = composites(out)
    assert [Image.open(p).size for p in files] == [(6, 20), (6, 20), (3, 20)]
    levels = [int(round(np.asarray(Image.open(p).convert("L"))[:, x: x + 3].mean()))
              for p in files for x in range(0, Image.open(p).size[0], 3)]
    assert levels == pytest.approx([40, 80, 120, 160, 200], abs=4)

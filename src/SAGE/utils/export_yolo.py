# SAGE/utils/export_yolo.py
# Contributed by Blade Vision Systems, LLC.
"""
YOLO segmentation export.

Writes the Ultralytics layout:

    <out>/data.yaml
    <out>/images/train/<frame>.jpg
    <out>/labels/train/<frame>.txt

Each label line is:  <class_index> x1 y1 x2 y2 ...   with coordinates
normalised to [0,1] against the image size.

Two things this gets deliberately right, because both silently corrupt a
dataset when got wrong:

CLASS INDICES. Label IDs in SAGE are arbitrary (Water might be 1, Other is
999) but YOLO requires contiguous indices from 0. The mapping is derived from
the label ID in sorted order -- never from sidebar selection order -- so
re-exporting the same project produces the same numbers, and two exports of
the same site stay comparable. The mapping is written into data.yaml, which
Ultralytics needs anyway, so no separate sidecar is required.

EMPTY FRAMES. A frame with no annotations can either get an empty .txt or be
omitted. Ultralytics treats an empty file as "this image contains nothing",
which is a valid and useful negative sample; omitting the image drops it from
training entirely. The two produce different models, so it is an explicit
option rather than a default buried in the code.
"""
import os
import shutil

import cv2
import numpy as np


def build_class_map(label_pairs):
    """[(name, id), ...] -> ({name: index}, [names in index order]).

    Sorted by label ID so the mapping is stable across exports.
    """
    ordered = sorted(label_pairs, key=lambda p: (p[1], p[0]))
    names = [n for n, _ in ordered]
    return {n: i for i, n in enumerate(names)}, names


def mask_to_polygons(mask_bool, epsilon_frac=0.002, min_points=3):
    """Outer contours of a boolean mask as lists of (x, y).

    YOLO segmentation has no way to express a hole, so only external contours
    are taken; an interior hole is silently filled. For water masks that is
    usually the right outcome -- a sandbar hole becomes part of the polygon --
    but it is a real loss of information relative to COCO, which can encode it.
    """
    m = mask_bool.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        if len(cnt) < min_points:
            continue
        eps = epsilon_frac * cv2.arcLength(cnt, True)
        simplified = cv2.approxPolyDP(cnt, eps, True)
        if len(simplified) < min_points:
            simplified = cnt
        pts = [(float(p[0][0]), float(p[0][1])) for p in simplified]
        if len(pts) >= min_points:
            out.append(pts)
    return out


def polygons_to_lines(polygons, cls_index, width, height):
    """Normalised YOLO label lines for one mask."""
    lines = []
    for pts in polygons:
        coords = []
        for x, y in pts:
            nx = min(max(x / width, 0.0), 1.0)
            ny = min(max(y / height, 0.0), 1.0)
            coords.append(f"{nx:.6f}")
            coords.append(f"{ny:.6f}")
        lines.append(f"{cls_index} " + " ".join(coords))
    return lines


def collect_frames(source_folder, mask_store, coco_buffer, image_loader,
                   id_to_name=None, progress=None):
    """Every annotated frame, from the COCO buffer plus this session's edits.

    mask_store only holds frames opened in the current session. Everything
    annotated previously lives in instances_default.json, so exporting from
    mask_store alone silently ships a fraction of the dataset. The buffer is
    the authority; session edits override it per frame, since those are newer.

    Returns {filename: [ {"label":..., "mask": bool array}, ... ]}.
    """
    frames = {}
    if coco_buffer is not None:
        from SAGE.utils.coco_buffer import ann_to_mask
        id_to_name = id_to_name or {}
        for img in coco_buffer.doc.get("images", []):
            fname = img.get("file_name")
            h, w = img.get("height"), img.get("width")
            if not fname or not h or not w:
                continue
            entries = []
            for ann in coco_buffer.annotations_for(fname):
                # Annotations carry a "label" written by SAGE, but a file that
                # came from CVAT will not have it -- fall back to the category.
                label = ann.get("label")
                if label is None:
                    label = id_to_name.get(int(ann.get("category_id", 0)))
                if label is None:
                    continue
                try:
                    entries.append({"label": label,
                                    "mask": ann_to_mask(ann, h, w)})
                except Exception as e:
                    if progress:
                        progress(f"  could not decode an annotation in {fname}: {e}")
            frames[fname] = entries

    # Session edits win: they are newer than whatever the buffer holds.
    for path, masks in (mask_store or {}).items():
        frames[os.path.basename(path)] = [
            {"label": m.get("label"), "mask": np.asarray(m["mask"]).astype(bool)}
            for m in (masks or []) if m.get("mask") is not None
        ]
    return frames


def export_yolo(out_dir, source_folder, frames, label_pairs,
                image_loader, split="train", copy_images=True,
                write_empty=True, epsilon_frac=0.002, progress=None):
    """Write a YOLO segmentation dataset.

    out_dir        destination root
    source_folder  folder the frames were annotated from
    frames         {filename: [mask dicts]} from collect_frames()
    label_pairs    [(name, id), ...] from the sidebar
    image_loader   callable(path) -> HxWx3 array, used only for dimensions
    split          subfolder name under images/ and labels/
    copy_images    copy frames into the dataset (False = labels only)
    write_empty    emit an empty .txt for frames with no annotations
    progress       optional callable(str) for status lines

    Returns a summary dict.
    """
    def log(msg):
        if progress:
            progress(msg)

    cls_map, names = build_class_map(label_pairs)
    img_dir = os.path.join(out_dir, "images", split)
    lbl_dir = os.path.join(out_dir, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    written = skipped = empty = polygons_total = 0
    unknown_labels = set()

    for fname, masks in sorted(frames.items()):
        stem = os.path.splitext(fname)[0]
        src = os.path.join(source_folder, fname)
        if not os.path.isfile(src):
            log(f"  missing image, skipped: {fname}")
            skipped += 1
            continue
        try:
            img = image_loader(src)
            h, w = img.shape[:2]
        except Exception as e:
            log(f"  unreadable, skipped: {fname} ({e})")
            skipped += 1
            continue

        lines = []
        for m in masks or []:
            label = m.get("label")
            mk = m.get("mask")
            if mk is None:
                continue
            if label not in cls_map:
                unknown_labels.add(label)
                continue
            polys = mask_to_polygons(np.asarray(mk).astype(bool), epsilon_frac)
            lines.extend(polygons_to_lines(polys, cls_map[label], w, h))
            polygons_total += len(polys)

        if not lines and not write_empty:
            skipped += 1
            continue
        if not lines:
            empty += 1

        with open(os.path.join(lbl_dir, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
            if lines:
                f.write("\n")

        if copy_images:
            dst = os.path.join(img_dir, fname)
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy2(src, dst)
        written += 1

    # data.yaml carries the class names, so no separate sidecar is needed.
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("# Written by SAGE. Class indices are derived from label ID in\n")
        f.write("# sorted order, so re-exporting this project yields the same\n")
        f.write("# numbering and exports remain comparable.\n")
        f.write(f"path: {os.path.abspath(out_dir)}\n")
        f.write(f"train: images/{split}\n")
        f.write(f"val: images/{split}\n")
        f.write(f"nc: {len(names)}\n")
        f.write("names:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")

    if unknown_labels:
        log(f"  WARNING: masks with unlisted labels were dropped: "
            f"{sorted(unknown_labels)}")

    return {
        "out_dir": out_dir,
        "images_written": written,
        "empty_labels": empty,
        "skipped": skipped,
        "polygons": polygons_total,
        "classes": names,
        "class_map": cls_map,
        "yaml": yaml_path,
        "unknown_labels": sorted(unknown_labels),
    }

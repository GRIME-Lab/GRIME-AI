# image_organizer.py
from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

# 3rd-party
try:
    from PIL import Image, ExifTags
except Exception:
    Image = None
    ExifTags = None

try:
    import piexif
except Exception:
    piexif = None  # we'll guard writes that need piexif

from appcore.App_logger import info as _info, debug as _debug, err as _err, warn as _warn

# =========================
# Constants / EXIF tags
# =========================
IMG_EXTS: Set[str] = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}

EXIF_TAGS = {v: k for k, v in getattr(ExifTags, 'TAGS', {}).items()} if ExifTags else {}

# Define Microsoft XP EXIF tags (UTF-16LE encoded)
XPTitle = 0x9C9B
XPComment = 0x9C9C
XPAuthor = 0x9C9D
XPKeywords = 0x9C9E
XPSubject = 0x9C9F

# Filename tag extraction – exact matching only
# Populate CANONICAL_TAGS with your project’s controlled vocabulary (lowercase).
CANONICAL_TAGS: Set[str] = {
    # examples; extend as needed
    "raccoon",
    "beaver",
    "coyote",
    "white-tailed deer",
    "great blue heron",
    "wtd",
    "gbh",  # if you also want to accept the abbrev literally
}

# Filenames are split on anything that is not a letter, so a hyphenated tag ("white-tailed deer") arrives as
# separate words. Match on the tag with hyphens written as spaces, and report the tag as written above.
CANONICAL_BY_WORDS: Dict[str, str] = {t.replace("-", " "): t for t in CANONICAL_TAGS}

# Abbreviation map (lowercase token -> canonical lowercase tag)
ANIMAL_ABBREV: Dict[str, str] = {
    "gbh": "great blue heron",
    "wtd": "white-tailed deer",
}

STOP_TOKENS: Set[str] = {
    "img", "image", "photo", "dsc", "dcim", "reconyx", "trailcam",
    "cam", "camera", "copy", "edited", "final"
}

DATE_PATTERNS = [
    re.compile(r"^\d{8}$"),             # YYYYMMDD
    re.compile(r"^\d{4}-\d{2}-\d{2}$"), # YYYY-MM-DD
]
TIME_PATTERNS = [
    re.compile(r"^\d{4}$"),             # HHMM
    re.compile(r"^\d{6}$"),             # HHMMSS
    re.compile(r"^\d{2}-\d{2}-\d{2}$"), # HH-MM-SS
]


# =========================
# Utility encoders/decoders
# =========================
def _encode_xp(s: str) -> bytes:
    return (s or "").encode("utf-16le") + b"\x00\x00"

def _decode_xp(value) -> str:
    try:
        if isinstance(value, bytes):
            return value.decode('utf-16le', errors='ignore').rstrip('\x00')
        if isinstance(value, (list, tuple)):
            return bytes(value).decode('utf-16le', errors='ignore').rstrip('\x00')
        if isinstance(value, str):
            return value
    except Exception:
        return ""
    return ""


# =========================
# XMP read (lightweight)
# =========================
def read_xmp_chunks(path: Path) -> Optional[str]:
    try:
        with open(path, 'rb') as f:
            data = f.read()
        start = data.find(b"<x:xmpmeta")
        if start == -1: return None
        end = data.find(b"</x:xmpmeta>", start)
        if end == -1: return None
        return data[start:end+12].decode('utf-8', errors='ignore')
    except Exception as e:
        _debug(f"read_xmp_chunks error for {path}: {e}")
        return None

def parse_xmp_for_fields(xmp_xml: str) -> Dict[str, object]:
    out = {"Title": "", "Subject": "", "Comments": "", "Tags": [], "Rights": ""}
    try:
        import xml.etree.ElementTree as ET
        ns = {
            'dc': 'http://purl.org/dc/elements/1.1/',
            'rdf': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
            'xmp': 'http://ns.adobe.com/xap/1.0/'
        }
        root = ET.fromstring(xmp_xml)
        g = lambda p: root.find(p, ns)

        t = g('.//dc:title//rdf:Alt/rdf:li')
        if t is not None and t.text: out["Title"] = t.text.strip()
        d = g('.//dc:description//rdf:Alt/rdf:li')
        if d is not None and d.text: out["Comments"] = d.text.strip()
        bag = g('.//dc:subject/rdf:Bag')
        if bag is not None:
            tags = []
            for li in bag.findall('rdf:li', ns):
                if li.text: tags.append(li.text.strip())
            out["Tags"] = tags
        lab = g('.//xmp:Label')
        if lab is not None and lab.text: out["Subject"] = lab.text.strip()
        r = g('.//dc:rights//rdf:Alt/rdf:li')
        if r is not None and r.text: out["Rights"] = r.text.strip()
    except Exception as e:
        _debug(f"parse_xmp_for_fields error: {e}")
    return out


# =========================
# Metadata read
# =========================
def read_image_metadata(path: Path) -> Dict[str, object]:
    """
    Returns dict with (among others):
      - DateTimeFromMetadata (YYYY-MM-DD HH:MM:SS) or ""
      - HasSeconds (bool): whether EXIF originally had seconds precision
      - Title, Subject, Comments
      - Tags (list[str])
      - Exif (raw map)
      - CopyrightExisting
    """
    meta: Dict[str, object] = {
        "DateTimeFromMetadata": "",
        "HasSeconds": False,
        "Title": "",
        "Subject": "",
        "Comments": "",
        "Tags": [],
        "Exif": {},
        "CopyrightExisting": "",
        "SiteInfoExisting": ""
    }
    exif_dt = None
    try:
        if Image is not None:
            with Image.open(str(path)) as img:
                exif_raw = img._getexif() or {}
                for tag_id, val in exif_raw.items():
                    name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    meta["Exif"][name] = val

                # Prefer DateTimeOriginal, then Digitized, then DateTime
                for key in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                    if key in meta["Exif"]:
                        dt_str = meta["Exif"][key]
                        if isinstance(dt_str, bytes): dt_str = _decode_xp(dt_str)
                        if isinstance(dt_str, str):
                            if re.search(r"\d{4}:\d{2}:\d{2}\s+\d{2}:\d{2}:\d{2}$", dt_str.strip()):
                                meta["HasSeconds"] = True
                            try:
                                dt_norm = dt_str.replace(':', '-', 2)
                                exif_dt = datetime.strptime(dt_norm, "%Y-%m-%d %H:%M:%S")
                                break
                            except Exception:
                                pass

                # Title, Comments, Subject and Site Information are kept in
                # separate tags. ImageDescription holds Site Information (no
                # longer folded into Title).
                meta["Title"]    = _decode_xp(meta["Exif"].get("XPTitle", ""))
                meta["Comments"] = _decode_xp(meta["Exif"].get("XPComment", ""))
                meta["Subject"]  = _decode_xp(meta["Exif"].get("XPSubject", ""))

                img_desc = meta["Exif"].get("ImageDescription", "")
                if isinstance(img_desc, bytes):
                    img_desc = img_desc.decode("utf-8", errors="ignore")
                if isinstance(img_desc, str):
                    meta["SiteInfoExisting"] = img_desc.strip()

                tags = _decode_xp(meta["Exif"].get("XPKeywords", ""))
                if tags:
                    parts = re.split(r'[;,]\s*', tags)
                    meta["Tags"] = [p for p in parts if p]

                cpy = meta["Exif"].get("Copyright")
                if isinstance(cpy, bytes): cpy = _decode_xp(cpy)
                if isinstance(cpy, str): meta["CopyrightExisting"] = cpy.strip()

                if hasattr(img, "info") and isinstance(img.info, dict):
                    if not meta["Comments"] and isinstance(img.info.get("Comment"), str):
                        meta["Comments"] = img.info["Comment"]
                    if not meta["Subject"] and isinstance(img.info.get("Subject"), str):
                        meta["Subject"] = img.info["Subject"]
                    if not meta["CopyrightExisting"] and isinstance(img.info.get("copyright"), str):
                        meta["CopyrightExisting"] = img.info["copyright"].strip()
    except Exception as e:
        _debug(f"read_image_metadata EXIF error for {path}: {e}")

    try:
        x = read_xmp_chunks(path)
        if x:
            xm = parse_xmp_for_fields(x)
            if not meta["Title"] and xm.get("Title"): meta["Title"] = xm["Title"]
            if not meta["Subject"] and xm.get("Subject"): meta["Subject"] = xm["Subject"]
            if not meta["Comments"] and xm.get("Comments"): meta["Comments"] = xm["Comments"]
            if xm.get("Tags"):
                existing = {t.lower() for t in meta["Tags"]}
                for t in xm["Tags"]:
                    if t.lower() not in existing:
                        meta["Tags"].append(t)
            if not meta["CopyrightExisting"] and xm.get("Rights"):
                meta["CopyrightExisting"] = xm["Rights"]
    except Exception as e:
        _debug(f"read_image_metadata XMP error for {path}: {e}")

    if exif_dt:
        meta["DateTimeFromMetadata"] = exif_dt.strftime("%Y-%m-%d %H:%M:%S")
    return meta


# =========================
# Discovery & file ops
# =========================
def iter_images(src: Path, recursive: bool) -> List[Path]:
    files: List[Path] = []
    if recursive:
        for p in src.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                files.append(p)
    else:
        for p in src.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                files.append(p)
    return files

def scan_for_datetime_presence(src_folder: Path, recursive: bool) -> Tuple[List[Path], List[Path]]:
    if not src_folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {src_folder}")
    has_dt, missing_dt = [], []
    for p in iter_images(src_folder, recursive):
        try:
            m = read_image_metadata(p)
            if m.get("DateTimeFromMetadata"):
                has_dt.append(p)
            else:
                missing_dt.append(p)
        except Exception:
            missing_dt.append(p)
    return has_dt, missing_dt

def move_files_to_subfolder(paths: List[Path], base_dir: Path) -> Path:
    """
    Moves paths into a subfolder under base_dir. Always creates the folder.
    """
    tag = datetime.now().strftime('%Y%m%d_%H%M%S')
    sub = base_dir / f"_NoDateTaken_{tag}"
    sub.mkdir(parents=True, exist_ok=True)
    for p in paths:
        try:
            target = sub / p.name
            i = 1
            while target.exists():
                target = sub / f"{p.stem}_{i:03d}{p.suffix}"
                i += 1
            p.rename(target)
            _info(f"Moved (no date): {p.name} -> {target.name}")
        except Exception as e:
            _warn(f"Move failed for {p}: {e}")
    return sub

def estimate_minute_collision_count(files: List[Path], site: str) -> int:
    """
    Estimate how many files would need suffixes if seconds are NOT included.
    We bucket by (YYYYMMDD_HHMM, site) and count collisions (sum of (count-1) per bucket).
    Uses the same timestamp source as organize_images: EXIF DateTime* if present, else file mtime.
    """
    buckets: Dict[Tuple[str, str], int] = {}
    for p in files:
        try:
            meta = read_image_metadata(p)
            dt, _ = choose_dt_for_filename(p, meta)
            key = (dt.strftime("%Y%m%d_%H%M"), (site or "").strip())
            buckets[key] = buckets.get(key, 0) + 1
        except Exception:
            # treat unreadable as unique to avoid over-warning
            pass
    # collisions are (count - 1) per bucket
    return sum(c - 1 for c in buckets.values() if c > 1)

# =========================
# Filename + writes
# =========================
def choose_dt_for_filename(path: Path, meta: Dict[str, object]) -> Tuple[datetime, bool]:
    """
    Returns (dt_for_name, from_metadata_flag)
    """
    if meta.get("DateTimeFromMetadata"):
        try:
            dt = datetime.strptime(meta["DateTimeFromMetadata"], "%Y-%m-%d %H:%M:%S")
            return dt, True
        except Exception:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime), False

def make_filename(dt: datetime, site: str, include_seconds: bool, ext: str) -> str:
    fmt = "%Y%m%d_%H%M%S" if include_seconds else "%Y%m%d_%H%M"
    ts = dt.strftime(fmt)
    site_part = f"_{site.strip()}" if site and site.strip() else ""
    return f"{ts}{site_part}{ext}"

def get_image_size_safe(path: Path) -> Tuple[int, int]:
    try:
        if Image is None:
            return (0, 0)
        with Image.open(str(path)) as im:
            return (int(im.width), int(im.height))
    except Exception:
        return (0, 0)

def append_resolution_suffix(filename: str, w: int, h: int) -> str:
    p = Path(filename)
    return f"{p.stem}_{w}x{h}{p.suffix}"

def append_counter_suffix(filename: str, ctr: int) -> str:
    p = Path(filename)
    return f"{p.stem}_{ctr:02d}{p.suffix}"

def safe_rename(path: Path, new_name: str) -> Path:
    target = path.with_name(new_name)
    # The file is already at its target name: nothing to rename, and it must not
    # be treated as a collision with itself (that would append _001 on re-runs).
    if target == path:
        return path
    if not target.exists():
        path.rename(target); return target
    stem, ext = target.stem, target.suffix
    i = 1
    while True:
        cand = path.with_name(f"{stem}_{i:03d}{ext}")
        if not cand.exists():
            path.rename(cand); return cand
        i += 1

def write_copyright_exif(path: Path, holder: str) -> None:
    """Write the Copyright tag. The caller decides whether to call this (only
    when the value is set and differs from what is embedded)."""
    if not holder or path.suffix.lower() not in {'.jpg', '.jpeg', '.tif', '.tiff'} or piexif is None:
        return
    try:
        exif = piexif.load(str(path))
        exif['0th'][piexif.ImageIFD.Copyright] = holder.encode("utf-8", errors="ignore")
        piexif.insert(piexif.dump(exif), str(path))
        _debug(f"Wrote Copyright to {path}")
    except Exception as e:
        _warn(f"Failed to write Copyright EXIF for {path}: {e}")

def write_metadata_fields(path: Path, title=None, comments=None, site_info=None) -> None:
    """Write Title, Comments and Site Information, each to its own tag, without
    merging them. Only the fields passed as non-None are written:
      Title           -> XPTitle
      Comments         -> XPComment
      Site Information -> ImageDescription
    The caller passes a field only when it is set and differs from what is
    already embedded."""
    if path.suffix.lower() not in {'.jpg', '.jpeg', '.tif', '.tiff'} or piexif is None:
        return
    if title is None and comments is None and site_info is None:
        return
    try:
        ex = piexif.load(str(path))
        if title is not None:
            ex['0th'][XPTitle] = _encode_xp(title)
        if comments is not None:
            ex['0th'][XPComment] = _encode_xp(comments)
        if site_info is not None:
            ex['0th'][piexif.ImageIFD.ImageDescription] = site_info.encode("utf-8", errors="ignore")
        piexif.insert(piexif.dump(ex), str(path))
        _debug(f"Wrote metadata fields to {path.name}")
    except Exception as e:
        _warn(f"Failed to write metadata fields for {path}: {e}")


def compose_final_comments(original_comments: str, title: str, site_info: str) -> str:
    """
    Compose final Comments = [existing Comments][ | Title][\nSite Info].
    """
    parts = []
    if original_comments.strip():
        parts.append(original_comments.strip())
    if title.strip():
        parts.append(title.strip())
    if site_info.strip():
        parts.append(site_info.strip())
    if len(parts) <= 1:
        return parts[0] if parts else ""
    if site_info.strip():
        return " | ".join(parts[:-1]) + "\n" + parts[-1]
    return " | ".join(parts)

def write_comments_and_clear_title(path: Path, meta: Dict[str, object], site_info: str) -> str:
    """
    Build final Comments = [existing Comments][ | Title][\nSite Info],
    clear Title, and write back to EXIF for JPEG/TIFF.
    """
    final_comments = compose_final_comments(
        original_comments=str(meta.get("Comments","")),
        title=str(meta.get("Title","")),
        site_info=site_info or ""
    )
    if path.suffix.lower() in {'.jpg', '.jpeg', '.tif', '.tiff'} and piexif is not None:
        try:
            ex = piexif.load(str(path))
            ex['0th'][XPTitle]   = _encode_xp("")                # clear title
            ex['0th'][XPComment] = _encode_xp(final_comments)    # set comments
            piexif.insert(piexif.dump(ex), str(path))
            _debug(f"Wrote Comments & cleared Title in {path.name}")
        except Exception as e:
            _warn(f"Failed to write comments/title for {path}: {e}")
    return final_comments

def _excel_escape(s: str) -> str:
    """
    Excel formulas escape double quotes by doubling them
    """
    return (s or "").replace('"', '""')

def _excel_hyperlink(full_path: str, display_text: str) -> str:
    r"""
    Build =HYPERLINK("C:\full\path.jpg","display.jpg")
    """
    return f'=HYPERLINK("{_excel_escape(full_path)}","{_excel_escape(display_text)}")'

# =========================
# Exact tag extraction from filename (position-agnostic)
# =========================
def _split_tokens(name: str) -> List[str]:
    # break CamelCase boundaries
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    # split on anything not a letter
    parts = re.split(r"[^A-Za-z]+", name)
    return [p for p in parts if p]

def _looks_like_date_or_time(tok: str) -> bool:
    for rx in DATE_PATTERNS:
        if rx.match(tok): return True
    for rx in TIME_PATTERNS:
        if rx.match(tok): return True
    return False

def infer_exact_tags_from_filename(path: Path, site: str) -> List[str]:
    """
    Only accept tags that exactly match CANONICAL_TAGS (single, bi-, tri-grams),
    after abbreviation mapping. Site words, numbers and date/time tokens are ignored.
    """
    stem = path.stem
    tokens = _split_tokens(stem)
    low = [t.lower() for t in tokens]

    # remove date/time, digits
    cleaned = [t for t in low if not (t.isdigit() or _looks_like_date_or_time(t))]
    # remove site words anywhere
    site_words = [w.lower() for w in _split_tokens(site or "")]
    cleaned = [t for t in cleaned if t not in site_words]
    # remove stop tokens
    cleaned = [t for t in cleaned if t not in STOP_TOKENS]
    # abbreviations
    cleaned = [ANIMAL_ABBREV.get(t, t) for t in cleaned]

    hits: List[str] = []
    seen: Set[str] = set()

    def add_if_canonical(phrase: str):
        key = CANONICAL_BY_WORDS.get(phrase.lower().replace("-", " "))
        if key is not None and key not in seen:
            seen.add(key)
            # pretty-case words
            hits.append(" ".join(w.capitalize() for w in key.split()))

    # tri-grams
    for i in range(len(cleaned) - 2):
        phrase = " ".join(cleaned[i:i+3])
        add_if_canonical(phrase)

    # bi-grams
    for i in range(len(cleaned) - 1):
        phrase = " ".join(cleaned[i:i+2])
        add_if_canonical(phrase)

    # singles
    for t in cleaned:
        add_if_canonical(t)

    return hits

def write_keywords_exif(path: Path, tags: List[str]) -> None:
    if not tags or path.suffix.lower() not in {'.jpg', '.jpeg', '.tif', '.tiff'} or piexif is None:
        return
    try:
        ex = piexif.load(str(path))
        keywords = "; ".join(sorted({t.strip() for t in tags if t.strip()}))
        ex['0th'][XPKeywords] = _encode_xp(keywords)
        piexif.insert(piexif.dump(ex), str(path))
        _debug(f"Wrote XPKeywords to {path.name}: {keywords}")
    except Exception as e:
        _warn(f"Failed writing XPKeywords for {path}: {e}")


# =========================
# Main
# =========================
def collect_unique_tags(items: List[Dict[str, object]]) -> List[str]:
    uniq: Dict[str, str] = {}
    for it in items:
        for t in it.get("Tags", []):
            k = t.lower()
            if k not in uniq:
                uniq[k] = t
    return [uniq[k] for k in sorted(uniq.keys())]

def organize_images(
    src_folder: Path,
    recursive: bool,
    site: str,
    include_seconds: bool,
    copyright_holder: str,
    site_info: str = "",
    title: str = "",
    comments: str = "",
    progress_callback=None,
    moved_missing=None
):
    """
    Headless core. Returns (log_csv_path, rows_written, unique_tags_in_run, errors).
    """
    _info(f"Starting Image Organizer in folder: {src_folder} (recursive={recursive})")
    if not src_folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {src_folder}")

    files = iter_images(src_folder, recursive)
    if not files:
        raise RuntimeError("No images found in the selected folder.")

    # read metadata pass
    item_infos = []
    for p in files:
        meta = read_image_metadata(p)
        dt, from_meta = choose_dt_for_filename(p, meta)
        if not from_meta:
            _warn(f"No timestamp in metadata for {p.name}; used file mtime.")
        # enrich tags from filename (exact canonical matches only)
        fn_tags = infer_exact_tags_from_filename(p, site)
        if fn_tags:
            existing_lower = {t.lower() for t in meta.get("Tags", [])}
            for t in fn_tags:
                if t.lower() not in existing_lower:
                    meta.setdefault("Tags", []).append(t)
                    existing_lower.add(t.lower())
        item_infos.append({"path": p, "meta": meta, "dt_for_name": dt})

    unique_tags = collect_unique_tags([i["meta"] for i in item_infos])

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_csv = src_folder / f"rename_log_{ts}.csv"

    base_fields = [
        # identity
        "original_file_name", "new_file_name",
        # what happened to this file
        "status",
        # absolute paths to enable robust revert
        "original_full_path", "new_full_path",
        # clickable Excel links
        "original_link", "new_link",
        # time context
        "datetime_from_metadata", "converted_at",
        # metadata snapshot
        "Comments", "Title", "SiteInfo", "Subject", "Tags",
        "Copyright",
        "CopyrightExisting",
    ]
    header = base_fields + unique_tags

    used_names: Dict[str, int] = {}  # for collision management within this run (per dir)
    rows_out: List[Dict[str, str]] = []
    errors: List[str] = []

    total_items = len(item_infos)
    done_items = 0

    with open(log_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()

        # Files moved aside because they had no Date Taken (moved by the caller
        # before this run). Logged here so the CSV accounts for every file.
        for rec in (moved_missing or []):
            orig_name, new_fp = rec
            moved_row = {
                "original_file_name": orig_name,
                "new_file_name": Path(new_fp).name,
                "status": "moved-no-date",
                "new_full_path": new_fp,
                "new_link": _excel_hyperlink(new_fp, Path(new_fp).name),
            }
            writer.writerow(moved_row)
            rows_out.append(moved_row)

        for info in item_infos:
            p = info["path"]; meta = info["meta"]; dt = info["dt_for_name"]
            ext = p.suffix

            # STRICT user choice: do not auto-include seconds
            new_name = make_filename(dt, site, include_seconds, ext)
            base_name = new_name  # pre-collision name, to detect suffixing below

            # Duplicate handling:
            # 1) resolution suffix, 2) numeric counter
            if new_name in used_names:
                w, h = get_image_size_safe(p)
                if w > 0 and h > 0:
                    cand = append_resolution_suffix(new_name, w, h)
                    if cand not in used_names:
                        new_name = cand
                        used_names[new_name] = 1
                    else:
                        # used_names[cand] counts the files given this name so far
                        ctr = used_names[cand] + 1
                        used_names[cand] = ctr
                        new_name = append_counter_suffix(cand, ctr)
                        used_names[new_name] = 1
                else:
                    ctr = used_names[new_name] + 1
                    used_names[new_name] = ctr
                    new_name = append_counter_suffix(new_name, ctr)
                    used_names[new_name] = 1
            else:
                used_names[new_name] = 1

            try:
                new_path = safe_rename(p, new_name)

                # Title, Comments and Site Information each to their own tag,
                # written only when set and different from what is embedded.
                t_in = (title or "").strip()
                c_in = (comments or "").strip()
                s_in = (site_info or "").strip()
                write_title    = t_in if (t_in and t_in != str(meta.get("Title", "")).strip()) else None
                write_comments = c_in if (c_in and c_in != str(meta.get("Comments", "")).strip()) else None
                write_siteinfo = s_in if (s_in and s_in != str(meta.get("SiteInfoExisting", "")).strip()) else None
                try:
                    write_metadata_fields(new_path, title=write_title,
                                          comments=write_comments, site_info=write_siteinfo)
                except Exception as e:
                    _warn(f"EXIF text-field write issue for {new_path}: {e}")

                # Effective values now in the file (written value, else existing).
                eff_title    = write_title    if write_title    is not None else str(meta.get("Title", ""))
                eff_comments = write_comments if write_comments is not None else str(meta.get("Comments", ""))
                eff_siteinfo = write_siteinfo if write_siteinfo is not None else str(meta.get("SiteInfoExisting", ""))

                # Copyright written only when set and different.
                copyright_written = False
                cp_in = (copyright_holder or "").strip()
                if cp_in and cp_in != str(meta.get("CopyrightExisting", "")).strip():
                    try:
                        write_copyright_exif(new_path, cp_in)
                        copyright_written = True
                    except Exception as e:
                        _warn(f"EXIF Copyright write issue for {new_path}: {e}")

                # Write merged tags back to XPKeywords
                try:
                    write_keywords_exif(new_path, meta.get("Tags", []))
                except Exception as e:
                    _warn(f"Keyword write issue for {new_path}: {e}")

                # Build a human-readable status of what happened to this file.
                # A name status is reported only when an actual rename happened,
                # so an already-correctly-named file is not called renamed.
                status_parts = []
                if new_path.name != p.name:
                    status_parts.append("collision-suffixed" if new_name != base_name else "renamed")
                if copyright_written:
                    status_parts.append("copyright-updated")
                if write_title is not None or write_comments is not None or write_siteinfo is not None:
                    status_parts.append("metadata-updated")
                if not status_parts:
                    status_parts.append("unchanged")
                status = "; ".join(status_parts)

                converted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                original_full_path = str(p.resolve())
                new_full_path = str(new_path.resolve())

                row = {
                    "original_file_name": p.name,
                    "new_file_name": new_path.name,
                    "status": status,
                    "original_full_path": original_full_path,
                    "new_full_path": new_full_path,
                    "original_link": _excel_hyperlink(original_full_path, p.name),
                    "new_link": _excel_hyperlink(new_full_path, new_path.name),
                    "datetime_from_metadata": meta.get("DateTimeFromMetadata", ""),
                    "converted_at": converted_at,
                    "Comments": eff_comments,
                    "Title": eff_title,
                    "SiteInfo": eff_siteinfo,
                    "Subject": str(meta.get("Subject","")),
                    "Tags": "; ".join(meta.get("Tags", [])),
                    "Copyright": copyright_holder or "",
                    "CopyrightExisting": str(meta.get("CopyrightExisting","")),
                }
                tags_lower = {t.lower() for t in meta.get("Tags", [])}
                for t in unique_tags:
                    row[t] = 1 if t.lower() in tags_lower else 0

                writer.writerow(row)
                rows_out.append(row)
                _info(f"Renamed {p.name} -> {new_path.name}")
            except Exception as e:
                msg = f"Rename failed for {p}: {e}"
                _err(msg); errors.append(msg)
                # Record the failure in the CSV so it accounts for every file.
                err_row = {
                    "original_file_name": p.name,
                    "new_file_name": "",
                    "status": f"error: {e}",
                    "original_full_path": str(p.resolve()),
                }
                writer.writerow(err_row)
                rows_out.append(err_row)

            done_items += 1
            if progress_callback is not None:
                try:
                    progress_callback(done_items, total_items)
                except Exception:
                    pass

    _info(f"Wrote CSV log: {log_csv}")
    return log_csv, rows_out, unique_tags, errors


def example_filename(site: str, include_seconds: bool, example_dt: Optional[datetime] = None, ext: str = ".jpg") -> str:
    """
    Example preview (UI): respects only the checkbox; does not auto-include seconds.
    """
    if example_dt is None: example_dt = datetime.now()
    return make_filename(example_dt, site, include_seconds, ext)


# =========================
# Revert
# =========================
def revert_operation(src_folder: Path, log_csv: Path, progress_callback=None) -> Tuple[int, List[str]]:
    """
    Revert renames using the CSV log: new_full_path -> original_full_path.
    Falls back to src_folder/new_file_name -> src_folder/original_file_name if abs paths absent.
    Avoids overwriting: if original exists, the 'new' file is moved to _revert_conflicts/.
    Returns: (reverted_count, error_messages)
    """
    reverted = 0
    errors: List[str] = []
    try:
        with log_csv.open(newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            has_abs_cols = {"original_full_path", "new_full_path"}.issubset(reader.fieldnames or [])
            rows = list(reader)
            total_rows = len(rows)
            done_rows = 0
            for row in rows:
                done_rows += 1
                if progress_callback is not None:
                    try:
                        progress_callback(done_rows, total_rows)
                    except Exception:
                        pass

                orig_name = row.get("original_file_name") or ""
                new_name  = row.get("new_file_name") or ""
                if not orig_name or not new_name:
                    continue
                # Files moved aside for having no Date Taken were not renamed by this run and have no
                # original path in the log; they are left where they are.
                if row.get("status") == "moved-no-date":
                    continue

                # Prefer absolute paths if present
                if has_abs_cols:
                    orig_path = Path(row.get("original_full_path", "")).resolve()
                    new_path  = Path(row.get("new_full_path", "")).resolve()
                else:
                    orig_path = (src_folder / orig_name).resolve()
                    new_path  = (src_folder / new_name).resolve()

                try:
                    if not new_path.exists():
                        # try fallback when absolute path points nowhere
                        fallback_new = (src_folder / new_name).resolve()
                        if fallback_new.exists():
                            new_path = fallback_new
                        else:
                            errors.append(f"Missing file to revert: {new_path}")
                            continue

                    # If original already exists, don't overwrite—move 'new' into conflicts
                    if orig_path.exists():
                        conflict_dir = src_folder / "_revert_conflicts"
                        conflict_dir.mkdir(exist_ok=True)
                        target = conflict_dir / new_path.name
                        i = 1
                        while target.exists():
                            target = conflict_dir / f"{new_path.stem}_{i:02d}{new_path.suffix}"
                            i += 1
                        new_path.rename(target)
                        errors.append(f"Conflict: {orig_path.name} exists. Moved {new_path.name} -> {target.name}")
                        continue

                    # Ensure destination dir exists (handles nested originals)
                    orig_path.parent.mkdir(parents=True, exist_ok=True)
                    new_path.rename(orig_path)
                    reverted += 1

                except Exception as e:
                    errors.append(f"Failed revert {new_name} -> {orig_name}: {e}")

    except Exception as e:
        errors.append(f"Failed to read log CSV: {e}")

    return reverted, errors

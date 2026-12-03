"""Image Organizer core (image_organizer.py): metadata reading, naming, renaming, CSV log and revert.

All files are small generated images in pytest's temporary folder. Tests marked xfail(strict=True)
document known bugs; each one starts passing, and is reported as XPASS, when its bug is fixed.
"""
import csv
import warnings
from datetime import datetime
from pathlib import Path

import piexif
import pytest
from PIL import Image

import GRIME_AI.image_organizer as io


def make_jpeg(path, when=None, size=(8, 8), title=None, keywords=None, copyright_=None, site_info=None):
    exif = {"0th": {}, "Exif": {}}
    if when:
        exif["Exif"][piexif.ExifIFD.DateTimeOriginal] = when.encode()
    if title:
        exif["0th"][io.XPTitle] = io._encode_xp(title)
    if keywords:
        exif["0th"][io.XPKeywords] = io._encode_xp(keywords)
    if copyright_:
        exif["0th"][piexif.ImageIFD.Copyright] = copyright_.encode()
    if site_info:
        exif["0th"][piexif.ImageIFD.ImageDescription] = site_info.encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "gray").save(path, exif=piexif.dump(exif))
    return path


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------------------------------------------------
# XP encoding and XMP
# ----------------------------------------------------------------------------------------------------------------------
def test_xp_round_trip():
    assert io._decode_xp(io._encode_xp("Héron; deer")) == "Héron; deer"


@pytest.mark.parametrize("value, expected", [
    (list(io._encode_xp("abc")), "abc"),
    ("plain", "plain"),
    (None, ""),
    (12, ""),
])
def test_decode_xp_types(value, expected):
    assert io._decode_xp(value) == expected


XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/">
<rdf:Description><dc:title><rdf:Alt><rdf:li>My Title</rdf:li></rdf:Alt></dc:title>
<dc:description><rdf:Alt><rdf:li>My Comment</rdf:li></rdf:Alt></dc:description>
<dc:subject><rdf:Bag><rdf:li>Beaver</rdf:li><rdf:li>Raccoon</rdf:li></rdf:Bag></dc:subject>
<dc:rights><rdf:Alt><rdf:li>UNL</rdf:li></rdf:Alt></dc:rights>
<xmp:Label>Red</xmp:Label></rdf:Description></rdf:RDF></x:xmpmeta>"""


def test_parse_xmp_for_fields():
    assert io.parse_xmp_for_fields(XMP) == {
        "Title": "My Title", "Subject": "Red", "Comments": "My Comment",
        "Tags": ["Beaver", "Raccoon"], "Rights": "UNL",
    }


def test_parse_xmp_bad_xml_returns_empty_fields():
    assert io.parse_xmp_for_fields("<x:xmpmeta>broken")["Title"] == ""


def test_read_xmp_chunks(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"junk" + XMP.encode() + b"tail")
    assert io.read_xmp_chunks(path) == XMP
    path.write_bytes(b"no xmp here")
    assert io.read_xmp_chunks(path) is None


# ----------------------------------------------------------------------------------------------------------------------
# read_image_metadata
# ----------------------------------------------------------------------------------------------------------------------
def test_read_image_metadata(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42", title="T1", keywords="Beaver; Raccoon",
                     copyright_="UNL", site_info="Kearney, NE")
    meta = io.read_image_metadata(path)
    assert meta["DateTimeFromMetadata"] == "2024-05-10 15:15:42"
    assert meta["HasSeconds"] is True
    assert meta["Title"] == "T1"
    assert meta["Tags"] == ["Beaver", "Raccoon"]
    assert meta["CopyrightExisting"] == "UNL"
    assert meta["SiteInfoExisting"] == "Kearney, NE"


def test_read_image_metadata_no_exif(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(path)
    meta = io.read_image_metadata(path)
    assert meta["DateTimeFromMetadata"] == ""
    assert meta["Tags"] == []


# ----------------------------------------------------------------------------------------------------------------------
# Discovery and file operations
# ----------------------------------------------------------------------------------------------------------------------
def test_iter_images_filters_and_recurses(tmp_path):
    make_jpeg(tmp_path / "a.jpg")
    make_jpeg(tmp_path / "sub" / "b.JPG")
    (tmp_path / "notes.txt").write_text("x")
    assert {p.name for p in io.iter_images(tmp_path, recursive=False)} == {"a.jpg"}
    assert {p.name for p in io.iter_images(tmp_path, recursive=True)} == {"a.jpg", "b.JPG"}


def test_scan_for_datetime_presence(tmp_path):
    make_jpeg(tmp_path / "dated.jpg", "2024:05:10 15:15:42")
    make_jpeg(tmp_path / "undated.jpg")
    has_dt, missing_dt = io.scan_for_datetime_presence(tmp_path, recursive=False)
    assert [p.name for p in has_dt] == ["dated.jpg"]
    assert [p.name for p in missing_dt] == ["undated.jpg"]


def test_scan_for_datetime_presence_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.scan_for_datetime_presence(tmp_path / "nope", recursive=False)


def test_move_files_to_subfolder_avoids_overwrite(tmp_path):
    a = make_jpeg(tmp_path / "x" / "same.jpg")
    b = make_jpeg(tmp_path / "y" / "same.jpg")
    sub = io.move_files_to_subfolder([a, b], tmp_path)
    assert sub.name.startswith("_NoDateTaken_")
    assert sorted(p.name for p in sub.iterdir()) == ["same.jpg", "same_001.jpg"]


def test_estimate_minute_collision_count(tmp_path):
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:01")
    make_jpeg(tmp_path / "b.jpg", "2024:05:10 15:15:59")
    make_jpeg(tmp_path / "c.jpg", "2024:05:10 15:16:00")
    assert io.estimate_minute_collision_count(io.iter_images(tmp_path, False), "KOLA") == 1


# ----------------------------------------------------------------------------------------------------------------------
# Naming helpers
# ----------------------------------------------------------------------------------------------------------------------
WHEN = datetime(2024, 5, 10, 15, 15, 42)


@pytest.mark.parametrize("site, seconds, expected", [
    ("KOLA", True, "20240510_151542_KOLA.jpg"),
    ("KOLA", False, "20240510_1515_KOLA.jpg"),
    ("  ", False, "20240510_1515.jpg"),
    ("", True, "20240510_151542.jpg"),
])
def test_make_filename(site, seconds, expected):
    assert io.make_filename(WHEN, site, seconds, ".jpg") == expected
    assert io.example_filename(site, seconds, WHEN) == expected


def test_choose_dt_prefers_metadata_then_mtime(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg")
    assert io.choose_dt_for_filename(path, {"DateTimeFromMetadata": "2024-05-10 15:15:42"}) == (WHEN, True)
    dt_, from_meta = io.choose_dt_for_filename(path, {"DateTimeFromMetadata": ""})
    assert from_meta is False
    assert dt_ == datetime.fromtimestamp(path.stat().st_mtime)


def test_suffix_helpers():
    assert io.append_resolution_suffix("a_b.jpg", 640, 480) == "a_b_640x480.jpg"
    assert io.append_counter_suffix("a_b.jpg", 3) == "a_b_03.jpg"


def test_get_image_size_safe(tmp_path):
    assert io.get_image_size_safe(make_jpeg(tmp_path / "a.jpg", size=(20, 10))) == (20, 10)
    assert io.get_image_size_safe(tmp_path / "missing.jpg") == (0, 0)


def test_safe_rename(tmp_path):
    a = make_jpeg(tmp_path / "a.jpg")
    assert io.safe_rename(a, "a.jpg") == a  # already named: unchanged, no _001
    make_jpeg(tmp_path / "taken.jpg")
    assert io.safe_rename(a, "taken.jpg").name == "taken_001.jpg"


def test_excel_hyperlink_escapes_quotes():
    assert io._excel_hyperlink(r'C:\a "b".jpg', 'a "b".jpg') == r'=HYPERLINK("C:\a ""b"".jpg","a ""b"".jpg")'


@pytest.mark.parametrize("orig, title, site, expected", [
    ("", "", "", ""),
    ("C", "", "", "C"),
    ("C", "T", "", "C | T"),
    ("C", "T", "S", "C | T\nS"),
    ("", "", "S", "S"),
])
def test_compose_final_comments(orig, title, site, expected):
    assert io.compose_final_comments(orig, title, site) == expected


def test_collect_unique_tags_case_insensitive_sorted():
    items = [{"Tags": ["Raccoon", "beaver"]}, {"Tags": ["Beaver", "Coyote"]}]
    assert io.collect_unique_tags(items) == ["beaver", "Coyote", "Raccoon"]


# ----------------------------------------------------------------------------------------------------------------------
# Tags from filenames
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, site, expected", [
    ("20240510_1515_Raccoon.jpg", "", ["Raccoon"]),
    ("IMG_0042_beaver_coyote.jpg", "", ["Beaver", "Coyote"]),
    ("WTD_gbh.jpg", "", ["White-tailed Deer", "Great Blue Heron"]),
    ("GreatBlueHeron_x.jpg", "", ["Great Blue Heron"]),
    ("KOLA_Raccoon.jpg", "Kola", ["Raccoon"]),
    ("DSC_1234.jpg", "", []),
    ("sevmveblack29ambinc_2025_04_15_125153.jpg", "", []),
    ("MO_Missouri_River_at_Hermann___2022-11-14T20-00-30Z.jpg", "MO_Missouri_River_at_Hermann", []),
])
def test_infer_exact_tags_from_filename(name, site, expected):
    assert io.infer_exact_tags_from_filename(Path(name), site) == expected


@pytest.mark.xfail(strict=True, reason="Bug: the hyphen in 'white-tailed deer' is split away, "
                                       "so the canonical tag can only match through the WTD abbreviation.")
def test_infer_tags_white_tailed_deer_spelled_out():
    assert io.infer_exact_tags_from_filename(Path("White-tailed_Deer_01.jpg"), "") == ["White-tailed Deer"]


# ----------------------------------------------------------------------------------------------------------------------
# EXIF writes
# ----------------------------------------------------------------------------------------------------------------------
def test_write_metadata_fields_and_copyright_and_keywords(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    io.write_metadata_fields(path, title="T", comments="C", site_info="S")
    io.write_copyright_exif(path, "UNL")
    io.write_keywords_exif(path, ["Raccoon", "Beaver", "Raccoon "])
    meta = io.read_image_metadata(path)
    assert (meta["Title"], meta["Comments"], meta["SiteInfoExisting"]) == ("T", "C", "S")
    assert meta["CopyrightExisting"] == "UNL"
    assert meta["Tags"] == ["Beaver", "Raccoon"]
    assert meta["DateTimeFromMetadata"] == "2024-05-10 15:15:42"


def test_write_metadata_fields_only_writes_given_fields(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg", title="Keep")
    io.write_metadata_fields(path, comments="New")
    meta = io.read_image_metadata(path)
    assert (meta["Title"], meta["Comments"]) == ("Keep", "New")


def test_writes_skip_png(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(path)
    before = path.read_bytes()
    io.write_metadata_fields(path, title="T")
    io.write_copyright_exif(path, "UNL")
    io.write_keywords_exif(path, ["Raccoon"])
    assert path.read_bytes() == before


def test_write_comments_and_clear_title(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg", title="T")
    meta = io.read_image_metadata(path)
    meta["Comments"] = "C"
    assert io.write_comments_and_clear_title(path, meta, "S") == "C | T\nS"
    after = io.read_image_metadata(path)
    assert (after["Title"], after["Comments"]) == ("", "C | T\nS")


# ----------------------------------------------------------------------------------------------------------------------
# organize_images
# ----------------------------------------------------------------------------------------------------------------------
def test_organize_images_renames_writes_and_logs(tmp_path):
    make_jpeg(tmp_path / "raccoon_a.jpg", "2024:05:10 15:15:42")
    make_jpeg(tmp_path / "b.jpg", "2024:05:11 08:00:00", copyright_="UNL")
    progress = []
    log_csv, rows, tags, errors = io.organize_images(
        tmp_path, False, "KOLA", True, "UNL", site_info="Kearney", title="Title",
        progress_callback=lambda d, t: progress.append((d, t)))

    assert errors == []
    assert tags == ["Raccoon"]
    assert progress[-1] == (2, 2)
    names = sorted(p.name for p in tmp_path.glob("*.jpg"))
    assert names == ["20240510_151542_KOLA.jpg", "20240511_080000_KOLA.jpg"]

    by_new = {r["new_file_name"]: r for r in read_csv(log_csv)}
    a = by_new["20240510_151542_KOLA.jpg"]
    assert a["original_file_name"] == "raccoon_a.jpg"
    assert a["status"] == "renamed; copyright-updated; metadata-updated"
    assert a["Raccoon"] == "1"
    b = by_new["20240511_080000_KOLA.jpg"]
    assert b["status"] == "renamed; metadata-updated"  # copyright already UNL
    assert b["Raccoon"] == "0"

    meta = io.read_image_metadata(tmp_path / "20240510_151542_KOLA.jpg")
    assert (meta["Title"], meta["SiteInfoExisting"], meta["CopyrightExisting"]) == ("Title", "Kearney", "UNL")
    assert meta["Tags"] == ["Raccoon"]


def test_organize_images_rerun_reports_unchanged(tmp_path):
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    io.organize_images(tmp_path, False, "KOLA", True, "")
    _, rows, _, _ = io.organize_images(tmp_path, False, "KOLA", True, "")
    assert [(r["new_file_name"], r["status"]) for r in rows] == [("20240510_151542_KOLA.jpg", "unchanged")]


def test_organize_images_resolution_suffix_on_collision(tmp_path):
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:01", size=(8, 8))
    make_jpeg(tmp_path / "b.jpg", "2024:05:10 15:15:02", size=(16, 8))
    _, rows, _, _ = io.organize_images(tmp_path, False, "KOLA", False, "")
    names = sorted(r["new_file_name"] for r in rows)
    assert len(names) == 2
    assert "20240510_1515_KOLA.jpg" in names
    assert any(n.endswith(("_8x8.jpg", "_16x8.jpg")) for n in names)


@pytest.mark.xfail(strict=True, reason="Bug: the collision counter is looked up under the pre-counter name, so it "
                                       "stays at _02 and the disk-level fallback adds _001 (e.g. _8x8_02_001).")
def test_organize_images_counter_increments(tmp_path):
    for i in range(4):
        make_jpeg(tmp_path / f"a{i}.jpg", f"2024:05:10 15:15:{i:02d}")
    _, rows, _, _ = io.organize_images(tmp_path, False, "KOLA", False, "")
    assert sorted(r["new_file_name"] for r in rows) == [
        "20240510_1515_KOLA.jpg", "20240510_1515_KOLA_8x8.jpg",
        "20240510_1515_KOLA_8x8_02.jpg", "20240510_1515_KOLA_8x8_03.jpg"]


def test_organize_images_uses_mtime_when_no_date(tmp_path):
    path = make_jpeg(tmp_path / "a.jpg")
    expected = io.make_filename(datetime.fromtimestamp(path.stat().st_mtime), "", True, ".jpg")
    _, rows, _, _ = io.organize_images(tmp_path, False, "", True, "")
    assert rows[0]["new_file_name"] == expected


def test_organize_images_logs_moved_missing(tmp_path):
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    moved = str(tmp_path / "_NoDateTaken_x" / "n.jpg")
    _, rows, _, _ = io.organize_images(tmp_path, False, "", True, "", moved_missing=[("n.jpg", moved)])
    assert rows[0]["status"] == "moved-no-date"
    assert rows[0]["new_full_path"] == moved


def test_organize_images_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.organize_images(tmp_path / "nope", False, "", True, "")
    with pytest.raises(RuntimeError):
        io.organize_images(tmp_path, False, "", True, "")


def test_organize_images_rename_failure_is_logged(tmp_path, monkeypatch):
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")

    def boom(path, new_name):
        raise OSError("locked")

    monkeypatch.setattr(io, "safe_rename", boom)
    _, rows, _, errors = io.organize_images(tmp_path, False, "", True, "")
    assert len(errors) == 1
    assert rows[0]["status"] == "error: locked"
    assert (tmp_path / "a.jpg").exists()


# ----------------------------------------------------------------------------------------------------------------------
# revert_operation
# ----------------------------------------------------------------------------------------------------------------------
def test_revert_restores_original_names(tmp_path):
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    make_jpeg(tmp_path / "sub" / "b.jpg", "2024:05:11 08:00:00")
    log_csv, _, _, _ = io.organize_images(tmp_path, True, "KOLA", True, "")
    progress = []
    reverted, errors = io.revert_operation(tmp_path, log_csv, lambda d, t: progress.append((d, t)))
    assert (reverted, errors) == (2, [])
    assert (tmp_path / "a.jpg").exists() and (tmp_path / "sub" / "b.jpg").exists()
    assert progress[-1] == (2, 2)


def test_revert_conflict_moves_aside(tmp_path):
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    log_csv, _, _, _ = io.organize_images(tmp_path, False, "", True, "")
    make_jpeg(tmp_path / "a.jpg")  # a new file now holds the original name
    reverted, errors = io.revert_operation(tmp_path, log_csv)
    assert reverted == 0
    assert errors and errors[0].startswith("Conflict:")
    assert (tmp_path / "_revert_conflicts" / "20240510_151542.jpg").exists()


def test_revert_missing_file_reported(tmp_path):
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    log_csv, _, _, _ = io.organize_images(tmp_path, False, "", True, "")
    (tmp_path / "20240510_151542.jpg").unlink()
    reverted, errors = io.revert_operation(tmp_path, log_csv)
    assert reverted == 0
    assert errors[0].startswith("Missing file to revert")


def test_revert_relative_names_fallback(tmp_path):
    make_jpeg(tmp_path / "new.jpg")
    log_csv = tmp_path / "log.csv"
    log_csv.write_text("original_file_name,new_file_name\nold.jpg,new.jpg\n", encoding="utf-8")
    assert io.revert_operation(tmp_path, log_csv) == (1, [])
    assert (tmp_path / "old.jpg").exists()


def test_revert_unreadable_log(tmp_path):
    reverted, errors = io.revert_operation(tmp_path, tmp_path / "missing.csv")
    assert reverted == 0
    assert errors[0].startswith("Failed to read log CSV")


@pytest.mark.xfail(strict=True, reason="Bug: moved-no-date rows have an empty original_full_path, which resolves to "
                                       "the current folder, so revert moves the file into _revert_conflicts.")
def test_revert_leaves_moved_no_date_rows_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    no_date = tmp_path / "n.png"
    Image.new("RGB", (8, 8)).save(no_date)
    sub = io.move_files_to_subfolder([no_date], tmp_path)
    moved = sub / "n.png"
    make_jpeg(tmp_path / "a.jpg", "2024:05:10 15:15:42")
    log_csv, _, _, _ = io.organize_images(tmp_path, False, "", True, "",
                                          moved_missing=[("n.png", str(moved.resolve()))])
    _, errors = io.revert_operation(tmp_path, log_csv)
    assert errors == []
    assert not (tmp_path / "_revert_conflicts").exists()


# ----------------------------------------------------------------------------------------------------------------------
# Source hygiene
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="The _excel_hyperlink docstring (line 449) contains C:\\full\\path, "
                                       "an invalid escape ('\\p') in a non-raw string.")
def test_source_has_no_invalid_escapes():
    source = Path(io.__file__).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compile(source, io.__file__, "exec")

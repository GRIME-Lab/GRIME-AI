#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@huskers.unl.edu, johnstranzl@gmail.com
# Created: Dec 3, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""ml_core/model_card.py: the Hugging Face style model card (Markdown) and its PDF.

Image names in the split manifests are real PhenoCam and USGS names. The PDF test is skipped when fpdf2 is not installed.
"""
import pytest

from GRIME_AI.ml_core import model_card as mc

PHENOCAM_NOON = [f"sevmveblack{n}ambinc_2025_04_15_12{m:02d}53.jpg" for n, m in ((29, 51), (14, 11), (19, 30))]
USGS = ["MO_Missouri_River_at_Hermann___2022-11-14T20-00-30Z.jpg",
        "MO_Missouri_River_at_Hermann___2023-07-02T14-00-32Z.jpg"]


def info(**over):
    base = {
        "site_name": "sevmveblack",
        "target_label": "Herbaceous Cover",
        "base_checkpoint": "sam2.1_hiera_large.pt",
        "categories": [{"id": 1, "name": "Herbaceous"}, {"id": 2, "name": "Soil"}],
        "best_eval": {"epoch": 12, "checkpoint_file": "best_ep012.torch", "dice": 0.91234, "iou": 0.84,
                      "val_loss": 0.1, "target_pixel_fraction": 0.3456},
        "final_epoch": {"dice": 0.9},
        "split_manifest": {"train": [{"file_name": n} for n in PHENOCAM_NOON[:2]],
                           "val": [{"file_name": PHENOCAM_NOON[2]}],
                           "split_settings": {"train_split": 0.9, "val_split": 0.1}},
        "foreground_stats": {"train": {"count": 2, "mean": 0.3, "median": 0.31, "std": 0.02}},
        "prompt_protocol": {"train": "pooled", "val": "pooled", "max_positives": 8, "negative_balance": 3},
        "blob_filter_radius_pct": 12.345,
        "formatted_time": "2026-12-03 10:00",
        "learning_rate": 1e-4,
        "early_stopped": True, "early_stop_epoch": 20,
        "platform": {"device": "CUDA", "gpu": "NVIDIA RTX 4090", "os": "Windows 11 Pro (build 10.0.22631)",
                     "python": "3.11.7", "pytorch": "2.5.1", "mixed_precision": "bf16"},
        "split_manifest_file": "split_manifest.json",
    }
    base.update(over)
    return base


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, expected", [
    ("sevmveblack29ambinc_2025_04_15_125153.jpg", (2025, 4, 15, 12, 51, 53)),
    ("20210615_123456.jpg", (2021, 6, 15, 12, 34, 56)),
    ("20210615T123456.jpg", (2021, 6, 15, 12, 34, 56)),
    ("site_2025_13_40_125153.jpg", None),
    ("no_date.jpg", None),
])
def test_parse_timestamp(name, expected):
    stamp = mc._parse_timestamp(name)
    assert (stamp and stamp.timetuple()[:6]) == expected


def test_parse_timestamp_usgs():
    assert mc._parse_timestamp(USGS[0]).timetuple()[:6] == (2022, 11, 14, 20, 0, 30)


def test_fmt():
    assert mc._fmt(0.123456) == "0.1235"
    assert mc._fmt(12.345, "{:.1f}") == "12.3"
    assert mc._fmt(None) == mc._fmt("x") == "N/A"


def test_coverage():
    cov = mc._coverage([{"file_name": n} for n in PHENOCAM_NOON] + [{"file_name": "no_date.jpg"}])
    assert (cov["first"], cov["last"], cov["parsed"], cov["total"]) == ("2025-04-15", "2025-04-15", 3, 4)
    assert cov["months"] == {"Apr": 3}
    assert cov["hours"] == ["12:11", "12:30", "12:51"]
    assert mc._coverage([{"file_name": "no_date.jpg"}]) is None


def test_metrics_table():
    table = mc._metrics_table({"dice": 0.9, "iou": 0.8}, {"dice": 0.85}).splitlines()
    assert table[0] == "| Metric | Saved model (best checkpoint) | Final epoch |"
    assert table[2] == "| Dice (target class) | 0.9000 | 0.8500 |"
    assert table[3] == "| IoU (target class) | 0.8000 | N/A |"
    assert len(table) == 9


# ----------------------------------------------------------------------------------------------------------------------
# build_model_card
# ----------------------------------------------------------------------------------------------------------------------
def test_card_front_matter():
    card = mc.build_model_card(info())
    front = card.split("---")[1]
    assert "base_model: facebook/sam2.1-hiera-large" in front
    assert "base_model_relation: finetune" in front
    assert "  - herbaceous-cover" in front
    assert card.startswith("---\nlicense: apache-2.0")


def test_card_body_values():
    card = mc.build_model_card(info())
    assert "# GRIME AI SAM 2 fine-tune: Herbaceous Cover (sevmveblack)" in card
    assert "| Annotation categories | Herbaceous (id 1), Soil (id 2) |" in card
    assert "max positives 8, negative balance 3:1" in card
    assert "| Blob filter radius | 12.3% of image diagonal |" in card
    assert 'ckpt = torch.load("best_ep012.torch"' in card
    assert "- Training images: 2" in card and "- Validation images: 1" in card
    assert "- Date range: 2025-04-15 to 2025-04-15" in card
    assert "- Target pixel fraction (train): mean 0.3000, median 0.3100, std 0.0200" in card
    assert "| Early stopping | triggered at epoch 20 |" in card
    assert "| GPU | NVIDIA RTX 4090 |" in card
    assert "| Dice (target class) | 0.9123 | 0.9000 |" in card
    assert "No-skill average precision equals the target pixel fraction, 0.3456." in card
    assert all(f"| `{k}` |" in card for k, _ in mc.CHECKPOINT_KEYS)


def test_card_limitations():
    card = mc.build_model_card(info())
    assert "Training images cover only 12:11, 12:51" in card
    assert "Months absent from training: Jan, Feb, Mar, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec." in card
    assert "Validation uses 1 image(s)" in card


def test_card_with_minimal_info():
    card = mc.build_model_card({})
    assert "# GRIME AI SAM 2 fine-tune: target (unknown_site)" in card
    assert "base_model:" not in card
    assert "| Device | N/A |" in card
    assert 'torch.load("<checkpoint>.torch"' in card
    assert "- Training images: N/A" in card


# ----------------------------------------------------------------------------------------------------------------------
# Markdown to PDF helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_inline_markdown():
    assert mc._inline("[SAM 2 paper](https://arxiv.org)") == "SAM 2 paper (https://arxiv.org)"
    assert mc._inline("[https://x.org](https://x.org)") == "https://x.org"
    assert mc._inline(f"Author: {mc.TODO}") == "Author: __[To be completed by the model author]__"
    assert mc._inline("**bold** `code`", keep_bold=False) == "bold code"
    assert mc._inline("Gauß – ok") == "Gauß ? ok"  # characters outside Latin-1 become ?


def test_front_matter_split_and_rows():
    fm, body = mc._split_front_matter("---\nlicense: apache-2.0\ntags:\n  - a\n  - b\n---\n# Title")
    assert body == ["# Title"]
    assert mc._front_matter_rows(fm) == [["license", "apache-2.0"], ["tags", "a, b"]]
    assert mc._split_front_matter("# No front matter") == ([], ["# No front matter"])


def test_write_model_card_writes_markdown_and_pdf(tmp_path):
    pytest.importorskip("fpdf")
    path = mc.write_model_card(str(tmp_path / "cards" / "model_card.md"), info())
    assert open(path, encoding="utf-8").read() == mc.build_model_card(info())
    pdf = tmp_path / "cards" / "model_card.pdf"
    assert pdf.read_bytes().startswith(b"%PDF")


def test_write_model_card_without_pdf(tmp_path):
    mc.write_model_card(str(tmp_path / "card.md"), info(), write_pdf=False)
    assert not (tmp_path / "card.pdf").exists()

"""Checks on the labeled dataset in data/."""

from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent.parent / "data"
SPLITS = ["train", "val", "test"]


@pytest.mark.parametrize("split", SPLITS)
def test_every_image_has_a_label(split):
    images = list((DATA / "images" / split).glob("*.jpg"))
    assert images
    missing = [p.name for p in images if not (DATA / "labels" / split / f"{p.stem}.txt").exists()]
    assert missing == []


@pytest.mark.parametrize("split", SPLITS)
def test_labels_are_valid_boxes(split):
    bad = []
    for label in (DATA / "labels" / split).glob("*.txt"):
        for line in label.read_text().splitlines():
            parts = line.split()
            if parts and not (len(parts) == 5 and int(parts[0]) < 5
                              and all(0 <= float(v) <= 1 for v in parts[1:])):
                bad.append(label.name)
    assert bad == []


def test_no_image_in_two_splits():
    names = [p.stem for split in SPLITS for p in (DATA / "images" / split).glob("*.jpg")]
    assert len(names) == len(set(names))

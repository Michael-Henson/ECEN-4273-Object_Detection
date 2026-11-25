"""Unit tests for scripts/scrape_images.py. Network calls are replaced with fakes."""

import csv
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import scrape_images as si  # noqa: E402


def make_image(seed, size=(400, 300)):
    """A distinct test image per seed: a bright square at a seed-dependent spot."""
    image = Image.new("RGB", size, (20, 20, 20))
    x = (seed * 37) % (size[0] - 100)
    y = (seed * 53) % (size[1] - 100)
    image.paste((240, 200, 40), (x, y, x + 100, y + 100))
    return image


def to_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_dhash_identical_and_resized_images_match():
    image = make_image(1)
    assert si.dhash(image) == si.dhash(image.copy())
    assert si.hamming(si.dhash(image), si.dhash(image.resize((800, 600)))) <= 2


def test_dhash_different_images_differ():
    assert si.hamming(si.dhash(make_image(1)), si.dhash(make_image(4))) > 5


def test_parse_bing_html_extracts_urls():
    page = ('<a class="iusc" m="{&quot;murl&quot;:&quot;https://x.com/a.jpg&quot;,'
            '&quot;purl&quot;:&quot;https://x.com/page&quot;}">')
    assert si.parse_bing_html(page) == [{"image_url": "https://x.com/a.jpg",
                                         "page_url": "https://x.com/page",
                                         "license": "unknown", "author": ""}]


def test_next_number_continues_after_files_and_rows(tmp_path):
    (tmp_path / "darion_dalek_004.jpg").touch()
    rows = [{"filename": "darion_dalek_009.jpg"}]
    assert si.next_number(tmp_path, "darion_dalek", rows) == 10
    assert si.next_number(tmp_path / "empty", "darion_dalek", []) == 1


def test_group_is_shared_per_page():
    assert si.group_for("https://a.com/p", "x.jpg") == si.group_for("https://a.com/p", "y.jpg")
    assert si.group_for("https://a.com/p", "x.jpg") != si.group_for("https://a.com/q", "x.jpg")


@pytest.fixture
def fake_web(monkeypatch):
    """Serve fake search results and image bytes instead of using the internet."""
    images = {
        "https://img/1.jpg": to_bytes(make_image(1)),
        "https://img/1-copy.jpg": to_bytes(make_image(1)),        # duplicate
        "https://img/small.jpg": to_bytes(make_image(2, (120, 90))),  # too small
        "https://img/broken.jpg": b"not an image",
        "https://img/4.jpg": to_bytes(make_image(4)),
    }
    results = [{"image_url": url, "page_url": f"https://page/{i}", "license": "CC BY 4.0",
                "author": "Tester"} for i, url in enumerate(images)]
    monkeypatch.setitem(si.SOURCES, "commons", lambda q, limit, s: results[:limit])
    monkeypatch.setattr(si, "download", lambda url, s, max_bytes: images.get(url))


def test_collect_filters_junk_and_logs_sources(tmp_path, fake_web):
    args = si.parse_args(["--query", "dalek", "--sources", "commons", "--out", str(tmp_path),
                          "--compare-dir", str(tmp_path / "none"), "--delay", "0"])
    kept, rejected = si.collect(args)

    assert kept == 2
    assert rejected == {"duplicate": 1, "too small (120x90)": 1, "not a valid image": 1}
    assert sorted(p.name for p in tmp_path.glob("*.jpg")) == ["darion_dalek_001.jpg",
                                                              "darion_dalek_002.jpg"]
    with (tmp_path / "darion_dalek_sources.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["image_url"] for r in rows] == ["https://img/1.jpg", "https://img/4.jpg"]
    assert rows[0]["license"] == "CC BY 4.0" and rows[0]["query"] == "dalek"

    # A second run skips URLs already kept or rejected.
    assert si.collect(args) == (0, {})


def test_prune_removes_rows_for_deleted_images(tmp_path, fake_web):
    args = si.parse_args(["--query", "dalek", "--sources", "commons", "--out", str(tmp_path),
                          "--compare-dir", str(tmp_path / "none"), "--delay", "0"])
    si.collect(args)
    (tmp_path / "darion_dalek_001.jpg").unlink()
    assert si.prune(tmp_path, "darion_dalek") == 1
    assert [r["filename"] for r in si.read_rows(tmp_path / "darion_dalek_sources.csv")] == [
        "darion_dalek_002.jpg"]


def test_contact_sheet_is_created(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"darion_dalek_{i:03d}.jpg"
        make_image(i).save(path)
        paths.append(path)
    sheets = si.contact_sheets(paths, tmp_path / "_review")
    assert len(sheets) == 1 and sheets[0].exists()

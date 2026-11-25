"""Collect candidate images for a custom class and log where each one came from.

Searches Wikimedia Commons and/or Bing Images, downloads results, filters out
junk, saves keepers with sequential names (``darion_dalek_001.jpg`` ...), and
appends one row per image to a sources CSV so the dataset can be reproduced.

Filters applied to every download:
  * files that are not valid images, or are larger than ``--max-mb``
  * images whose shorter side is below ``--min-side`` pixels
  * exact and near-duplicates of images already kept, or of images in the
    team dataset (``--compare-dir``, default ``data/images``)

After each run a contact sheet (thumbnail grid) is written to ``_review/`` so
the remaining junk can be spotted quickly. Delete unwanted files from the
output folder, then run with ``--prune`` to drop their rows from the CSV.

Examples:
    python scripts/scrape_images.py --query "dalek" --query "dalek cosplay"
    python scripts/scrape_images.py --queries-file scripts/dalek_queries.txt --per-query 40
    python scripts/scrape_images.py --prune
"""

import argparse
import csv
import hashlib
import html
import io
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image, ImageDraw, UnidentifiedImageError

from project_paths import ROOT, project_path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CSV_FIELDS = ["filename", "source", "url", "image_url", "license", "author",
              "query", "group", "notes"]
USER_AGENT = ("ECEN4273-ObjectDetection-Scraper/1.0 "
              "(Oklahoma State University class project)")
BROWSER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 "
                 "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")


# --------------------------------------------------------------------------
# Image hashing (near-duplicate detection)
# --------------------------------------------------------------------------

def dhash(image, size=8):
    """Return a 64-bit difference hash; similar images give similar hashes."""
    gray = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = list(gray.tobytes())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = pixels[row * (size + 1) + col]
            right = pixels[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def hamming(a, b):
    """Number of differing bits between two hashes."""
    return bin(a ^ b).count("1")


def is_near_duplicate(hash_value, known_hashes, threshold):
    return any(hamming(hash_value, other) <= threshold for other in known_hashes)


def hash_folder(folder):
    """Hash every image under ``folder`` (recursively); unreadable files are skipped."""
    hashes = []
    folder = Path(folder)
    if not folder.exists():
        return hashes
    for path in folder.rglob("*"):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            with Image.open(path) as image:
                hashes.append(dhash(image))
        except (UnidentifiedImageError, OSError):
            continue
    return hashes


# --------------------------------------------------------------------------
# Search sources. Each returns dicts with: image_url, page_url, license, author.
# --------------------------------------------------------------------------

def _strip_tags(text):
    return re.sub(r"<[^>]+>", "", html.unescape(text or "")).strip()


def search_commons(query, limit, session):
    """Search Wikimedia Commons; results carry license and author metadata."""
    results, offset = [], 0
    while len(results) < limit:
        params = {
            "action": "query", "format": "json", "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6,
            "gsrlimit": min(50, limit - len(results)), "gsroffset": offset,
            "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 1280,
        }
        response = session.get("https://commons.wikimedia.org/w/api.php",
                               params=params, headers={"User-Agent": USER_AGENT},
                               timeout=20)
        response.raise_for_status()
        data = response.json()
        pages = sorted(data.get("query", {}).get("pages", {}).values(),
                       key=lambda page: page.get("index", 0))
        for page in pages:
            info = (page.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata", {})
            image_url = info.get("thumburl") or info.get("url")
            if image_url:
                results.append({
                    "image_url": image_url,
                    "page_url": info.get("descriptionurl", ""),
                    "license": _strip_tags(meta.get("LicenseShortName", {}).get("value")),
                    "author": _strip_tags(meta.get("Artist", {}).get("value"))[:120],
                })
        next_offset = data.get("continue", {}).get("gsroffset")
        if not pages or next_offset is None:
            break
        offset = next_offset
    return results[:limit]


def parse_bing_html(text):
    """Extract (image_url, page_url) pairs from a Bing image-results page."""
    results = []
    for raw in re.findall(r'\bm="(\{.*?\})"', text):
        try:
            meta = json.loads(html.unescape(raw))
        except json.JSONDecodeError:
            continue
        if meta.get("murl"):
            results.append({"image_url": meta["murl"], "page_url": meta.get("purl", ""),
                            "license": "unknown", "author": ""})
    return results


def search_bing(query, limit, session):
    """Search Bing Images. Licenses are unknown; check them for anything you publish."""
    results, seen, first = [], set(), 1
    while len(results) < limit:
        response = session.get(
            "https://www.bing.com/images/async",
            params={"q": query, "first": first, "count": 35, "adlt": "moderate"},
            headers={"User-Agent": BROWSER_AGENT}, timeout=20)
        response.raise_for_status()
        batch = [r for r in parse_bing_html(response.text) if r["image_url"] not in seen]
        if not batch:
            break
        for result in batch:
            seen.add(result["image_url"])
            results.append(result)
        first += 35
    return results[:limit]


SOURCES = {"commons": search_commons, "bing": search_bing}


# --------------------------------------------------------------------------
# Downloading and the sources CSV
# --------------------------------------------------------------------------

def download(url, session, max_bytes):
    """Download ``url`` and return its bytes, or None if it fails or is too large."""
    try:
        with session.get(url, headers={"User-Agent": BROWSER_AGENT}, timeout=20,
                         stream=True) as response:
            response.raise_for_status()
            chunks, total = [], 0
            for chunk in response.iter_content(65536):
                total += len(chunk)
                if total > max_bytes:
                    return None
                chunks.append(chunk)
            return b"".join(chunks)
    except requests.RequestException:
        return None


def read_rows(csv_path):
    if not csv_path.exists():
        return []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(csv_path, rows):
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def next_number(out_dir, prefix, rows):
    """Next free number after any existing file or CSV row using ``prefix``."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.")
    names = [p.name for p in out_dir.glob(f"{prefix}_*")] + [r.get("filename", "") for r in rows]
    numbers = [int(m.group(1)) for m in map(pattern.match, names) if m]
    return max(numbers, default=0) + 1


def group_for(page_url, image_url):
    """Images from the same web page share a group so they stay in one split."""
    key = page_url or image_url
    return "pg_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]


def source_name(source, page_url):
    if source == "commons":
        return "Wikimedia Commons"
    host = urlparse(page_url).netloc
    return f"Bing ({host})" if host else "Bing"


# --------------------------------------------------------------------------
# Review contact sheet
# --------------------------------------------------------------------------

def contact_sheets(paths, review_dir, columns=8, thumb=200, per_sheet=48):
    """Write thumbnail grids labelled with filenames; returns the sheet paths."""
    review_dir.mkdir(parents=True, exist_ok=True)
    for old in review_dir.glob("contact_sheet_*.jpg"):
        old.unlink()
    sheets = []
    for start in range(0, len(paths), per_sheet):
        chunk = paths[start:start + per_sheet]
        rows = (len(chunk) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * thumb, rows * (thumb + 18)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, path in enumerate(chunk):
            x, y = (index % columns) * thumb, (index // columns) * (thumb + 18)
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((thumb - 6, thumb - 6))
                sheet.paste(image, (x + (thumb - image.width) // 2, y + (thumb - image.height) // 2))
            draw.text((x + 4, y + thumb + 2), path.stem[-12:], fill="black")
        sheet_path = review_dir / f"contact_sheet_{start // per_sheet + 1:02d}.jpg"
        sheet.save(sheet_path, quality=85)
        sheets.append(sheet_path)
    return sheets


# --------------------------------------------------------------------------
# Main workflow
# --------------------------------------------------------------------------

def collect(args, session=None):
    """Run every query against every source; returns (kept, rejected) counts."""
    session = session or requests.Session()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.prefix}_sources.csv"
    rows = read_rows(csv_path)
    rejected_log = out_dir / "_review" / "rejected_urls.csv"
    rejected_log.parent.mkdir(exist_ok=True)
    previously_rejected = set()
    if rejected_log.exists():
        with rejected_log.open(newline="", encoding="utf-8") as handle:
            previously_rejected = {r["image_url"] for r in csv.DictReader(handle)}
    else:
        rejected_log.write_text("image_url,page_url,query,reason\n", encoding="utf-8")
    seen_urls = {r.get("image_url") for r in rows} | previously_rejected
    seen_urls.discard("")
    seen_urls.discard(None)

    print("Hashing existing images for duplicate checks...")
    known = hash_folder(out_dir)
    for folder in args.compare_dir:
        known += hash_folder(folder)
    print(f"  {len(known)} existing images")

    number = next_number(out_dir, args.prefix, rows)
    kept, rejected = 0, {}
    for query in args.queries:
        for source in args.sources:
            try:
                candidates = SOURCES[source](query, args.per_query, session)
            except (requests.RequestException, ValueError) as error:
                print(f"  ! {source} search failed for '{query}': {error}")
                continue
            print(f"'{query}' on {source}: {len(candidates)} results")
            for candidate in candidates:
                if candidate["image_url"] in seen_urls:
                    continue
                seen_urls.add(candidate["image_url"])
                reason = None
                data = download(candidate["image_url"], session, args.max_mb * 1024 * 1024)
                if data is None:
                    reason = "download failed or too large"
                else:
                    try:
                        with Image.open(io.BytesIO(data)) as image:
                            image.load()
                            image = image.convert("RGB")
                    except (UnidentifiedImageError, OSError):
                        image, reason = None, "not a valid image"
                if not reason and min(image.size) < args.min_side:
                    reason = f"too small ({image.width}x{image.height})"
                if not reason:
                    hash_value = dhash(image)
                    if is_near_duplicate(hash_value, known, args.dup_threshold):
                        reason = "duplicate"
                if reason:
                    rejected[reason] = rejected.get(reason, 0) + 1
                    with rejected_log.open("a", newline="", encoding="utf-8") as handle:
                        csv.writer(handle).writerow([candidate["image_url"],
                                                     candidate["page_url"], query, reason])
                    continue

                filename = f"{args.prefix}_{number:03d}.jpg"
                image.save(out_dir / filename, quality=95)
                known.append(hash_value)
                rows.append({
                    "filename": filename,
                    "source": source_name(source, candidate["page_url"]),
                    "url": candidate["page_url"],
                    "image_url": candidate["image_url"],
                    "license": candidate["license"],
                    "author": candidate["author"],
                    "query": query,
                    "group": group_for(candidate["page_url"], candidate["image_url"]),
                    "notes": "",
                })
                write_rows(csv_path, rows)  # save after every image so nothing is lost
                number += 1
                kept += 1
                time.sleep(args.delay)
    return kept, rejected


def prune(out_dir, prefix):
    """Drop CSV rows whose image file was deleted during review."""
    csv_path = out_dir / f"{prefix}_sources.csv"
    rows = read_rows(csv_path)
    remaining = [r for r in rows if (out_dir / r.get("filename", "")).exists()]
    write_rows(csv_path, remaining)
    return len(rows) - len(remaining)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", action="append", default=[],
                        help="Search term; repeat for several")
    parser.add_argument("--queries-file", help="Text file with one search term per line")
    parser.add_argument("--person", default="darion", help="Filename prefix part 1")
    parser.add_argument("--label", default="dalek", help="Filename prefix part 2")
    parser.add_argument("--out", help="Output folder (default: ~/Documents/<label>_raw)")
    parser.add_argument("--sources", nargs="+", choices=sorted(SOURCES),
                        default=["commons", "bing"])
    parser.add_argument("--per-query", type=int, default=30,
                        help="Max results per query per source")
    parser.add_argument("--min-side", type=int, default=300,
                        help="Reject images whose shorter side is smaller (pixels)")
    parser.add_argument("--max-mb", type=float, default=15)
    parser.add_argument("--dup-threshold", type=int, default=5,
                        help="Max hash difference treated as a duplicate (0-64)")
    parser.add_argument("--compare-dir", action="append",
                        help="Extra folders to check duplicates against "
                             "(default: data/images)")
    parser.add_argument("--delay", type=float, default=0.3,
                        help="Seconds to wait between downloads")
    parser.add_argument("--prune", action="store_true",
                        help="Only remove CSV rows for deleted images, then exit")
    args = parser.parse_args(argv)

    args.prefix = f"{args.person}_{args.label}"
    args.out = Path(args.out).expanduser() if args.out else Path.home() / "Documents" / f"{args.label}_raw"
    args.compare_dir = [project_path(d) for d in (args.compare_dir or ["data/images"])]
    if args.queries_file:
        lines = project_path(args.queries_file).read_text(encoding="utf-8").splitlines()
        args.query += [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    args.queries = args.query
    if not args.prune and not args.queries:
        parser.error("give at least one --query or a --queries-file")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.prune:
        removed = prune(args.out, args.prefix)
        print(f"Removed {removed} CSV rows for deleted images.")
        return
    kept, rejected = collect(args)
    print(f"\nKept {kept} new images in {args.out}")
    for reason, count in sorted(rejected.items()):
        print(f"  rejected {count}: {reason}")
    images = sorted(args.out.glob(f"{args.prefix}_*.jpg"))
    sheets = contact_sheets(images, args.out / "_review")
    print(f"Review {len(sheets)} contact sheet(s) in {args.out / '_review'}, delete junk "
          f"images from {args.out}, then run again with --prune.")


if __name__ == "__main__":
    sys.exit(main())

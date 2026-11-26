"""Import a Roboflow YOLO export into the project dataset with the team's class IDs.

Roboflow numbers classes by its own project's class list, which usually differs
from ``data/dataset.yaml``. This script reads the export's ``data.yaml``, maps
every class to the project ID *by name*, and copies images and labels into
``data/images/<split>`` and ``data/labels/<split>``.

Safety and dataset rules:
  * Dry run by default: prints what would happen and writes nothing. Add
    ``--apply`` to copy files.
  * Never overwrites an existing project file with different contents.
  * Unknown class names stop the import (use ``--alias OLD=NEW`` to rename).
  * Polygon annotations are converted to bounding boxes.
  * With ``--sources-csv``, images that share a ``group`` (same web page,
    episode, event...) are moved into one split so related images never
    appear in both training and test data.

Examples:
    python scripts/import_roboflow.py ~/Downloads/dalek.v1i.yolov11 \\
        --sources-csv ~/Documents/dalek_raw/darion_dalek_sources.csv
    python scripts/import_roboflow.py ~/Downloads/dalek.v1i.yolov11 \\
        --sources-csv ~/Documents/dalek_raw/darion_dalek_sources.csv --apply
"""

import argparse
import csv
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from project_paths import project_path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
SPLIT_ORDER = ["train", "val", "test"]
ROBOFLOW_SUFFIX = re.compile(r"^(?P<stem>.+)_(?P<ext>jpe?g|png|bmp|webp)\.rf\.[0-9a-f]+$",
                             re.IGNORECASE)


class ImportError_(Exception):
    """Raised for problems that must stop the import before anything is written."""


def load_names(yaml_path):
    """Return {id: name} from a YOLO data.yaml (``names`` as list or dict)."""
    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    names = data.get("names")
    if isinstance(names, list):
        return dict(enumerate(names))
    if isinstance(names, dict):
        return {int(k): v for k, v in names.items()}
    raise ImportError_(f"No class names found in {yaml_path}")


def build_class_map(export_names, project_names, aliases):
    """Map export class IDs to project class IDs by (aliased) name."""
    project_ids = {name: idx for idx, name in project_names.items()}
    mapping, unknown = {}, []
    for export_id, name in export_names.items():
        target = aliases.get(name, name)
        if target in project_ids:
            mapping[export_id] = project_ids[target]
        else:
            unknown.append(name)
    return mapping, unknown


def original_filename(image_name):
    """``darion_dalek_001_jpg.rf.abc123.jpg`` -> ``darion_dalek_001.jpg``."""
    stem = Path(image_name).stem
    match = ROBOFLOW_SUFFIX.match(stem)
    if match:
        return f"{match['stem']}.{match['ext']}"
    return image_name


def convert_line(line, class_map, used_ids):
    """Remap one label line and convert polygons to boxes. Returns the new line."""
    parts = line.split()
    if len(parts) < 5 or (len(parts) - 1) % 2:
        raise ImportError_(f"malformed label line: {line!r}")
    export_id = int(parts[0])
    used_ids.add(export_id)
    if export_id not in class_map:
        raise ImportError_(f"class id {export_id} is not mapped")
    values = [float(v) for v in parts[1:]]
    if len(values) == 4:
        x, y, w, h = values
    else:  # polygon: x1 y1 x2 y2 ...
        xs, ys = values[0::2], values[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        x, y, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if not all(0 <= v <= 1 for v in (x, y, w, h)):
        raise ImportError_(f"coordinates outside 0-1 in line: {line!r}")
    return f"{class_map[export_id]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


def find_items(export_dir):
    """Yield (split, image_path, label_path) for every image in the export."""
    items = []
    for folder in sorted(p for p in export_dir.iterdir() if p.is_dir()):
        split = SPLIT_NAMES.get(folder.name.lower())
        if split is None or not (folder / "images").is_dir():
            continue
        for image in sorted((folder / "images").iterdir()):
            if image.suffix.lower() in IMAGE_SUFFIXES:
                items.append((split, image, folder / "labels" / f"{image.stem}.txt"))
    if not items:
        raise ImportError_(f"No train/valid/test image folders found in {export_dir}")
    return items


def read_groups(csv_path):
    """Return {original filename: group} from a scraper sources CSV."""
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        return {row["filename"]: row.get("group") or row["filename"]
                for row in csv.DictReader(handle)}


def regroup_splits(items, groups):
    """Put every image of a group in the split most of that group already uses."""
    by_group = defaultdict(list)
    for index, (split, image, _) in enumerate(items):
        group = groups.get(original_filename(image.name), image.name)
        by_group[group].append(index)
    moved, result = [], list(items)
    for indexes in by_group.values():
        counts = Counter(items[i][0] for i in indexes)
        if len(counts) < 2:
            continue
        # Most common split wins; ties go to the earlier of train, val, test.
        target = min(counts, key=lambda s: (-counts[s], SPLIT_ORDER.index(s)))
        for i in indexes:
            split, image, label = items[i]
            if split != target:
                result[i] = (target, image, label)
                moved.append((image.name, split, target))
    return result, moved


def plan_import(export_dir, project_yaml, data_root, aliases, sources_csv=None):
    """Validate everything and return a plan; raises ImportError_ on any problem."""
    export_dir = Path(export_dir).expanduser()
    export_yaml = export_dir / "data.yaml"
    if not export_yaml.exists():
        raise ImportError_(f"{export_yaml} not found - point at the unzipped export folder")
    export_names = load_names(export_yaml)
    project_names = load_names(project_yaml)
    class_map, unknown = build_class_map(export_names, project_names, aliases)

    items = find_items(export_dir)
    moved = []
    if sources_csv:
        items, moved = regroup_splits(items, read_groups(sources_csv))

    used_ids, files, box_counts, polygons = set(), [], Counter(), 0
    for split, image, label in items:
        lines = []
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                if len(line.split()) > 5:
                    polygons += 1
                class_id = int(line.split()[0])
                if class_id not in class_map:
                    name = export_names.get(class_id, f"id {class_id}")
                    raise ImportError_(f"{label.name} uses class '{name}', which is not in "
                                       f"{Path(project_yaml).name}. Rename it in Roboflow or "
                                       f"pass --alias '{name}=<project class>'.")
                try:
                    new_line = convert_line(line, class_map, used_ids)
                except ImportError_ as error:
                    raise ImportError_(f"{label.name}: {error}") from None
                lines.append(new_line)
                box_counts[project_names[int(new_line.split()[0])]] += 1
        label_text = "\n".join(lines) + ("\n" if lines else "")
        files.append((image, data_root / "images" / split / image.name,
                      data_root / "labels" / split / f"{image.stem}.txt", label_text, split))

    conflicts = []
    for image, image_dest, label_dest, label_text, _ in files:
        if image_dest.exists() and image_dest.read_bytes() != image.read_bytes():
            conflicts.append(str(image_dest))
        if label_dest.exists() and label_dest.read_text(encoding="utf-8") != label_text:
            conflicts.append(str(label_dest))
    if conflicts:
        raise ImportError_("Would overwrite different existing files:\n  " +
                           "\n  ".join(conflicts[:10]))

    return {
        "export_names": export_names, "project_names": project_names,
        "class_map": class_map, "unused_unknown": unknown,
        "files": files, "moved": moved, "box_counts": box_counts,
        "polygons": polygons, "split_counts": Counter(f[4] for f in files),
        "empty": sum(1 for f in files if not f[3]),
    }


def apply_plan(plan):
    for image, image_dest, label_dest, label_text, _ in plan["files"]:
        image_dest.parent.mkdir(parents=True, exist_ok=True)
        label_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_dest)
        label_dest.write_text(label_text, encoding="utf-8")


def print_plan(plan):
    names, project = plan["export_names"], plan["project_names"]
    print("Class mapping (Roboflow -> project):")
    for export_id, name in sorted(names.items()):
        target = plan["class_map"].get(export_id)
        shown = f"{target} {project[target]}" if target is not None else "NOT MAPPED (unused)"
        print(f"  {export_id} {name:<28} -> {shown}")
    print(f"\nImages per split: " +
          ", ".join(f"{s} {plan['split_counts'].get(s, 0)}" for s in SPLIT_ORDER))
    print("Boxes per class: " + ", ".join(f"{k} {v}" for k, v in sorted(plan["box_counts"].items())))
    print(f"Images with no objects: {plan['empty']}")
    if plan["polygons"]:
        print(f"Polygons converted to boxes: {plan['polygons']}")
    if plan["moved"]:
        print(f"\nMoved {len(plan['moved'])} image(s) so related images share a split:")
        for name, old, new in plan["moved"]:
            print(f"  {name}: {old} -> {new}")


def parse_alias(values):
    aliases = {}
    for value in values or []:
        old, sep, new = value.partition("=")
        if not sep or not old or not new:
            raise SystemExit(f"--alias must look like OLD=NEW, got {value!r}")
        aliases[old] = new
    return aliases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export_dir", help="Unzipped Roboflow YOLO export folder")
    parser.add_argument("--sources-csv", help="Scraper sources CSV, used to keep groups together")
    parser.add_argument("--alias", action="append", metavar="OLD=NEW",
                        help="Treat Roboflow class OLD as project class NEW")
    parser.add_argument("--project-yaml", default="data/dataset.yaml")
    parser.add_argument("--data-root", default="data",
                        help="Folder holding images/ and labels/ (default: data)")
    parser.add_argument("--apply", action="store_true", help="Actually copy the files")
    args = parser.parse_args(argv)

    try:
        plan = plan_import(args.export_dir, project_path(args.project_yaml),
                           project_path(args.data_root), parse_alias(args.alias),
                           args.sources_csv and Path(args.sources_csv).expanduser())
    except ImportError_ as error:
        print(f"Stopped, nothing was written: {error}")
        return 1
    print_plan(plan)
    if not args.apply:
        print(f"\nDry run only - nothing was written. Re-run with --apply to copy "
              f"{len(plan['files'])} images into {project_path(args.data_root)}.")
        return 0
    apply_plan(plan)
    print(f"\nCopied {len(plan['files'])} images and labels into {project_path(args.data_root)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

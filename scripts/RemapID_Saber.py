"""Split the raw lightsaber dataset into train, val, and test folders."""

from pathlib import Path
import random
import shutil

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_image_for_stem(stem: str, img_dir: Path) -> Path | None:
    candidates = [stem]
    if stem.startswith("ls_"):
        candidates.append(stem[3:])

    for cand in candidates:
        for ext in IMAGE_EXTS:
            for variant in (ext, ext.upper()):
                candidate_path = img_dir / f"{cand}{variant}"
                if candidate_path.exists():
                    return candidate_path
    return None


def split_dataset(
    raw_root: Path = PROJECT_ROOT / "raw_lightsaber",
    images_subdir: str = "images",
    labels_subdir: str = "train",
    out_images_root: Path = PROJECT_ROOT / "data/images",
    out_labels_root: Path = PROJECT_ROOT / "data/labels",
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> None:
    img_dir = raw_root / images_subdir
    lbl_dir = raw_root / labels_subdir

    if not img_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {img_dir}")
    if not lbl_dir.exists():
        raise FileNotFoundError(f"Label folder not found: {lbl_dir}")

    pairs: list[tuple[Path, Path]] = []
    unmatched_labels: list[str] = []
    seen_stems: set[str] = set()

    for txt_path in sorted(lbl_dir.glob("*.txt")):
        img_path = find_image_for_stem(txt_path.stem, img_dir)
        if img_path is None:
            unmatched_labels.append(txt_path.name)
            continue
        if img_path.stem in seen_stems:
            continue
        seen_stems.add(img_path.stem)
        pairs.append((img_path, txt_path))

    rng = random.Random(seed)
    rng.shuffle(pairs)

    total = len(pairs)
    n_train = int(total * ratios[0])
    n_val = int(total * ratios[1])

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    for split_name, items in splits.items():
        dst_img = out_images_root / split_name
        dst_lbl = out_labels_root / split_name
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        for img_path, txt_path in items:
            shutil.copy2(img_path, dst_img / img_path.name)
            shutil.copy2(txt_path, dst_lbl / txt_path.name)

    removed_caches = 0
    if out_labels_root.exists():
        for cache_file in out_labels_root.rglob("*.cache"):
            cache_file.unlink()
            removed_caches += 1

    print("Project root:", PROJECT_ROOT)
    print("Split counts:", {k: len(v) for k, v in splits.items()})
    print(f"Cleared {removed_caches} .cache file(s) under {out_labels_root}")
    if unmatched_labels:
        print(
            f"Warning: {len(unmatched_labels)} label(s) had no matching image in {img_dir}: "
            f"{unmatched_labels[:10]}"
        )


if __name__ == "__main__":
    split_dataset()
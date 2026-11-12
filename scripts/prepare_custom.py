"""Copy Michael's dataset into the project layout and remap class IDs.

Source files, bounding boxes, polygon coordinates, and existing splits are preserved.
"""

import shutil
from collections import Counter

import yaml

from project_paths import ROOT

SOURCE = ROOT / "data" / "incoming" / "Michael"
DEST = ROOT / "data"
CLASS_MAPPING = {0: 3, 1: 4, 2: 5, 3: 1, 4: 2, 5: 0}
EXPECTED_NAMES = {
    0: "person", 1: "cat", 2: "dog", 3: "dalek",
    4: "jedai_lightsaber", 5: "sith_lightsaber",
}


def main():
    config = yaml.safe_load((DEST / "dataset.yaml").read_text(encoding="utf-8"))
    if config["names"] != EXPECTED_NAMES:
        raise ValueError("Dataset class names/order changed; review CLASS_MAPPING first.")

    planned = []
    counts = Counter()
    # Validate all inputs and destination collisions before writing anything.
    for source_split, target_split in [("train", "train"), ("valid", "val"), ("test", "test")]:
        image_dir = SOURCE / source_split / "images"
        label_dir = SOURCE / source_split / "labels"
        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not images:
            raise ValueError(f"No source images in {image_dir}")
        for image in images:
            source_label = label_dir / f"{image.stem}.txt"
            converted = []
            for line in source_label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                old_class, coordinates = line.split(maxsplit=1)
                converted.append(f"{CLASS_MAPPING[int(old_class)]} {coordinates}")
            label_text = "\n".join(converted) + ("\n" if converted else "")
            output_image = DEST / "images" / target_split / image.name
            output_label = DEST / "labels" / target_split / source_label.name
            if output_image.exists() and output_image.read_bytes() != image.read_bytes():
                raise FileExistsError(f"Different image already exists: {output_image}")
            if output_label.exists() and output_label.read_text(encoding="utf-8") != label_text:
                raise FileExistsError(f"Different label already exists: {output_label}")
            planned.append((image, output_image, output_label, label_text))
            counts[target_split] += 1

    for image, output_image, output_label, label_text in planned:
        output_image.parent.mkdir(parents=True, exist_ok=True)
        output_label.parent.mkdir(parents=True, exist_ok=True)
        if not output_image.exists():
            shutil.copy2(image, output_image)
        if not output_label.exists():
            output_label.write_text(label_text, encoding="utf-8")
    for split, count in counts.items():
        print(f"Prepared {split}: {count} image/label pairs")
    print("Original incoming files unchanged. Coordinates and split membership preserved.")
    print("Mixed polygon/box formats and duplicate leakage still need cleanup before training.")


if __name__ == "__main__":
    main()

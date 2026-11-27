"""Browse the images and ground-truth boxes in the custom dataset."""

import argparse

import cv2
import yaml

from project_paths import ROOT


def annotation_preview(image_path, label_path, names):
    image = cv2.imread(str(image_path))
    if image is None:
        return None, "Unreadable image"

    height, width = image.shape[:2]
    scale = min(1, 1400 / width, 780 / height)
    image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    height, width = image.shape[:2]

    if not label_path.is_file():
        return image, "Missing label file"

    try:
        rows = label_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return image, "Unreadable label file"
    for row in rows:
        if not row.strip():
            continue
        try:
            class_id, x, y, w, h = row.split()
            name = names[int(class_id)]
            x, y, w, h = map(float, (x, y, w, h))
            left, right = round((x - w / 2) * width), round((x + w / 2) * width)
            top, bottom = round((y - h / 2) * height), round((y + h / 2) * height)
            cv2.rectangle(image, (left, top), (right, bottom), (40, 220, 40), 2)
            cv2.putText(image, name, (max(0, left), max(16, top - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 40), 2)
        except (ValueError, OverflowError, IndexError, KeyError, cv2.error):
            return image, f"Invalid label row: {row}"

    return image, "No boxes" if not any(row.strip() for row in rows) else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--class-name", help="Show only images labeled with this class")
    args = parser.parse_args()

    data = ROOT / "data"
    names = yaml.safe_load((data / "dataset.yaml").read_text(encoding="utf-8"))["names"]
    image_dir = data / "images" / args.split
    label_dir = data / "labels" / args.split
    images = sorted(path for path in image_dir.iterdir()
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})

    if args.class_name:
        class_names = dict(enumerate(names)) if isinstance(names, list) else names
        class_ids = [str(key) for key, name in class_names.items() if name == args.class_name]
        if not class_ids:
            parser.error(f"Unknown class {args.class_name!r}. Choose from {', '.join(class_names.values())}")
        matching = set()
        for label in label_dir.glob("*.txt"):
            try:
                rows = label.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                print(f"Could not read {label.name}")
                continue
            if any(row.split()[0] in class_ids for row in rows if row.strip()):
                matching.add(label.stem)
        images = [path for path in images if path.stem in matching]

    if not images:
        parser.exit(message="No matching images found.\n")

    window = "YOLO label review"
    index = 0
    try:
        while True:
            path = images[index]
            image, status = annotation_preview(path, label_dir / f"{path.stem}.txt", names)
            title = f"{args.split} {index + 1}/{len(images)} | {path.name} | A/D browse, Q quit"
            if status:
                title += f" | {status}"
            if image is None:
                print(title)
                images.pop(index)
                if not images:
                    break
                index %= len(images)
                continue
            cv2.imshow(window, image)
            cv2.setWindowTitle(window, title)
            while True:
                key = cv2.waitKey(100)
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if key in (ord("a"), ord("d")):
                    break
            if key == ord("d"):
                index = min(len(images) - 1, index + 1)
            if key == ord("a"):
                index = max(0, index - 1)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

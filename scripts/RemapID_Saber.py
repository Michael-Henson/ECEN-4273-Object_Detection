from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_ROOT = PROJECT_ROOT / "data" / "labels"
OLD_ID = "3"
NEW_ID = "4"
PREFIX = "ls_"

updated_files = 0
updated_boxes = 0

for split in ["train", "val", "test"]:
    split_dir = LABELS_ROOT / split
    if not split_dir.exists():
        continue

    for txt_file in split_dir.glob(f"{PREFIX}*.txt"):
        file_changed = False
        new_lines = []

        for line in txt_file.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            if parts[0] == OLD_ID:
                parts[0] = NEW_ID
                file_changed = True
                updated_boxes += 1
            new_lines.append(" ".join(parts))

        if file_changed:
            txt_file.write_text("\n".join(new_lines) + "\n")
            updated_files += 1

print(f"Updated {updated_boxes} lightsaber labels across {updated_files} files (ID {OLD_ID} -> {NEW_ID}).")
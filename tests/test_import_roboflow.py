"""Unit tests for scripts/import_roboflow.py using a small fake Roboflow export."""

import csv
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import import_roboflow as ir  # noqa: E402

PROJECT_NAMES = {0: "person", 1: "cat", 2: "dog", 3: "dalek",
                 4: "jedai_lightsaber", 5: "sith_lightsaber"}


def write_export(root, names, files):
    """files: {(split_folder, roboflow_name): [label lines]}"""
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(yaml.safe_dump({"nc": len(names), "names": names}))
    for (split, name), lines in files.items():
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (len(name) * 3 % 255, 50, 90)).save(root / split / "images" / name)
        (root / split / "labels" / f"{Path(name).stem}.txt").write_text("\n".join(lines))
    return root


@pytest.fixture
def project(tmp_path):
    project_yaml = tmp_path / "dataset.yaml"
    project_yaml.write_text(yaml.safe_dump({"names": PROJECT_NAMES}))
    return project_yaml, tmp_path / "data"


def rf(name):
    return f"{name}_jpg.rf.0123abcd.jpg"


def test_original_filename_strips_roboflow_suffix():
    assert ir.original_filename(rf("darion_dalek_001")) == "darion_dalek_001.jpg"
    assert ir.original_filename("plain.jpg") == "plain.jpg"


def test_classes_are_remapped_by_name(tmp_path, project):
    project_yaml, data_root = project
    export = write_export(tmp_path / "export", ["dalek", "person"], {
        ("train", rf("darion_dalek_001")): ["0 0.5 0.5 0.2 0.4", "1 0.2 0.2 0.1 0.3"],
    })
    plan = ir.plan_import(export, project_yaml, data_root, {})
    label_text = plan["files"][0][3]
    assert label_text.splitlines()[0].startswith("3 ")  # dalek -> 3
    assert label_text.splitlines()[1].startswith("0 ")  # person -> 0


def test_alias_and_unused_unknown_class(tmp_path, project):
    project_yaml, data_root = project
    export = write_export(tmp_path / "export", ["Object-Detection-Dalek", "dalek", "person"], {
        ("train", rf("a")): ["1 0.5 0.5 0.2 0.2"],
    })
    plan = ir.plan_import(export, project_yaml, data_root, {})  # unused unknown is fine
    assert plan["unused_unknown"] == ["Object-Detection-Dalek"]

    export2 = write_export(tmp_path / "export2", ["Object-Detection-Dalek", "person"], {
        ("train", rf("b")): ["0 0.5 0.5 0.2 0.2"],
    })
    with pytest.raises(ir.ImportError_, match="Object-Detection-Dalek"):
        ir.plan_import(export2, project_yaml, data_root, {})
    plan = ir.plan_import(export2, project_yaml, data_root, {"Object-Detection-Dalek": "dalek"})
    assert plan["files"][0][3].startswith("3 ")


def test_polygon_becomes_box():
    line = ir.convert_line("0 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6", {0: 3}, set())
    assert line == "3 0.300000 0.400000 0.400000 0.400000"


def test_valid_folder_maps_to_val_and_empty_labels_kept(tmp_path, project):
    project_yaml, data_root = project
    export = write_export(tmp_path / "export", ["dalek"], {
        ("valid", rf("x")): [],
    })
    plan = ir.plan_import(export, project_yaml, data_root, {})
    _, image_dest, label_dest, text, split = plan["files"][0]
    assert split == "val" and "images/val" in image_dest.as_posix() and text == ""
    assert plan["empty"] == 1


def test_groups_are_kept_in_one_split(tmp_path, project):
    project_yaml, data_root = project
    export = write_export(tmp_path / "export", ["dalek"], {
        ("train", rf("darion_dalek_001")): ["0 0.5 0.5 0.2 0.2"],
        ("train", rf("darion_dalek_002")): ["0 0.5 0.5 0.2 0.2"],
        ("test", rf("darion_dalek_003")): ["0 0.5 0.5 0.2 0.2"],
        ("test", rf("darion_dalek_004")): ["0 0.5 0.5 0.2 0.2"],
    })
    sources = tmp_path / "sources.csv"
    with sources.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "group"])
        writer.writerows([["darion_dalek_001.jpg", "pg_a"], ["darion_dalek_002.jpg", "pg_a"],
                          ["darion_dalek_003.jpg", "pg_a"], ["darion_dalek_004.jpg", "pg_b"]])
    plan = ir.plan_import(export, project_yaml, data_root, {}, sources)
    splits = {Path(f[0]).name: f[4] for f in plan["files"]}
    assert splits[rf("darion_dalek_003")] == "train"  # pulled to its group's majority split
    assert splits[rf("darion_dalek_004")] == "test"
    assert len(plan["moved"]) == 1


def test_dry_run_writes_nothing_and_apply_copies(tmp_path, project, monkeypatch):
    project_yaml, data_root = project
    export = write_export(tmp_path / "export", ["dalek"], {("train", rf("a")): ["0 0.5 0.5 0.2 0.2"]})
    argv = [str(export), "--project-yaml", str(project_yaml), "--data-root", str(data_root)]
    assert ir.main(argv) == 0
    assert not data_root.exists()
    assert ir.main(argv + ["--apply"]) == 0
    assert (data_root / "labels" / "train" / f"{Path(rf('a')).stem}.txt").read_text().startswith("3 ")
    assert ir.main(argv + ["--apply"]) == 0  # identical rerun is allowed


def test_refuses_to_overwrite_different_file(tmp_path, project):
    project_yaml, data_root = project
    export = write_export(tmp_path / "export", ["dalek"], {("train", rf("a")): ["0 0.5 0.5 0.2 0.2"]})
    label = data_root / "labels" / "train" / f"{Path(rf('a')).stem}.txt"
    label.parent.mkdir(parents=True)
    label.write_text("1 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ir.ImportError_, match="overwrite"):
        ir.plan_import(export, project_yaml, data_root, {})


def test_bad_coordinates_stop_import():
    with pytest.raises(ir.ImportError_):
        ir.convert_line("0 1.5 0.5 0.2 0.2", {0: 3}, set())

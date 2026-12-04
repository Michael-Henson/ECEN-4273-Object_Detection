"""Tests for scripts/project_paths.py."""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from project_paths import ROOT, dataset_config, project_path


def test_relative_path_resolves_from_repo_root():
    assert project_path("data/dataset.yaml") == ROOT / "data" / "dataset.yaml"


def test_dataset_config_makes_path_absolute(tmp_path):
    config = tmp_path / "eval.yaml"
    config.write_text(yaml.safe_dump({"val": "images/val"}))
    with dataset_config(config) as runtime:
        loaded = yaml.safe_load(Path(runtime).read_text())
    assert Path(loaded["path"]) == tmp_path.resolve()
    assert loaded["train"] == "images/val"

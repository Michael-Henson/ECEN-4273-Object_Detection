"""Resolve project inputs independently of the shell's working directory."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parent.parent


def project_path(value):
    """Return value as a Path, resolving relative paths from the repository root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


@contextmanager
def dataset_config(value):
    """Make dataset paths absolute in memory; keep shared YAML files portable."""
    config_path = project_path(value).resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    dataset_root = Path(config.get("path") or ".").expanduser()
    if not dataset_root.is_absolute():
        dataset_root = config_path.parent / dataset_root
    config["path"] = str(dataset_root.resolve())
    # Ultralytics requires a train key even for validation-only datasets.
    config.setdefault("train", config.get("val"))
    with TemporaryDirectory(prefix="object-detection-") as temporary:
        runtime_config = Path(temporary) / config_path.name
        runtime_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        yield str(runtime_config)

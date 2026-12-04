"""Every command-line script starts and prints its help."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


@pytest.mark.parametrize("script", ["train.py", "evaluate.py", "detect_video.py", "live_detect.py",
                                    "import_roboflow.py", "scrape_images.py", "serve_camera.py",
                                    "review_labels.py"])
def test_help(script):
    result = subprocess.run([sys.executable, str(SCRIPTS / script), "--help"], capture_output=True)
    assert result.returncode == 0

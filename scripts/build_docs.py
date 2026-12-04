"""Generate HTML documentation for every script into docs/api/ with pydoc."""

import os
import pydoc
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
OUTPUT = SCRIPTS.parent / "docs" / "api"


def main():
    sys.path.insert(0, str(SCRIPTS))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    os.chdir(OUTPUT)
    names = sorted(p.stem for p in SCRIPTS.glob("*.py"))
    for name in names:
        pydoc.writedoc(name)
    links = "\n".join(f'<li><a href="{name}.html">{name}</a></li>' for name in names)
    (OUTPUT / "index.html").write_text(f"<h1>Object Detection API</h1>\n<ul>\n{links}\n</ul>\n")


if __name__ == "__main__":
    main()

"""Export the static figures from the executed notebook into docs/figures/.

Usage:
    jupyter nbconvert --to notebook --execute --inplace notebooks/Netflix_Analysis.ipynb
    python scripts/export_figures.py

Each figure cell carries a ``figure:<file-stem>`` tag in its metadata; its PNG output is
written to docs/figures/<file-stem>.png. Nothing in the notebook writes to disk, so
re-running it never changes the repository by itself.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "Netflix_Analysis.ipynb"
OUT_DIR = ROOT / "docs" / "figures"
TAG_PREFIX = "figure:"


def main() -> int:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    written = []
    for cell in notebook["cells"]:
        stems = [
            t.removeprefix(TAG_PREFIX) for t in cell.get("metadata", {}).get("tags", []) if t.startswith(TAG_PREFIX)
        ]
        if not stems:
            continue
        images = [
            output["data"]["image/png"] for output in cell.get("outputs", []) if "image/png" in output.get("data", {})
        ]
        if not images:
            print(f"No image output for {stems[0]} - execute the notebook first.", file=sys.stderr)
            return 1
        payload = images[-1]
        payload = "".join(payload) if isinstance(payload, list) else payload
        target = OUT_DIR / f"{stems[0]}.png"
        target.write_bytes(base64.b64decode(payload))
        written.append(target.relative_to(ROOT))

    for path in written:
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

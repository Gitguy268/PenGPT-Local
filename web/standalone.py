"""Embed a packed single-writer model in the offline handwriting page."""
import base64
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def build(model, output):
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    weights = base64.b64encode(Path(model).read_bytes()).decode("ascii")
    license_text = (ROOT / "LICENSE").read_text()
    insert = f'<!-- PenGPT by Sam Greydanus, modified for PenGPT Local.\n{license_text}\n-->\n'
    insert += f'<script type="application/octet-stream" id="weights">{weights}</script>\n'
    Path(output).write_text(page.replace('<script type="module"', insert + '<script type="module"', 1), encoding="utf-8")


if __name__ == "__main__":
    build(*sys.argv[1:])

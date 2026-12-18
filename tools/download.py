"""One-time setup for optional upstream PenGPT models. Inference stays offline."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

BASE = "https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/"
FILES = {
    "hand.npz": "4470544dc428d1da41a7c5c6096652556b1dc6afc4c87d1ccd1ee62716153514",
    "inksight/spm.model": "6ddd8c381ab9608a0dde7c517da11874b301011734d3b846b5ca5c28875e9884",
    "inksight/weights.npz": "0f64b70c5baec9a07560e7c8b5d8add6ded5dade032f0b896227f4099c22eabe",
    "sketch.npz": "096c56ab634897bd500ed67aa80692e4edcf9fed697ed9beb1beebfb0fa5ce2a",
    "siglip-text.npz": "a32a7afd5c091144cb37d5357f1df7b727611b11dd146282ea7e78104c64e1b4",
    "pengpt.npz": "d678fc79c86344f17cfa1419e3ec76ee151dfd7f153026188ec445d101bfd288",
    "hand.pt": "b63ab502931cd0fde18d4086b8df627abc20c222186953c0576aabc7b8e63082",
}
GROUPS = {"write": ["hand.npz"], "photo": ["hand.npz", "inksight/spm.model", "inksight/weights.npz"],
          "draw": ["sketch.npz", "siglip-text.npz"], "web": ["pengpt.npz"],
          "teacher": ["hand.pt"]}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the file before retrying.")


def install(root, name):
    path = root / name
    if path.exists():
        verify(path, FILES[name])
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        urllib.request.urlretrieve(BASE + name.replace("/", "-"), part)
        verify(part, FILES[name])
        part.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--dir", type=Path, default=os.environ.get("PENGPT_HOME", "."))
    args = parser.parse_args()
    for name in GROUPS[args.group]:
        print(f"Checking {args.dir / name}")
        try:
            install(args.dir, name)
        except (OSError, ValueError) as error:
            parser.error(str(error))

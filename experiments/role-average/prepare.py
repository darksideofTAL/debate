"""Recover the exact frozen inputs in the repository. No model or network needed."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "archive" / "two-sided-grpo.zip"
KIT_SHA = "d1e05291c8a91fba19c562b761f7ddbfe71e18263c8677c8049115cf96a57ba7"


def prepare():
    manifest = json.loads((ROOT / "inputs/manifest.json").read_text())
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != KIT_SHA:
        raise ValueError("Unexpected two-sided GRPO kit")
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE) as kit:
        for name, digest in manifest["sha256"].items():
            if name != Path(name).name:
                raise ValueError("Invalid dataset name")
            blob = kit.read(f"two-sided-grpo/data/{name}")
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError(f"Unexpected input hash for {name}")
            (folder / name).write_bytes(blob)
    (folder / "manifest.json").write_bytes((ROOT / "inputs/manifest.json").read_bytes())


if __name__ == "__main__":
    prepare()

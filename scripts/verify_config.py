#!/usr/bin/env python3
"""Verify the checked-in launch contract offline. No dependencies, training or cloud calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "gemma3-12b-ripo.json"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def check_files(root: Path, expected: dict[str, str]) -> None:
    for name, wanted in expected.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"Missing file {path}")
        actual = digest(path)
        if actual != wanted:
            raise ValueError(f"Mismatch in {name}. Expected {wanted}, got {actual}")


def config() -> dict:
    fingerprint, filename = (ROOT / "configs" / "SHA256SUMS").read_text().split()
    if ROOT / filename != MANIFEST:
        raise ValueError("Unexpected manifest path")
    check_files(ROOT, {filename: fingerprint})
    reference = json.loads(MANIFEST.read_text())
    check_files(ROOT, reference["training_files_sha256"])
    return reference


def check_arguments(reference: dict, argv: list[str], project: str) -> None:
    """Compare in order, including duplicated arguments, switches and their values."""
    expected = reference["miles"]["argv"]
    supplied = argv.copy()
    pos = supplied.index("--debate-project") + 1
    if not project or pos >= len(supplied) or supplied[pos] != project:
        raise ValueError("The Vertex project argument and environment differ")
    supplied[pos] = "${GOOGLE_CLOUD_PROJECT}"
    for i, (left, right) in enumerate(zip_longest(expected, supplied)):
        if left != right:
            raise ValueError(f"Different Miles argument at index {i}. Expected {left!r}, got {right!r}")


def check_image(argv: list[str]) -> None:
    """Called only in the network-disabled reference container, before Miles parsing."""
    reference = config()
    miles = reference["miles"]
    check_arguments(reference, argv, os.environ["GOOGLE_CLOUD_PROJECT"])
    versions = {"python": platform.python_version(), **{k: version(k) for k in miles["packages"]}}
    for name, expected in {"python": miles["python"], **miles["packages"]}.items():
        if versions[name] != expected:
            raise ValueError(f"Different {name} version. Expected {expected}, got {versions[name]}")
    for key, expected in miles["runtime"].items():
        if os.getenv(key) != expected:
            raise ValueError(f"Different runtime setting {key}. Expected {expected}")
    print("Verified launcher arguments and installed training runtime")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Also hash the three prepared JSONL splits")
    parser.add_argument("--model", type=Path, help="Also hash the derived text checkpoint, about 22 GiB")
    parser.add_argument("--print-argv", action="store_true", help="Print only the sanitized JSON argv")
    args = parser.parse_args()
    try:
        reference = config()
        if args.data:
            check_files(args.data, reference["data"]["sha256"])
        if args.model:
            check_files(args.model, reference["model"]["text_checkpoint_sha256"])
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Verification failed. {exc}\n")
    if args.print_argv:
        print(json.dumps(reference["miles"]["argv"]))
        return
    print(f"Verified {reference['experiment']}  sha256={digest(MANIFEST)}")
    print(f"Training files matched: {len(reference['training_files_sha256'])}")
    print(f"Data checked: {bool(args.data)}    Text checkpoint checked: {bool(args.model)}")


if __name__ == "__main__":
    main()

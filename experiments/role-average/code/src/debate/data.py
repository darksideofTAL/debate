"""Produce label-free prompts and an isolated, reproducible held-out answer key."""

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DATASET = "ajirs/gemma-3-12b-math-results"
REVISION = "f8e282375b523de25808c8e5681f665effb4e708"
SHA256 = {
    "answers": "b0d7268fa5f3d5a5eca81b843c272a98368d4d65f3593e797b53d54f84f057dd",
    "proofs": "3bf95a89ec1700806e6da9ed3aff21f81098910cf5c18c941ec574b8982dd338",
}
Kind = Literal["answers", "proofs"]


@dataclass(frozen=True)
class Problem:
    id: str
    kind: Kind
    text: str

    def __post_init__(self):
        if self.kind not in SHA256 or not self.id or not self.text.strip():
            raise ValueError("Expected a nonempty id, valid task and problem")

    def prompt_row(self) -> dict:
        return {"prompt": self.text, "metadata": {"id": self.id, "kind": self.kind}}

    @classmethod
    def from_row(cls, row: dict) -> "Problem":
        return cls(row["metadata"]["id"], row["metadata"]["kind"], row["prompt"])


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(f.name, path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

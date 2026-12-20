"""Produce label-free prompts and an isolated, reproducible held-out answer key."""

import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter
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


def raw_data(root: Path, kind: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = root / "raw" / f"{kind}.parquet"
    if not path.exists():
        path = Path(
            hf_hub_download(DATASET, f"data/{kind}.parquet", repo_type="dataset", revision=REVISION)
        )
        if checksum(path) != SHA256[kind]:
            raise ValueError(f"Unexpected {kind} file at {path}")
        import shutil

        target = root / "raw" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        path = target
    if checksum(path) != SHA256[kind]:
        raise ValueError(f"Checksum mismatch for {path}, expected dataset revision {REVISION}")
    return path


def split_rows(tables: dict[str, list[dict]], seed: int, held_out: int):
    """Set aside verified answer questions and separate proof questions for human audit."""
    if held_out < 1:
        raise ValueError("held_out must be positive")
    seen_ids, seen_prompts = set(), set()
    train, held, keys = [], [], []
    counts = Counter()
    for kind in ("answers", "proofs"):
        candidates = []
        for row in tables[kind]:
            verdict = row.get("check_verdict")
            if kind == "answers" and verdict not in (None, "ok", "reword"):
                counts[f"excluded_{verdict}"] += 1
                continue
            text = row["reworded_problem"] if verdict == "reword" else row["problem"]
            problem = Problem(row["id"], kind, text.strip())
            fingerprint = " ".join(problem.text.split())
            if problem.id in seen_ids or fingerprint in seen_prompts:
                counts["excluded_duplicate"] += 1
                continue
            seen_ids.add(problem.id)
            seen_prompts.add(fingerprint)
            if verdict == "reword":
                counts["used_reworded"] += 1
            # Unchecked keys and rewordings may be wrong. Their prompts are still useful for self-play.
            if kind == "answers" and verdict != "ok":
                train.append(problem)
            else:
                candidates.append((problem, row))

        if len(candidates) < held_out:
            raise ValueError(
                f"Requested {held_out} held-out {kind} from {len(candidates)} eligible rows"
            )
        candidates.sort(key=lambda pair: hashlib.sha256(f"{seed}:{pair[0].id}".encode()).digest())
        for problem, row in candidates[:held_out]:
            held.append(problem)
            key = {"id": problem.id, "source": row["source"]}
            if kind == "answers":
                if not re.fullmatch(r"-?[0-9]+", row["answer"]):
                    raise ValueError(f"Non-integer reference for {problem.id}")
                key["answer"] = int(row["answer"])
            else:
                key.update(reference_proof=row["reference_proof"], marking_guide=row["marking_guide"])
            keys.append(key)
        train.extend(problem for problem, _ in candidates[held_out:])
    random.Random(seed).shuffle(train)
    counts.update(f"train_{p.kind}" for p in train)
    counts.update(f"eval_{p.kind}" for p in held)
    return train, held, keys, dict(counts)


def prepare(root: Path, seed: int = 42, held_out: int = 256) -> dict:
    import pyarrow.parquet as pq

    tables = {kind: pq.read_table(raw_data(root, kind)).to_pylist() for kind in SHA256}
    train, held, keys, counts = split_rows(tables, seed, held_out)
    write_jsonl(root / "train.jsonl", (p.prompt_row() for p in train))
    write_jsonl(root / "eval.jsonl", (p.prompt_row() for p in held))
    write_jsonl(root / "keys.jsonl", keys)
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "seed": seed,
        "counts": counts,
        "sha256": {k: checksum(root / k) for k in ("train.jsonl", "eval.jsonl", "keys.jsonl")},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

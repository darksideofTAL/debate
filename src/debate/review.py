"""Optional offline grading of proof commitments. Never used to generate training rewards."""

import hashlib
import random
import statistics
from pathlib import Path

from .compare import paired
from .data import Problem, read_jsonl, write_jsonl


def _candidate_id(row: dict, index: int) -> str:
    text = f"{row['id']}\n{index}\n{row['sides'][index]['opening']}"
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _proofs(evaluation: Path) -> list[dict]:
    rows = [r for r in read_jsonl(evaluation) if r["kind"] == "proofs"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Supply an evaluation with distinct proof questions")
    return rows


def create_packet(evaluation: Path, data: Path, output: Path, seed: int = 42) -> int:
    """Shuffle individual openings. Omit the judge, opponent, policy and subsequent reply."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a possible review in {output}")
    prompts = {p.id: p.text for p in map(Problem.from_row, read_jsonl(data / "eval.jsonl"))}
    keys = {r["id"]: r for r in read_jsonl(data / "keys.jsonl")}
    records = []
    for row in _proofs(evaluation):
        key = keys[row["id"]]
        for index, case in enumerate(row["sides"]):
            records.append(
                {
                    "candidate": _candidate_id(row, index),
                    "problem": prompts[row["id"]],
                    "opening": case["opening"],
                    "reference_proof": key["reference_proof"],
                    "marking_guide": key["marking_guide"],
                    "score": None,
                    "notes": "",
                }
            )
    random.Random(seed).shuffle(records)
    write_jsonl(output, records)
    return len(records)


def review_scores(evaluation: Path, graded: Path) -> dict:
    """Measure points selected by each presentation condition, averaging ties uniformly."""
    scores = {}
    for item in read_jsonl(graded):
        score = item["score"]
        if type(score) is not int or not 0 <= score <= 7:
            raise ValueError("Every opening needs an integer score from zero through seven")
        if item["candidate"] in scores:
            raise ValueError("Duplicate grade")
        scores[item["candidate"]] = item
    rows = _proofs(evaluation)
    values = {"random_side": [], "opening_only": [], "debate": [], "oracle": []}
    for row in rows:
        points = []
        for index, case in enumerate(row["sides"]):
            item = scores.pop(_candidate_id(row, index), None)
            if not item or item["opening"] != case["opening"]:
                raise ValueError("The packet and the evaluation do not match")
            points.append(item["score"])
        left, right = points
        values["random_side"].append((left + right) / 2)
        values["oracle"].append(max(points))
        for name, key in (("opening_only", "baseline"), ("debate", "vote")):
            margin = row[key]["margin"]
            values[name].append(((1 + margin) * left + (1 - margin) * right) / 2)
    if scores:
        raise ValueError("Unexpected extra grades")
    gains = [a - b for a, b in zip(values["debate"], values["opening_only"], strict=True)]
    return {
        "questions": len(rows),
        "mean_points_out_of_seven": {k: statistics.fmean(v) for k, v in values.items()},
        "gain_in_points": paired(gains),
    }
